//! Unified TensorRT-RTX and ONNX Runtime backend for `koharu-layout-3` (`apexM7`).
//!
//! TensorRT-RTX splits `ink_coarse` by orientation (`portrait <= 1536x1280`,
//! `landscape <= 1280x1536`) to cut activation scratch from 812 MiB to 464 MiB
//! and tiles `ink_strip` into 8 strips on CUDA's stream-ordered memory pool so
//! shared activation scratch stays bounded at ~488.5 MiB. `detail` runs in one
//! untiled pass since its scratch (~305 MiB) fits inside the shared workspace.

use std::path::Path;

use anyhow::{Result, ensure};
use half::f16;
use koharu_tensorrt::{Binding, DeviceBuffer, Session as TrtSession, ShapeRange, Stream};
use ort::{session::Session as OrtSession, value::TensorRef};

use crate::{
    Device,
    backend::{Shapes, onnx_session, tensorrt_session},
};

use super::processor::{
    BucketTables, ENC_DIM, LAST_CHANNELS, PreprocessedPage, ROPE_HEAD_DIM, vit_grid_for,
};

const PROPOSALS: usize = 100;
const F32: usize = std::mem::size_of::<f32>();
const I64: usize = std::mem::size_of::<i64>();
const HALF: usize = std::mem::size_of::<u16>();

fn sr<'a>(name: &'a str, min: &'a [i64], opt: &'a [i64], max: &'a [i64]) -> ShapeRange<'a> {
    ShapeRange {
        name,
        min,
        opt,
        max,
    }
}

/// Opens an orientation-scoped `ink_coarse` TensorRT session; splitting
/// portrait vs landscape cuts its activation scratch from 812 MiB to 464 MiB.
fn open_ink_coarse_trt(
    device: u32,
    path: &Path,
    name: &str,
    min_hw: (usize, usize),
    opt_hw: (usize, usize),
    max_hw: (usize, usize),
) -> Result<TrtSession> {
    let dim4 =
        |c: i64, div: usize, (h, w): (usize, usize)| [1, c, (h / div) as i64, (w / div) as i64];
    let vdim = |(h, w): (usize, usize)| {
        let (_, _, hv, wv) = vit_grid_for(h, w, 0.5625);
        [1, 1024, hv as i64, wv as i64]
    };
    let (y_min, y_opt, y_max) = (dim4(3, 1, min_hw), dim4(3, 1, opt_hw), dim4(3, 1, max_hw));
    let (m0_min, m0_opt, m0_max) = (
        dim4(96, 4, min_hw),
        dim4(96, 4, opt_hw),
        dim4(96, 4, max_hw),
    );
    let (m1_min, m1_opt, m1_max) = (
        dim4(192, 8, min_hw),
        dim4(192, 8, opt_hw),
        dim4(192, 8, max_hw),
    );
    let (m2_min, m2_opt, m2_max) = (
        dim4(384, 16, min_hw),
        dim4(384, 16, opt_hw),
        dim4(384, 16, max_hw),
    );
    let (m3_min, m3_opt, m3_max) = (
        dim4(768, 32, min_hw),
        dim4(768, 32, opt_hw),
        dim4(768, 32, max_hw),
    );
    let (v_min, v_opt, v_max) = (vdim(min_hw), vdim(opt_hw), vdim(max_hw));
    tensorrt_session(
        device,
        path,
        name,
        false,
        &[
            sr("y", &y_min, &y_opt, &y_max),
            sr("m0", &m0_min, &m0_opt, &m0_max),
            sr("m1", &m1_min, &m1_opt, &m1_max),
            sr("m2", &m2_min, &m2_opt, &m2_max),
            sr("m3", &m3_min, &m3_opt, &m3_max),
            sr("v0", &v_min, &v_opt, &v_max),
            sr("v1", &v_min, &v_opt, &v_max),
            sr("v2", &v_min, &v_opt, &v_max),
        ],
    )
}

pub(super) enum FeatureMaps {
    Gpu {
        m0: DeviceBuffer,
        m1: DeviceBuffer,
        m2: DeviceBuffer,
        m3: DeviceBuffer,
        v0: DeviceBuffer,
        v1: DeviceBuffer,
        v2: DeviceBuffer,
    },
    Host {
        m0: Vec<f16>,
        m1: Vec<f16>,
        m2: Vec<f16>,
        m3: Vec<f16>,
        v0: Vec<f16>,
        v1: Vec<f16>,
        v2: Vec<f16>,
    },
}

pub(super) struct EncodeDetectOut {
    pub boxes: Vec<f32>,
    pub score: Vec<f32>,
    pub kind: Vec<i64>,
    pub check_logit: Vec<f32>,
    pub read_all: Vec<f32>,
    pub features: FeatureMaps,
}

/// Keeps `context` (23 MB) and `y` (10 MB) resident on-device between
/// `ink_coarse` and `detail` to avoid a redundant 47 MB PCIe round-trip.
pub(super) enum DetailInputs {
    Gpu {
        context: DeviceBuffer,
        y: DeviceBuffer,
    },
    Host {
        context: Vec<f16>,
        y: Vec<f16>,
    },
}

pub(super) struct InkCoarseOut {
    pub ink_x4: Vec<u16>,
    pub detail_inputs: DetailInputs,
}

pub(super) struct TrtBackend {
    encode_detect: TrtSession,
    ink_coarse_portrait: TrtSession,
    ink_coarse_landscape: TrtSession,
    ink_strip: TrtSession,
    detail: TrtSession,
    stream: Stream,
}

pub(super) struct OrtBackend {
    encode_detect: OrtSession,
    ink_coarse: OrtSession,
    ink_strip: OrtSession,
    detail: OrtSession,
}

pub(super) enum Backend {
    TensorRt(Box<TrtBackend>),
    Onnx(Box<OrtBackend>),
}

impl std::fmt::Debug for Backend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Backend").finish_non_exhaustive()
    }
}

fn to_f16(bits: &[u16]) -> Vec<f16> {
    bits.iter().map(|&b| f16::from_bits(b)).collect()
}

fn from_f16(values: &[f16]) -> Vec<u16> {
    values.iter().map(|v| v.to_bits()).collect()
}

impl Backend {
    pub(super) fn load_tensorrt(
        device: u32,
        enc_path: &Path,
        inkc_path: &Path,
        inks_path: &Path,
        det_path: &Path,
        dtype_tag: &str,
    ) -> Result<Self> {
        let stream = Stream::new(device)?;
        let encode_detect = tensorrt_session(
            device,
            enc_path,
            &format!("koharu-layout-3-encode-detect-{dtype_tag}"),
            false,
            &[
                sr(
                    "x",
                    &[1, 3, 864, 768],
                    &[1, 3, 1536, 1088],
                    &[1, 3, 1536, 1536],
                ),
                sr(
                    "vit_x",
                    &[1, 3, 480, 432],
                    &[1, 3, 864, 608],
                    &[1, 3, 864, 864],
                ),
                sr("rope_cos", &[30, 27, 64], &[54, 38, 64], &[54, 54, 64]),
                sr("rope_sin", &[30, 27, 64], &[54, 38, 64], &[54, 54, 64]),
                sr(
                    "enc_place",
                    &[1, 27, 24, 256],
                    &[1, 48, 34, 256],
                    &[1, 48, 48, 256],
                ),
                sr(
                    "anc0",
                    &[1, 108, 96, 5],
                    &[1, 192, 136, 5],
                    &[1, 192, 192, 5],
                ),
                sr("anc1", &[1, 54, 48, 5], &[1, 96, 68, 5], &[1, 96, 96, 5]),
                sr("anc2", &[1, 27, 24, 5], &[1, 48, 34, 5], &[1, 48, 48, 5]),
            ],
        )?;
        let ink_coarse_portrait = open_ink_coarse_trt(
            device,
            inkc_path,
            &format!("koharu-layout-3-ink-coarse-portrait-{dtype_tag}"),
            (1280, 768),
            (1536, 1088),
            (1536, 1280),
        )?;
        let ink_coarse_landscape = open_ink_coarse_trt(
            device,
            inkc_path,
            &format!("koharu-layout-3-ink-coarse-landscape-{dtype_tag}"),
            (864, 1280),
            (1088, 1536),
            (1280, 1536),
        )?;
        let ink_strip = tensorrt_session(
            device,
            inks_path,
            &format!("koharu-layout-3-ink-strip-s8-{dtype_tag}"),
            false,
            &[
                sr(
                    "y_strip",
                    &[1, 3, 64, 768],
                    &[1, 3, 208, 1088],
                    &[1, 3, 224, 1536],
                ),
                sr(
                    "up_strip",
                    &[1, 96, 64, 768],
                    &[1, 96, 208, 1088],
                    &[1, 96, 224, 1536],
                ),
            ],
        )?;
        let detail = tensorrt_session(
            device,
            det_path,
            &format!("koharu-layout-3-detail-full-{dtype_tag}"),
            false,
            &[
                sr(
                    "context_strip",
                    &[1, 1792, 54, 48],
                    &[1, 1792, 96, 68],
                    &[1, 1792, 96, 96],
                ),
                sr(
                    "y_strip",
                    &[1, 3, 864, 768],
                    &[1, 3, 1536, 1088],
                    &[1, 3, 1536, 1536],
                ),
                sr(
                    "ink_prior_strip",
                    &[1, 3, 864, 768],
                    &[1, 3, 1536, 1088],
                    &[1, 3, 1536, 1536],
                ),
            ],
        )?;
        Ok(Self::TensorRt(Box::new(TrtBackend {
            encode_detect,
            ink_coarse_portrait,
            ink_coarse_landscape,
            ink_strip,
            detail,
            stream,
        })))
    }

    pub(super) fn load_onnx(
        device: &Device,
        enc_path: &Path,
        inkc_path: &Path,
        inks_path: &Path,
        det_path: &Path,
    ) -> Result<Self> {
        Ok(Self::Onnx(Box::new(OrtBackend {
            encode_detect: onnx_session(device, enc_path, Shapes::Dynamic)?,
            ink_coarse: onnx_session(device, inkc_path, Shapes::Dynamic)?,
            ink_strip: onnx_session(device, inks_path, Shapes::Dynamic)?,
            detail: onnx_session(device, det_path, Shapes::Dynamic)?,
        })))
    }

    pub(super) fn encode_detect(
        &mut self,
        page: &PreprocessedPage,
        tables: &BucketTables,
    ) -> Result<EncodeDetectOut> {
        let (bh, bw) = (page.bucket.bucket_h, page.bucket.bucket_w);
        let (h32, w32) = (tables.h32, tables.w32);
        match self {
            Self::TensorRt(trt) => {
                let TrtBackend {
                    encode_detect,
                    stream,
                    ..
                } = trt.as_mut();
                let x_buf = DeviceBuffer::from_slice(&page.x, stream)?;
                let vit_buf = DeviceBuffer::from_slice(&page.vit_x_half, stream)?;
                let cos_buf = DeviceBuffer::from_slice(&tables.rope_cos, stream)?;
                let sin_buf = DeviceBuffer::from_slice(&tables.rope_sin, stream)?;
                let enc_buf = DeviceBuffer::from_slice(&tables.enc_place, stream)?;
                let anc0_buf = DeviceBuffer::from_slice(&tables.anc0, stream)?;
                let anc1_buf = DeviceBuffer::from_slice(&tables.anc1, stream)?;
                let anc2_buf = DeviceBuffer::from_slice(&tables.anc2, stream)?;

                let boxes_buf = DeviceBuffer::new(PROPOSALS * 4 * F32, stream)?;
                let score_buf = DeviceBuffer::new(PROPOSALS * F32, stream)?;
                let kind_buf = DeviceBuffer::new(PROPOSALS * I64, stream)?;
                let check_buf = DeviceBuffer::new(PROPOSALS * F32, stream)?;
                let read_buf = DeviceBuffer::new(PROPOSALS * 2 * LAST_CHANNELS * F32, stream)?;

                let m0 = DeviceBuffer::new(96 * (8 * h32) * (8 * w32) * HALF, stream)?;
                let m1 = DeviceBuffer::new(192 * (4 * h32) * (4 * w32) * HALF, stream)?;
                let m2 = DeviceBuffer::new(384 * (2 * h32) * (2 * w32) * HALF, stream)?;
                let m3 = DeviceBuffer::new(768 * h32 * w32 * HALF, stream)?;
                let v_bytes = 1024 * tables.hv * tables.wv * HALF;
                let v0 = DeviceBuffer::new(v_bytes, stream)?;
                let v1 = DeviceBuffer::new(v_bytes, stream)?;
                let v2 = DeviceBuffer::new(v_bytes, stream)?;

                let (h32i, w32i) = (h32 as i64, w32 as i64);
                let x_shape = [1, 3, bh as i64, bw as i64];
                let vit_shape = [1, 3, tables.vh as i64, tables.vw as i64];
                let rope_shape = [tables.hv as i64, tables.wv as i64, ROPE_HEAD_DIM as i64];
                let enc_shape = [1, h32i, w32i, ENC_DIM as i64];
                let anc0_shape = [1, 4 * h32i, 4 * w32i, 5];
                let anc1_shape = [1, 2 * h32i, 2 * w32i, 5];
                let anc2_shape = [1, h32i, w32i, 5];

                encode_detect.run(
                    &[
                        Binding::input("x", &x_buf, &x_shape),
                        Binding::input("vit_x", &vit_buf, &vit_shape),
                        Binding::input("rope_cos", &cos_buf, &rope_shape),
                        Binding::input("rope_sin", &sin_buf, &rope_shape),
                        Binding::input("enc_place", &enc_buf, &enc_shape),
                        Binding::input("anc0", &anc0_buf, &anc0_shape),
                        Binding::input("anc1", &anc1_buf, &anc1_shape),
                        Binding::input("anc2", &anc2_buf, &anc2_shape),
                        Binding::output("boxes", &boxes_buf),
                        Binding::output("score", &score_buf),
                        Binding::output("kind", &kind_buf),
                        Binding::output("check_logit", &check_buf),
                        Binding::output("read_all", &read_buf),
                        Binding::output("m0", &m0),
                        Binding::output("m1", &m1),
                        Binding::output("m2", &m2),
                        Binding::output("m3", &m3),
                        Binding::output("v0", &v0),
                        Binding::output("v1", &v1),
                        Binding::output("v2", &v2),
                    ],
                    stream,
                )?;

                let mut boxes = vec![0.0_f32; PROPOSALS * 4];
                let mut score = vec![0.0_f32; PROPOSALS];
                let mut kind = vec![0_i64; PROPOSALS];
                let mut check_logit = vec![0.0_f32; PROPOSALS];
                let mut read_all = vec![0.0_f32; PROPOSALS * 2 * LAST_CHANNELS];
                boxes_buf.download(&mut boxes, stream)?;
                score_buf.download(&mut score, stream)?;
                kind_buf.download(&mut kind, stream)?;
                check_buf.download(&mut check_logit, stream)?;
                read_buf.download(&mut read_all, stream)?;
                Ok(EncodeDetectOut {
                    boxes,
                    score,
                    kind,
                    check_logit,
                    read_all,
                    features: FeatureMaps::Gpu {
                        m0,
                        m1,
                        m2,
                        m3,
                        v0,
                        v1,
                        v2,
                    },
                })
            }
            Self::Onnx(ort) => {
                let encode_detect = &mut ort.encode_detect;
                let vit_x = to_f16(&page.vit_x_half);
                let rope_cos = to_f16(&tables.rope_cos);
                let rope_sin = to_f16(&tables.rope_sin);
                let outputs = encode_detect.run(ort::inputs![
                    "x" => TensorRef::from_array_view(([1, 3, bh, bw], page.x.as_slice()))?,
                    "vit_x" => TensorRef::from_array_view(([1, 3, tables.vh, tables.vw], vit_x.as_slice()))?,
                    "rope_cos" => TensorRef::from_array_view(([tables.hv, tables.wv, ROPE_HEAD_DIM], rope_cos.as_slice()))?,
                    "rope_sin" => TensorRef::from_array_view(([tables.hv, tables.wv, ROPE_HEAD_DIM], rope_sin.as_slice()))?,
                    "enc_place" => TensorRef::from_array_view(([1, h32, w32, ENC_DIM], tables.enc_place.as_slice()))?,
                    "anc0" => TensorRef::from_array_view(([1, 4 * h32, 4 * w32, 5], tables.anc0.as_slice()))?,
                    "anc1" => TensorRef::from_array_view(([1, 2 * h32, 2 * w32, 5], tables.anc1.as_slice()))?,
                    "anc2" => TensorRef::from_array_view(([1, h32, w32, 5], tables.anc2.as_slice()))?,
                ])?;
                Ok(EncodeDetectOut {
                    boxes: outputs["boxes"].try_extract_tensor::<f32>()?.1.to_vec(),
                    score: outputs["score"].try_extract_tensor::<f32>()?.1.to_vec(),
                    kind: outputs["kind"].try_extract_tensor::<i64>()?.1.to_vec(),
                    check_logit: outputs["check_logit"]
                        .try_extract_tensor::<f32>()?
                        .1
                        .to_vec(),
                    read_all: outputs["read_all"].try_extract_tensor::<f32>()?.1.to_vec(),
                    features: FeatureMaps::Host {
                        m0: outputs["m0"].try_extract_tensor::<f16>()?.1.to_vec(),
                        m1: outputs["m1"].try_extract_tensor::<f16>()?.1.to_vec(),
                        m2: outputs["m2"].try_extract_tensor::<f16>()?.1.to_vec(),
                        m3: outputs["m3"].try_extract_tensor::<f16>()?.1.to_vec(),
                        v0: outputs["v0"].try_extract_tensor::<f16>()?.1.to_vec(),
                        v1: outputs["v1"].try_extract_tensor::<f16>()?.1.to_vec(),
                        v2: outputs["v2"].try_extract_tensor::<f16>()?.1.to_vec(),
                    },
                })
            }
        }
    }

    pub(super) fn ink_coarse(
        &mut self,
        page: &PreprocessedPage,
        tables: &BucketTables,
        features: FeatureMaps,
    ) -> Result<InkCoarseOut> {
        let (bh, bw) = (page.bucket.bucket_h, page.bucket.bucket_w);
        let (h32, w32) = (tables.h32, tables.w32);
        match (self, features) {
            (
                Self::TensorRt(trt),
                FeatureMaps::Gpu {
                    m0,
                    m1,
                    m2,
                    m3,
                    v0,
                    v1,
                    v2,
                },
            ) => {
                let TrtBackend {
                    ink_coarse_portrait,
                    ink_coarse_landscape,
                    stream,
                    ..
                } = trt.as_mut();
                let y_buf = DeviceBuffer::from_slice(&page.y_half, stream)?;
                let ink_x4_len = 96 * (bh / 4) * (bw / 4);
                let context_len = 1792 * (bh / 16) * (bw / 16);
                let ink_x4_buf = DeviceBuffer::new(ink_x4_len * HALF, stream)?;
                let context_buf = DeviceBuffer::new(context_len * HALF, stream)?;

                let (h32i, w32i) = (h32 as i64, w32 as i64);
                let y_shape = [1, 3, bh as i64, bw as i64];
                let m0_shape = [1, 96, 8 * h32i, 8 * w32i];
                let m1_shape = [1, 192, 4 * h32i, 4 * w32i];
                let m2_shape = [1, 384, 2 * h32i, 2 * w32i];
                let m3_shape = [1, 768, h32i, w32i];
                let v_shape = [1, 1024, tables.hv as i64, tables.wv as i64];

                let session = if bh >= bw {
                    ink_coarse_portrait
                } else {
                    ink_coarse_landscape
                };
                session.run(
                    &[
                        Binding::input("y", &y_buf, &y_shape),
                        Binding::input("m0", &m0, &m0_shape),
                        Binding::input("m1", &m1, &m1_shape),
                        Binding::input("m2", &m2, &m2_shape),
                        Binding::input("m3", &m3, &m3_shape),
                        Binding::input("v0", &v0, &v_shape),
                        Binding::input("v1", &v1, &v_shape),
                        Binding::input("v2", &v2, &v_shape),
                        Binding::output("ink_x4", &ink_x4_buf),
                        Binding::output("context", &context_buf),
                    ],
                    stream,
                )?;
                drop((m0, m1, m2, m3, v0, v1, v2));
                let mut ink_x4 = vec![0u16; ink_x4_len];
                ink_x4_buf.download(&mut ink_x4, stream)?;
                Ok(InkCoarseOut {
                    ink_x4,
                    detail_inputs: DetailInputs::Gpu {
                        context: context_buf,
                        y: y_buf,
                    },
                })
            }
            (
                Self::Onnx(ort),
                FeatureMaps::Host {
                    m0,
                    m1,
                    m2,
                    m3,
                    v0,
                    v1,
                    v2,
                },
            ) => {
                let ink_coarse = &mut ort.ink_coarse;
                let y = to_f16(&page.y_half);
                let outputs = ink_coarse.run(ort::inputs![
                    "y" => TensorRef::from_array_view(([1, 3, bh, bw], y.as_slice()))?,
                    "m0" => TensorRef::from_array_view(([1, 96, 8 * h32, 8 * w32], m0.as_slice()))?,
                    "m1" => TensorRef::from_array_view(([1, 192, 4 * h32, 4 * w32], m1.as_slice()))?,
                    "m2" => TensorRef::from_array_view(([1, 384, 2 * h32, 2 * w32], m2.as_slice()))?,
                    "m3" => TensorRef::from_array_view(([1, 768, h32, w32], m3.as_slice()))?,
                    "v0" => TensorRef::from_array_view(([1, 1024, tables.hv, tables.wv], v0.as_slice()))?,
                    "v1" => TensorRef::from_array_view(([1, 1024, tables.hv, tables.wv], v1.as_slice()))?,
                    "v2" => TensorRef::from_array_view(([1, 1024, tables.hv, tables.wv], v2.as_slice()))?,
                ])?;
                Ok(InkCoarseOut {
                    ink_x4: from_f16(outputs["ink_x4"].try_extract_tensor::<f16>()?.1),
                    detail_inputs: DetailInputs::Host {
                        context: outputs["context"].try_extract_tensor::<f16>()?.1.to_vec(),
                        y,
                    },
                })
            }
            _ => unreachable!("feature map storage matches backend"),
        }
    }

    pub(super) fn ink_strip(
        &mut self,
        y_strip: &[u16],
        up_strip: &[u16],
        strip_h: usize,
        w_pad: usize,
        last_strip: &mut Vec<u16>,
        ink_out_strip: &mut Vec<u16>,
    ) -> Result<()> {
        ensure!(y_strip.len() == 3 * strip_h * w_pad);
        ensure!(up_strip.len() == 96 * strip_h * w_pad);
        match self {
            Self::TensorRt(trt) => {
                let TrtBackend {
                    ink_strip, stream, ..
                } = trt.as_mut();
                let y_buf = DeviceBuffer::from_slice(y_strip, stream)?;
                let up_buf = DeviceBuffer::from_slice(up_strip, stream)?;
                let last_len = LAST_CHANNELS * strip_h * w_pad;
                let ink_out_len = 2 * strip_h * w_pad;
                let last_buf = DeviceBuffer::new(last_len * HALF, stream)?;
                let ink_out_buf = DeviceBuffer::new(ink_out_len * HALF, stream)?;
                let y_shape = [1, 3, strip_h as i64, w_pad as i64];
                let up_shape = [1, 96, strip_h as i64, w_pad as i64];
                ink_strip.run(
                    &[
                        Binding::input("y_strip", &y_buf, &y_shape),
                        Binding::input("up_strip", &up_buf, &up_shape),
                        Binding::output("last_strip", &last_buf),
                        Binding::output("ink_out_strip", &ink_out_buf),
                    ],
                    stream,
                )?;
                ink_out_strip.resize(ink_out_len, 0);
                last_strip.resize(last_len, 0);
                ink_out_buf.download(ink_out_strip, stream)?;
                last_buf.download(last_strip, stream)?;
                Ok(())
            }
            Self::Onnx(ort) => {
                let ink_strip = &mut ort.ink_strip;
                let y = to_f16(y_strip);
                let up = to_f16(up_strip);
                let outputs = ink_strip.run(ort::inputs![
                    "y_strip" => TensorRef::from_array_view(([1, 3, strip_h, w_pad], y.as_slice()))?,
                    "up_strip" => TensorRef::from_array_view(([1, 96, strip_h, w_pad], up.as_slice()))?,
                ])?;
                ink_out_strip.clear();
                ink_out_strip.extend(
                    outputs["ink_out_strip"]
                        .try_extract_tensor::<f16>()?
                        .1
                        .iter()
                        .map(|v| v.to_bits()),
                );
                last_strip.clear();
                last_strip.extend(
                    outputs["last_strip"]
                        .try_extract_tensor::<f16>()?
                        .1
                        .iter()
                        .map(|v| v.to_bits()),
                );
                Ok(())
            }
        }
    }

    pub(super) fn detail(
        &mut self,
        inputs: DetailInputs,
        ink_prior: &[u16],
        h_pad: usize,
        w_pad: usize,
    ) -> Result<Vec<f32>> {
        let (h16, w16) = (h_pad / 16, w_pad / 16);
        ensure!(ink_prior.len() == 3 * h_pad * w_pad);
        match (self, inputs) {
            (Self::TensorRt(trt), DetailInputs::Gpu { context, y }) => {
                let TrtBackend { detail, stream, .. } = trt.as_mut();
                let prior_buf = DeviceBuffer::from_slice(ink_prior, stream)?;
                let more_len = 2 * h_pad * w_pad;
                let more_buf = DeviceBuffer::new(more_len * F32, stream)?;
                let ctx_shape = [1, 1792, h16 as i64, w16 as i64];
                let img_shape = [1, 3, h_pad as i64, w_pad as i64];
                detail.run(
                    &[
                        Binding::input("context_strip", &context, &ctx_shape),
                        Binding::input("y_strip", &y, &img_shape),
                        Binding::input("ink_prior_strip", &prior_buf, &img_shape),
                        Binding::output("more_strip", &more_buf),
                    ],
                    stream,
                )?;
                drop((context, y, prior_buf));
                let mut more = vec![0.0_f32; more_len];
                more_buf.download(&mut more, stream)?;
                Ok(more)
            }
            (Self::Onnx(ort), DetailInputs::Host { context, y }) => {
                let detail = &mut ort.detail;
                let prior = to_f16(ink_prior);
                let outputs = detail.run(ort::inputs![
                    "context_strip" => TensorRef::from_array_view(([1, 1792, h16, w16], context.as_slice()))?,
                    "y_strip" => TensorRef::from_array_view(([1, 3, h_pad, w_pad], y.as_slice()))?,
                    "ink_prior_strip" => TensorRef::from_array_view(([1, 3, h_pad, w_pad], prior.as_slice()))?,
                ])?;
                Ok(outputs["more_strip"]
                    .try_extract_tensor::<f32>()?
                    .1
                    .to_vec())
            }
            _ => unreachable!("detail inputs match backend"),
        }
    }
}
