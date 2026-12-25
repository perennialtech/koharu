//! Manga lettering detection and stroke/outline segmentation with `koharu-layout-3` (`apexM7`).
//!
//! Upstream checkpoint (DINOv3 License):
//! https://huggingface.co/mayocream/koharu-layout-3-rc/tree/7967b2ae8d6a79de0b21ca0181f163f274b33b1b
//! Standalone ONNX exports (DINOv3 License):
//! https://huggingface.co/perennialtech/koharu-layout-3-onnx/tree/bf784f89ca38e0bb7e4307698d297e3c650a161a

mod backend;
mod processor;
mod typography;

use std::{path::Path, time::Instant};

use anyhow::{Context, Result, bail, ensure};
use half::f16;
use image::DynamicImage;
use serde::{Deserialize, Serialize};

pub use self::{
    processor::{KoharuLayoutDetection, KoharuLayoutDetections, KoharuLayoutMask},
    typography::{Outline, Typography},
};

use self::{
    backend::Backend,
    processor::{
        BoxCropLogits, BucketTables, INK_HALO, LAST_CHANNELS, N_INK_STRIPS, choose_and_filter,
        decode_detections, larger_strip_into, paint_strip_boxes, preprocess,
        slice_planar_rows_into,
    },
};

pub const DINOV3_LICENSE_URL: &str = "https://huggingface.co/perennialtech/koharu-layout-3-onnx/blob/bf784f89ca38e0bb7e4307698d297e3c650a161a/licenses/DINOv3.md";

/// Static `(height, width)` buckets shared with `koharu-lab`'s `apexm7_pipeline.py`
/// (multiples of 32, area <= 1,671,168): portrait, spread, square, tall/4koma, wide.
pub(super) const BUCKETS_5: [(usize, usize); 5] = [
    (1536, 1088),
    (1088, 1536),
    (1280, 1280),
    (1536, 768),
    (864, 1536),
];

pub(super) const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub(super) const STD: [f32; 3] = [0.229, 0.224, 0.225];

crate::model_repository!("perennialtech/koharu-layout-3-onnx" @ "bf784f89ca38e0bb7e4307698d297e3c650a161a" {
    BF16_CONFIG = "bf16/config-bf16.json",
    BF16_ENCODE_DETECT = "bf16/koharu-layout-3-encode-detect-bf16.onnx",
    BF16_INK_COARSE = "bf16/koharu-layout-3-ink-coarse-bf16.onnx",
    BF16_INK_STRIP = "bf16/koharu-layout-3-ink-strip-bf16.onnx",
    BF16_DETAIL = "bf16/koharu-layout-3-detail-bf16.onnx",
    FP16_CONFIG = "fp16/config-fp16.json",
    FP16_ENCODE_DETECT = "fp16/koharu-layout-3-encode-detect-fp16.onnx",
    FP16_INK_COARSE = "fp16/koharu-layout-3-ink-coarse-fp16.onnx",
    FP16_INK_STRIP = "fp16/koharu-layout-3-ink-strip-fp16.onnx",
    FP16_DETAIL = "fp16/koharu-layout-3-detail-fp16.onnx",
});

/// Precision variant of the exported `perennialtech/koharu-layout-3-onnx` graphs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum Precision {
    /// Native BF16 export (Ampere+ / SM >= 8.0 TensorRT-RTX).
    Bf16,
    /// Surgical FP16 export (Turing SM 7.5 TensorRT-RTX and ORT CPU/CUDA fallback).
    Fp16,
}

impl Precision {
    #[inline]
    pub(super) fn encode(self, value: f32) -> u16 {
        match self {
            Self::Bf16 => {
                let bits = value.to_bits();
                let rounding_bias = 0x7FFF_u32 + ((bits >> 16) & 1);
                ((bits.wrapping_add(rounding_bias)) >> 16) as u16
            }
            Self::Fp16 => f16::from_f32(value).to_bits(),
        }
    }

    #[inline]
    pub(super) fn decode(self, bits: u16) -> f32 {
        match self {
            Self::Bf16 => f32::from_bits(u32::from(bits) << 16),
            Self::Fp16 => f16::from_bits(bits).to_f32(),
        }
    }
}

/// Loader options for [`KoharuLayout3`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct KoharuLayout3Options {
    /// Must be `true` to confirm acceptance of Meta's DINOv3 License before
    /// any weight file is downloaded or loaded.
    pub accept_dinov3_license: bool,
}

/// Detection thresholds for `koharu-layout-3` (`apexM7`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct KoharuLayout3Thresholds {
    pub text: f32,
    pub onomatopoeia: f32,
}

impl Default for KoharuLayout3Thresholds {
    fn default() -> Self {
        Self {
            text: 0.25,
            onomatopoeia: 0.40,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
struct ExportConfigFile {
    config: ModelHyperparams,
    conv_out1_bias: [f32; 2],
}

#[derive(Clone, Debug, Deserialize)]
pub(super) struct ModelHyperparams {
    pub vit_scale: f64,
    pub proposals: usize,
    pub bar: f32,
    pub rule: ChooseRule,
    pub low: f32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
pub(super) struct ChooseRule {
    pub share: f32,
    pub bar: f32,
    pub second_chance: f32,
}

impl ExportConfigFile {
    fn from_file(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)
            .with_context(|| format!("failed to read koharu-layout-3 config {}", path.display()))?;
        let parsed: Self = serde_json::from_slice(&bytes).with_context(|| {
            format!("failed to parse koharu-layout-3 config {}", path.display())
        })?;
        ensure!(
            parsed.config.proposals == 100,
            "koharu-layout-3 export expects 100 proposals, got {}",
            parsed.config.proposals
        );
        Ok(parsed)
    }
}

/// Fails closed when the caller has not explicitly accepted Meta's DINOv3
/// License before downloading or loading `koharu-layout-3` weights.
pub fn require_dinov3_license(accepted: bool) -> Result<()> {
    if accepted {
        return Ok(());
    }
    bail!(
        "koharu-layout-3 weights are derived from Meta DINOv3 and distributed under the DINOv3 License ({DINOV3_LICENSE_URL}). \
         Review the license and explicitly opt in before downloading weights by passing --accept-dinov3-license, \
         setting KOHARU_ACCEPT_DINOV3_LICENSE=1, or setting `accept_dinov3_license = true` under `[detection]` in ~/.koharu/config.toml."
    );
}

#[derive(Debug)]
pub struct KoharuLayout3 {
    backend: Backend,
    config: ExportConfigFile,
    precision: Precision,
    bucket_tables: Vec<BucketTables>,
}

impl KoharuLayout3 {
    /// Loads `koharu-layout-3` (`apexM7`) onto `device`.
    ///
    /// Fails closed before resolving or downloading any Hugging Face file when
    /// `options.accept_dinov3_license` is `false`.
    pub async fn load(device: crate::Device, options: KoharuLayout3Options) -> Result<Self> {
        require_dinov3_license(options.accept_dinov3_license)?;

        // Ampere+ TensorRT-RTX uses native BF16; Turing (SM 7.5) TensorRT-RTX
        // and ONNX Runtime CPU/CUDA fallbacks use the surgical FP16 export
        // (ORT CPU lacks BF16 Sigmoid).
        let trt_index = crate::backend::tensorrt_device(device, 75);
        let precision = if trt_index.is_some() && device.compute_capability() >= 80 {
            Precision::Bf16
        } else {
            Precision::Fp16
        };

        let (config_file, enc_file, inkc_file, inks_file, det_file, dtype_tag) = match precision {
            Precision::Bf16 => (
                BF16_CONFIG,
                BF16_ENCODE_DETECT,
                BF16_INK_COARSE,
                BF16_INK_STRIP,
                BF16_DETAIL,
                "bf16",
            ),
            Precision::Fp16 => (
                FP16_CONFIG,
                FP16_ENCODE_DETECT,
                FP16_INK_COARSE,
                FP16_INK_STRIP,
                FP16_DETAIL,
                "fp16",
            ),
        };

        let (config_path, enc_path, inkc_path, inks_path, det_path) = tokio::try_join!(
            config_file.resolve(),
            enc_file.resolve(),
            inkc_file.resolve(),
            inks_file.resolve(),
            det_file.resolve(),
        )
        .context("failed to resolve koharu-layout-3 ONNX artifacts")?;

        let config = ExportConfigFile::from_file(&config_path)?;
        let bucket_tables = BucketTables::build_all(config.config.vit_scale, precision);

        let backend = if let Some(index) = trt_index {
            tokio_rayon::spawn(move || {
                Backend::load_tensorrt(
                    index, &enc_path, &inkc_path, &inks_path, &det_path, dtype_tag,
                )
            })
            .await
            .context("failed to load koharu-layout-3 on TensorRT-RTX")?
        } else {
            tokio_rayon::spawn(move || {
                Backend::load_onnx(&device, &enc_path, &inkc_path, &inks_path, &det_path)
            })
            .await
            .context("failed to load koharu-layout-3 on ONNX Runtime")?
        };

        Ok(Self {
            backend,
            config,
            precision,
            bucket_tables,
        })
    }

    #[must_use]
    pub fn recommended_thresholds(&self) -> KoharuLayout3Thresholds {
        KoharuLayout3Thresholds {
            text: self.config.config.bar,
            ..KoharuLayout3Thresholds::default()
        }
    }

    pub fn inference(
        &mut self,
        image: &DynamicImage,
        thresholds: KoharuLayout3Thresholds,
    ) -> Result<KoharuLayoutDetections> {
        for (name, value) in [
            ("text", thresholds.text),
            ("onomatopoeia", thresholds.onomatopoeia),
        ] {
            ensure!(
                value.is_finite() && (0.0..=1.0).contains(&value),
                "{name} threshold must be between 0 and 1, got {value}"
            );
        }

        let t_start = Instant::now();
        let page = preprocess(image, self.config.config.vit_scale, self.precision)?;
        let t_pre = t_start.elapsed();

        let tables = &self.bucket_tables[page.bucket.index];
        let enc_out = self.backend.encode_detect(&page, tables)?;
        let t_enc = t_start.elapsed();

        let selected = choose_and_filter(
            &self.config.config,
            &enc_out.boxes,
            &enc_out.score,
            &enc_out.kind,
            &enc_out.check_logit,
            thresholds,
        );
        if selected.proposals.is_empty() {
            tracing::debug!(
                pre_ms = t_pre.as_secs_f64() * 1e3,
                enc_ms = (t_enc - t_pre).as_secs_f64() * 1e3,
                total_ms = t_start.elapsed().as_secs_f64() * 1e3,
                "layout3_split_empty"
            );
            return Ok(KoharuLayoutDetections {
                image_width: page.orig_w,
                image_height: page.orig_h,
                detections: Vec::new(),
            });
        }

        let read_sel: Vec<[f32; 2 * LAST_CHANNELS]> = selected
            .proposals
            .iter()
            .map(|p| {
                let start = p.index * 2 * LAST_CHANNELS;
                enc_out.read_all[start..start + 2 * LAST_CHANNELS]
                    .try_into()
                    .expect("read_all row has 2*192 floats")
            })
            .collect();

        let inkc_out = self.backend.ink_coarse(&page, tables, enc_out.features)?;
        let t_inkc = t_start.elapsed();

        let (h_pad, w_pad) = (page.bucket.bucket_h, page.bucket.bucket_w);
        let plane_pad = h_pad * w_pad;
        let low = self.config.config.low;
        let bias = self.config.conv_out1_bias;

        let mut ink_out = vec![0u16; 2 * plane_pad];
        let mut prior = vec![low; 2 * plane_pad];
        let mut box_logits: Vec<BoxCropLogits> = selected
            .proposals
            .iter()
            .map(|p| BoxCropLogits::new(p.bbox, page.bucket.fit_w, page.bucket.fit_h, low))
            .collect();

        let strip_h = h_pad.div_ceil(N_INK_STRIPS).div_ceil(4) * 4;
        let max_strip_h = (strip_h + 2 * INK_HALO).min(h_pad);
        let mut up_strip = Vec::with_capacity(96 * max_strip_h * w_pad);
        let mut y_strip = Vec::with_capacity(3 * max_strip_h * w_pad);
        let mut last_strip = Vec::with_capacity(LAST_CHANNELS * max_strip_h * w_pad);
        let mut ink_out_strip = Vec::with_capacity(2 * max_strip_h * w_pad);

        let mut sy0 = 0;
        while sy0 < h_pad {
            let sy1 = (sy0 + strip_h).min(h_pad);
            let py0 = sy0.saturating_sub(INK_HALO);
            let py1 = (sy1 + INK_HALO).min(h_pad);
            let sh = py1 - py0;

            larger_strip_into(
                &inkc_out.ink_x4,
                96,
                h_pad / 4,
                w_pad / 4,
                h_pad,
                w_pad,
                py0,
                py1,
                self.precision,
                &mut up_strip,
            );
            slice_planar_rows_into(&page.y_half, 3, h_pad, w_pad, py0, py1, &mut y_strip);

            self.backend.ink_strip(
                &y_strip,
                &up_strip,
                sh,
                w_pad,
                &mut last_strip,
                &mut ink_out_strip,
            )?;

            let oy0 = sy0 - py0;
            let valid_rows = sy1 - sy0;
            for c in 0..2 {
                let src_off = (c * sh + oy0) * w_pad;
                let dst_off = c * plane_pad + sy0 * w_pad;
                ink_out[dst_off..dst_off + valid_rows * w_pad]
                    .copy_from_slice(&ink_out_strip[src_off..src_off + valid_rows * w_pad]);
            }

            paint_strip_boxes(
                &last_strip,
                py0,
                py1,
                sy0,
                sy1,
                w_pad,
                &read_sel,
                bias,
                low,
                selected.n_text,
                self.precision,
                &mut box_logits,
                &mut prior,
            );
            sy0 = sy1;
        }
        drop((
            up_strip,
            y_strip,
            last_strip,
            ink_out_strip,
            inkc_out.ink_x4,
        ));
        let t_inks = t_start.elapsed();

        let mut ink_prior = vec![0u16; 3 * plane_pad];
        ink_prior[..2 * plane_pad].copy_from_slice(&ink_out);
        for i in 0..plane_pad {
            ink_prior[2 * plane_pad + i] =
                self.precision.encode(prior[i].max(prior[plane_pad + i]));
        }
        drop((ink_out, prior));

        let more = self
            .backend
            .detail(inkc_out.detail_inputs, &ink_prior, h_pad, w_pad)?;
        drop(ink_prior);
        let t_det = t_start.elapsed();

        let result = decode_detections(&page, &selected, &box_logits, &more, low);
        tracing::debug!(
            pre_ms = t_pre.as_secs_f64() * 1e3,
            enc_ms = (t_enc - t_pre).as_secs_f64() * 1e3,
            inkc_ms = (t_inkc - t_enc).as_secs_f64() * 1e3,
            inks_ms = (t_inks - t_inkc).as_secs_f64() * 1e3,
            det_ms = (t_det - t_inks).as_secs_f64() * 1e3,
            post_ms = (t_start.elapsed() - t_det).as_secs_f64() * 1e3,
            boxes = result.detections.len(),
            "layout3_split"
        );
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn load_fails_closed_without_dinov3_license_acceptance() {
        let error = KoharuLayout3::load(crate::Device::Cpu, KoharuLayout3Options::default())
            .await
            .expect_err(
                "must refuse to download or load without explicit DINOv3 license acceptance",
            );
        let message = error.to_string();
        assert!(message.contains(DINOV3_LICENSE_URL), "{message}");
        assert!(message.contains("--accept-dinov3-license"), "{message}");
        assert!(
            message.contains("KOHARU_ACCEPT_DINOV3_LICENSE=1"),
            "{message}"
        );
        assert!(
            message.contains("accept_dinov3_license = true"),
            "{message}"
        );
    }
}
