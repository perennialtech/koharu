//! Preprocessing, precomputed RoPE/anchor tables, upstream `choose()`, NMS,
//! tiled strip upsampling, and per-box mask decoding for `koharu-layout-3` (`apexM7`).
//!
//! Matches `koharu-lab/exports/koharu-onnx/koharu-layout-3/{export.py,verify_trt.py}`
//! and `koharu-lab/projects/manga-inpaint/src/koharu_manga_inpaint/apexm7_pipeline.py`.

use std::sync::Arc;

use anyhow::{Result, anyhow, ensure};
use fast_image_resize::{FilterType, ResizeAlg, ResizeOptions, pixels::U8x3};
use half::bf16;
use image::{DynamicImage, Rgb, RgbImage};
use rayon::prelude::*;
use serde::Serialize;

use super::{BUCKETS_5, KoharuLayout3Thresholds, MEAN, ModelHyperparams, Precision, STD};

const LETTERING_NMS_IOU: f32 = 0.50;
pub(super) const N_INK_STRIPS: usize = 8;
pub(super) const INK_HALO: usize = 8;
pub(super) const ROPE_HEAD_DIM: usize = 64;
pub(super) const ENC_DIM: usize = 256;
pub(super) const LAST_CHANNELS: usize = 192;

#[derive(Debug, Clone, Serialize)]
pub struct KoharuLayoutDetections {
    pub image_width: u32,
    pub image_height: u32,
    pub detections: Vec<KoharuLayoutDetection>,
}

#[derive(Debug, Clone, Serialize)]
pub struct KoharuLayoutDetection {
    pub label: String,
    pub score: f32,
    pub bbox: [f32; 4],
    pub area: u32,
    #[serde(skip_serializing)]
    pub mask: Arc<KoharuLayoutMask>,
    /// Per-box neural glyph-stroke mask (`ch 0`), populated by `koharu-layout-3`.
    #[serde(skip_serializing)]
    pub stroke_mask: Option<Arc<KoharuLayoutMask>>,
    /// Per-box neural outline mask (`ch 1`), populated by `koharu-layout-3`.
    #[serde(skip_serializing)]
    pub outline_mask: Option<Arc<KoharuLayoutMask>>,
}

#[derive(Debug, Clone, Default)]
pub struct KoharuLayoutMask {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl KoharuLayoutMask {
    #[must_use]
    pub fn contains(&self, x: u32, y: u32) -> bool {
        let Some(local_x) = x.checked_sub(self.x) else {
            return false;
        };
        let Some(local_y) = y.checked_sub(self.y) else {
            return false;
        };
        if local_x >= self.width || local_y >= self.height {
            return false;
        }
        self.pixels
            .get(local_y as usize * self.width as usize + local_x as usize)
            .is_some_and(|value| *value != 0)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct BucketSelection {
    pub index: usize,
    pub bucket_h: usize,
    pub bucket_w: usize,
    pub fit_h: usize,
    pub fit_w: usize,
}

/// Selects the static bucket maximizing rendered pixel area `fit_h * fit_w`
/// (tie-breaking by smallest bucket area `bucket_h * bucket_w`).
pub(super) fn select_bucket(orig_h: usize, orig_w: usize) -> BucketSelection {
    let mut best: Option<(usize, isize, BucketSelection)> = None;
    for (index, &(bh, bw)) in BUCKETS_5.iter().enumerate() {
        let scale = (bh as f64 / orig_h as f64).min(bw as f64 / orig_w as f64);
        let fh = ((orig_h as f64 * scale).round_ties_even() as usize).clamp(1, bh);
        let fw = ((orig_w as f64 * scale).round_ties_even() as usize).clamp(1, bw);
        let key = (fh * fw, -((bh * bw) as isize));
        let sel = BucketSelection {
            index,
            bucket_h: bh,
            bucket_w: bw,
            fit_h: fh,
            fit_w: fw,
        };
        if best.is_none_or(|(area, neg_b, _)| key > (area, neg_b)) {
            best = Some((key.0, key.1, sel));
        }
    }
    best.expect("BUCKETS_5 is non-empty").2
}

/// Computes `(vh, vw, hv16, wv16)` matching `export.py::vit_grid_for`.
pub(super) fn vit_grid_for(h: usize, w: usize, vit_scale: f64) -> (usize, usize, usize, usize) {
    let vh = ((h as f64 * vit_scale / 16.0).round_ties_even() as usize) * 16;
    let vw = ((w as f64 * vit_scale / 16.0).round_ties_even() as usize) * 16;
    (vh, vw, vh / 16, vw / 16)
}

#[derive(Debug)]
pub(super) struct BucketTables {
    pub vh: usize,
    pub vw: usize,
    pub hv: usize,
    pub wv: usize,
    pub h32: usize,
    pub w32: usize,
    pub rope_cos: Vec<u16>,
    pub rope_sin: Vec<u16>,
    pub enc_place: Vec<f32>,
    pub anc0: Vec<f32>,
    pub anc1: Vec<f32>,
    pub anc2: Vec<f32>,
}

impl BucketTables {
    pub(super) fn build_all(vit_scale: f64, precision: Precision) -> Vec<Self> {
        BUCKETS_5
            .iter()
            .map(|&(bh, bw)| Self::build(bh, bw, vit_scale, precision))
            .collect()
    }

    fn build(bh: usize, bw: usize, vit_scale: f64, precision: Precision) -> Self {
        let (vh, vw, hv, wv) = vit_grid_for(bh, bw, vit_scale);
        let (h32, w32) = (bh / 32, bw / 32);
        let (rope_cos, rope_sin) = build_rope_tables(hv, wv, precision);
        let enc_place = build_enc_place(h32, w32);
        let (anc0, anc1, anc2) = build_anchor_levels(h32, w32);
        Self {
            vh,
            vw,
            hv,
            wv,
            h32,
            w32,
            rope_cos,
            rope_sin,
            enc_place,
            anc0,
            anc1,
            anc2,
        }
    }
}

/// Exact replica of `export.py::build_rope_tables` (note: `turns` are rounded
/// to BF16 before multiplying, matching upstream DINOv3 training precision).
fn build_rope_tables(hv: usize, wv: usize, precision: Precision) -> (Vec<u16>, Vec<u16>) {
    let freqs = ROPE_HEAD_DIM / 4; // 16
    let turns: Vec<f32> = (0..freqs)
        .map(|k| {
            let exp = (k * 4) as f32 / ROPE_HEAD_DIM as f32;
            let raw = 1.0_f32 / 100.0_f32.powf(exp);
            bf16::from_f32(raw).to_f32()
        })
        .collect();
    let total = hv * wv * ROPE_HEAD_DIM;
    let mut cos_out = vec![0u16; total];
    let mut sin_out = vec![0u16; total];
    let two_pi = std::f32::consts::TAU;
    for y in 0..hv {
        let at_y = 2.0 * ((y as f32 + 0.5) / hv as f32) - 1.0;
        for x in 0..wv {
            let at_x = 2.0 * ((x as f32 + 0.5) / wv as f32) - 1.0;
            let base = (y * wv + x) * ROPE_HEAD_DIM;
            for k in 0..freqs {
                let (sy, cy) = (two_pi * at_y * turns[k]).sin_cos();
                let (sx, cx) = (two_pi * at_x * turns[k]).sin_cos();
                let (cy_u, sy_u) = (precision.encode(cy), precision.encode(sy));
                let (cx_u, sx_u) = (precision.encode(cx), precision.encode(sx));
                // Layout: [y_0..y_15, x_0..x_15] tiled twice -> 64 dims.
                cos_out[base + k] = cy_u;
                sin_out[base + k] = sy_u;
                cos_out[base + freqs + k] = cx_u;
                sin_out[base + freqs + k] = sx_u;
                cos_out[base + 2 * freqs + k] = cy_u;
                sin_out[base + 2 * freqs + k] = sy_u;
                cos_out[base + 3 * freqs + k] = cx_u;
                sin_out[base + 3 * freqs + k] = sx_u;
            }
        }
    }
    (cos_out, sin_out)
}

/// Exact replica of `export.py::build_enc_place` -> `[1, h32, w32, 256]`.
fn build_enc_place(h32: usize, w32: usize) -> Vec<f32> {
    let n = ENC_DIM / 4; // 64
    let omega: Vec<f32> = (0..n)
        .map(|k| 1.0_f32 / 10000.0_f32.powf(k as f32 / n as f32))
        .collect();
    let mut out = vec![0.0_f32; h32 * w32 * ENC_DIM];
    for y in 0..h32 {
        let yf = y as f32;
        for x in 0..w32 {
            let xf = x as f32;
            let base = (y * w32 + x) * ENC_DIM;
            for k in 0..n {
                let (sy, cy) = (yf * omega[k]).sin_cos();
                let (sx, cx) = (xf * omega[k]).sin_cos();
                out[base + k] = sy;
                out[base + n + k] = cy;
                out[base + 2 * n + k] = sx;
                out[base + 3 * n + k] = cx;
            }
        }
    }
    out
}

/// Exact replica of `export.py::build_anchor_levels` -> `(anc0, anc1, anc2)`.
fn build_anchor_levels(h32: usize, w32: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let build_level = |level: usize, h: usize, w: usize| -> Vec<f32> {
        let wh = 0.05_f32 * (1u32 << level) as f32;
        let mut out = vec![0.0_f32; h * w * 5];
        for y in 0..h {
            let cy = (y as f32 + 0.5) / h as f32;
            for x in 0..w {
                let cx = (x as f32 + 0.5) / w as f32;
                let a = [cx, cy, wh, wh];
                let good = a.iter().all(|&v| v > 0.01 && v < 0.99);
                let base = (y * w + x) * 5;
                for (i, &v) in a.iter().enumerate() {
                    out[base + i] = if good {
                        let c = v.clamp(1e-6, 1.0 - 1e-6);
                        (c / (1.0 - c)).ln()
                    } else {
                        1e4
                    };
                }
                out[base + 4] = if good { 1.0 } else { 0.0 };
            }
        }
        out
    };
    (
        build_level(0, 4 * h32, 4 * w32),
        build_level(1, 2 * h32, 2 * w32),
        build_level(2, h32, w32),
    )
}

pub(super) struct PreprocessedPage {
    pub orig_w: u32,
    pub orig_h: u32,
    pub bucket: BucketSelection,
    /// ImageNet-normalized `[1, 3, bucket_h, bucket_w]` FP32 tensor (white right/bottom pad).
    pub x: Vec<f32>,
    /// `x` quantized to `precision`, `[1, 3, bucket_h, bucket_w]`.
    pub y_half: Vec<u16>,
    /// Antialiased bilinear resize of `x` to `[1, 3, vh, vw]` in `precision`.
    pub vit_x_half: Vec<u16>,
}

/// Preprocesses `image` into the selected static bucket (`x`, `y_half`, `vit_x_half`),
/// using SIMD antialiased bilinear resizing for both the bucket fit and ViT downscale.
/// Because ImageNet normalization is affine, bilinear interpolation commutes with it.
pub(super) fn preprocess(
    image: &DynamicImage,
    vit_scale: f64,
    precision: Precision,
) -> Result<PreprocessedPage> {
    let (orig_w, orig_h) = (image.width(), image.height());
    ensure!(orig_w > 0 && orig_h > 0, "cannot segment an empty image");
    let bucket = select_bucket(orig_h as usize, orig_w as usize);
    let (bh, bw, fh, fw) = (bucket.bucket_h, bucket.bucket_w, bucket.fit_h, bucket.fit_w);

    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    let failed = |error| anyhow!("failed to resize image for koharu-layout-3: {error}");

    let converted;
    let src_rgb = match image {
        DynamicImage::ImageRgb8(img) => img,
        other => {
            converted = other.to_rgb8();
            &converted
        }
    };
    let fitted;
    let fit_rgb = if (orig_w, orig_h) == (fw as u32, fh as u32) {
        src_rgb
    } else {
        fitted = {
            let mut dst = RgbImage::new(fw as u32, fh as u32);
            crate::resize_image::<U8x3>(src_rgb, &mut dst, &options).map_err(failed)?;
            dst
        };
        &fitted
    };

    // White-pad right/bottom into the static bucket canvas once, then resize to ViT grid.
    let mut padded = RgbImage::from_pixel(bw as u32, bh as u32, Rgb([255, 255, 255]));
    let fit_raw = fit_rgb.as_raw();
    let pad_raw: &mut [u8] = padded.as_mut();
    for y in 0..fh {
        pad_raw[y * bw * 3..y * bw * 3 + fw * 3]
            .copy_from_slice(&fit_raw[y * fw * 3..(y + 1) * fw * 3]);
    }

    let (vh, vw, _, _) = vit_grid_for(bh, bw, vit_scale);
    let mut vit_rgb = RgbImage::new(vw as u32, vh as u32);
    crate::resize_image::<U8x3>(&padded, &mut vit_rgb, &options).map_err(failed)?;

    let lut_f32: [[f32; 256]; 3] =
        std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - MEAN[c]) / STD[c]));
    let lut_half: [[u16; 256]; 3] =
        std::array::from_fn(|c| std::array::from_fn(|v| precision.encode(lut_f32[c][v])));

    let plane = bh * bw;
    let mut x = vec![0.0_f32; 3 * plane];
    let mut y_half = vec![0u16; 3 * plane];
    let pad_slice = padded.as_raw();
    let (xr, xrest) = x.split_at_mut(plane);
    let (xg, xb) = xrest.split_at_mut(plane);
    let (yr, yrest) = y_half.split_at_mut(plane);
    let (yg, yb) = yrest.split_at_mut(plane);
    xr.par_chunks_exact_mut(bw)
        .zip(xg.par_chunks_exact_mut(bw))
        .zip(xb.par_chunks_exact_mut(bw))
        .zip(yr.par_chunks_exact_mut(bw))
        .zip(yg.par_chunks_exact_mut(bw))
        .zip(yb.par_chunks_exact_mut(bw))
        .enumerate()
        .for_each(|(y, (((((xr, xg), xb), yr), yg), yb))| {
            let row = &pad_slice[y * bw * 3..(y + 1) * bw * 3];
            for (col, &[r, g, b]) in row.as_chunks::<3>().0.iter().enumerate() {
                let (r, g, b) = (usize::from(r), usize::from(g), usize::from(b));
                xr[col] = lut_f32[0][r];
                xg[col] = lut_f32[1][g];
                xb[col] = lut_f32[2][b];
                yr[col] = lut_half[0][r];
                yg[col] = lut_half[1][g];
                yb[col] = lut_half[2][b];
            }
        });

    let vit_plane = vh * vw;
    let mut vit_x_half = vec![0u16; 3 * vit_plane];
    let vit_slice = vit_rgb.as_raw();
    let (vr, vrest) = vit_x_half.split_at_mut(vit_plane);
    let (vg, vb) = vrest.split_at_mut(vit_plane);
    vr.par_chunks_exact_mut(vw)
        .zip(vg.par_chunks_exact_mut(vw))
        .zip(vb.par_chunks_exact_mut(vw))
        .enumerate()
        .for_each(|(y, ((vr, vg), vb))| {
            let row = &vit_slice[y * vw * 3..(y + 1) * vw * 3];
            for (col, &[r, g, b]) in row.as_chunks::<3>().0.iter().enumerate() {
                vr[col] = lut_half[0][usize::from(r)];
                vg[col] = lut_half[1][usize::from(g)];
                vb[col] = lut_half[2][usize::from(b)];
            }
        });

    Ok(PreprocessedPage {
        orig_w,
        orig_h,
        bucket,
        x,
        y_half,
        vit_x_half,
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Proposal {
    /// Index into the 100 proposals returned by `encode_detect`.
    pub index: usize,
    /// Bounding box in padded-bucket pixel coordinates `[x0, y0, x1, y1]`.
    pub bbox: [f32; 4],
    pub is_text: bool,
    /// Post-`choose` score (`score` for text, `sigmoid(z)` for onomatopoeia).
    pub score: f32,
}

#[derive(Debug)]
pub(super) struct SelectedProposals {
    /// Dialogue-first proposals (`proposals[..n_text]` are text, `proposals[n_text..]` are SFX).
    pub proposals: Vec<Proposal>,
    pub n_text: usize,
}

/// Runs upstream `apexM7` `choose()`, applies Koharu thresholds, greedy
/// class-agnostic lettering NMS (`IoU = 0.50`), and dialogue-first ordering.
pub(super) fn choose_and_filter(
    cfg: &ModelHyperparams,
    boxes: &[f32],
    score: &[f32],
    kind: &[i64],
    check_logit: &[f32],
    thresholds: KoharuLayout3Thresholds,
) -> SelectedProposals {
    let n = score.len();
    let rule = cfg.rule;
    let z: Vec<f32> = (0..n)
        .map(|i| {
            let s = score[i].clamp(1e-5, 1.0 - 1e-5);
            (s / (1.0 - s)).ln() * (1.0 - rule.share) + rule.share * check_logit[i]
        })
        .collect();
    let box_at = |idx: usize| -> [f32; 4] {
        [
            boxes[idx * 4],
            boxes[idx * 4 + 1],
            boxes[idx * 4 + 2],
            boxes[idx * 4 + 3],
        ]
    };

    let mut keep: Vec<usize> = (0..n)
        .filter(|&i| {
            (kind[i] == 0 && score[i] >= thresholds.text)
                || (kind[i] == 1 && z[i] >= rule.bar && score[i] >= cfg.bar)
        })
        .collect();
    let mut second: Vec<usize> = (0..n)
        .filter(|&i| {
            kind[i] == 1 && z[i] >= rule.bar && score[i] < cfg.bar && score[i] >= rule.second_chance
        })
        .collect();
    second.sort_by(|&a, &b| z[b].total_cmp(&z[a]));

    // 24x24 interior coverage grid matching `np.linspace(b0, b2, 26)[1:-1]`.
    for i in second {
        if keep.is_empty() {
            keep.push(i);
            continue;
        }
        let b = box_at(i);
        let dx = (b[2] - b[0]) / 25.0;
        let dy = (b[3] - b[1]) / 25.0;
        let xs: [f32; 24] = std::array::from_fn(|k| b[0] + (k as f32 + 1.0) * dx);
        let ys: [f32; 24] = std::array::from_fn(|k| b[1] + (k as f32 + 1.0) * dy);
        let kept_boxes: Vec<[f32; 4]> = keep.iter().map(|&idx| box_at(idx)).collect();
        let mut covered = 0usize;
        for &y in &ys {
            for &x in &xs {
                if kept_boxes
                    .iter()
                    .any(|o| x >= o[0] && x <= o[2] && y >= o[1] && y <= o[3])
                {
                    covered += 1;
                }
            }
        }
        if (covered as f32) / (24.0 * 24.0) < 0.5 {
            keep.push(i);
        }
    }

    let candidates: Vec<Proposal> = keep
        .into_iter()
        .filter_map(|index| {
            let is_text = match kind[index] {
                0 => true,
                1 => false,
                _ => return None,
            };
            let s = if is_text {
                score[index]
            } else {
                1.0 / (1.0 + (-z[index]).exp())
            };
            (is_text || s >= thresholds.onomatopoeia).then(|| Proposal {
                index,
                bbox: box_at(index),
                is_text,
                score: s,
            })
        })
        .collect();

    // Class-agnostic greedy lettering NMS (highest score first, stable original order).
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| candidates[b].score.total_cmp(&candidates[a].score));
    let mut nms_kept: Vec<usize> = Vec::with_capacity(candidates.len());
    for idx in order {
        let cand = candidates[idx].bbox;
        if nms_kept
            .iter()
            .any(|&k| iou_xyxy(cand, candidates[k].bbox) >= LETTERING_NMS_IOU)
        {
            continue;
        }
        nms_kept.push(idx);
    }
    nms_kept.sort_unstable();

    let (mut proposals, ono): (Vec<_>, Vec<_>) = nms_kept
        .into_iter()
        .map(|pos| candidates[pos])
        .partition(|p| p.is_text);
    let n_text = proposals.len();
    proposals.extend(ono);
    SelectedProposals { proposals, n_text }
}

fn iou_xyxy(a: [f32; 4], b: [f32; 4]) -> f32 {
    let inter =
        (a[2].min(b[2]) - a[0].max(b[0])).max(0.0) * (a[3].min(b[3]) - a[1].max(b[1])).max(0.0);
    if inter <= 0.0 {
        return 0.0;
    }
    let ua = (a[2] - a[0]).max(0.0) * (a[3] - a[1]).max(0.0);
    let ub = (b[2] - b[0]).max(0.0) * (b[3] - b[1]).max(0.0);
    inter / (ua + ub - inter).max(1e-9)
}

/// Exact `align_corners=True` bilinear strip upsampling of `ink_x4`
/// (`[channels, in_h, in_w]`) for output rows `py0..py1` of `(full_h, full_w)`
/// into a reusable `out` buffer. Matches `verify_trt.py::larger_strip`.
#[allow(clippy::too_many_arguments)]
pub(super) fn larger_strip_into(
    ink_x4: &[u16],
    channels: usize,
    in_h: usize,
    in_w: usize,
    full_h: usize,
    full_w: usize,
    py0: usize,
    py1: usize,
    precision: Precision,
    out: &mut Vec<u16>,
) {
    let strip_h = py1 - py0;
    let y_scale = (in_h - 1) as f32 / (full_h - 1) as f32;
    let x_scale = (in_w - 1) as f32 / (full_w - 1) as f32;

    let y_taps: Vec<(usize, usize, f32, f32)> = (py0..py1)
        .map(|y| {
            let u = y as f32 * y_scale;
            let u0 = u.floor() as usize;
            let u1 = (u0 + 1).min(in_h - 1);
            let w1 = u - u0 as f32;
            (u0, u1, 1.0 - w1, w1)
        })
        .collect();
    let r_min = y_taps[0].0;
    let r_max = y_taps[strip_h - 1].1 + 1;

    let x_taps: Vec<(usize, usize, f32, f32)> = (0..full_w)
        .map(|x| {
            let v = x as f32 * x_scale;
            let v0 = v.floor() as usize;
            let v1 = (v0 + 1).min(in_w - 1);
            let w1 = v - v0 as f32;
            (v0, v1, 1.0 - w1, w1)
        })
        .collect();

    let in_plane = in_h * in_w;
    let out_plane = strip_h * full_w;
    out.resize(channels * out_plane, 0);

    #[allow(clippy::too_many_arguments)]
    fn run_typed<const BF16: bool>(
        ink_x4: &[u16],
        out: &mut [u16],
        in_plane: usize,
        out_plane: usize,
        in_w: usize,
        full_w: usize,
        r_min: usize,
        r_max: usize,
        x_taps: &[(usize, usize, f32, f32)],
        y_taps: &[(usize, usize, f32, f32)],
    ) {
        let precision = if BF16 {
            Precision::Bf16
        } else {
            Precision::Fp16
        };
        let sub_h = r_max - r_min;
        out.par_chunks_exact_mut(out_plane)
            .enumerate()
            .for_each_init(
                || vec![0.0_f32; sub_h * full_w],
                |horiz, (c, out_ch)| {
                    let in_ch = &ink_x4[c * in_plane..(c + 1) * in_plane];
                    for (r_idx, r) in (r_min..r_max).enumerate() {
                        let srow = &in_ch[r * in_w..(r + 1) * in_w];
                        let hrow = &mut horiz[r_idx * full_w..(r_idx + 1) * full_w];
                        for (dst, &(v0, v1, w0, w1)) in hrow.iter_mut().zip(x_taps) {
                            *dst =
                                w0 * precision.decode(srow[v0]) + w1 * precision.decode(srow[v1]);
                        }
                    }
                    for (sy, &(u0, u1, w0, w1)) in y_taps.iter().enumerate() {
                        let r0 = &horiz[(u0 - r_min) * full_w..(u0 - r_min + 1) * full_w];
                        let r1 = &horiz[(u1 - r_min) * full_w..(u1 - r_min + 1) * full_w];
                        let dst_row = &mut out_ch[sy * full_w..(sy + 1) * full_w];
                        for ((dst, &a), &b) in dst_row.iter_mut().zip(r0).zip(r1) {
                            *dst = precision.encode(a * w0 + b * w1);
                        }
                    }
                },
            );
    }
    match precision {
        Precision::Bf16 => run_typed::<true>(
            ink_x4, out, in_plane, out_plane, in_w, full_w, r_min, r_max, &x_taps, &y_taps,
        ),
        Precision::Fp16 => run_typed::<false>(
            ink_x4, out, in_plane, out_plane, in_w, full_w, r_min, r_max, &x_taps, &y_taps,
        ),
    }
}

/// Copies rows `py0..py1` from every channel of a `[C, H, W]` planar `u16` buffer
/// into a reusable `dst` buffer.
pub(super) fn slice_planar_rows_into(
    src: &[u16],
    channels: usize,
    height: usize,
    width: usize,
    py0: usize,
    py1: usize,
    dst: &mut Vec<u16>,
) {
    let strip_h = py1 - py0;
    let in_plane = height * width;
    let out_plane = strip_h * width;
    dst.resize(channels * out_plane, 0);
    for c in 0..channels {
        let s_start = c * in_plane + py0 * width;
        let d_start = c * out_plane;
        dst[d_start..d_start + out_plane].copy_from_slice(&src[s_start..s_start + out_plane]);
    }
}

#[derive(Clone, Copy)]
struct BilinearTap {
    low: usize,
    high: usize,
    low_weight: f32,
    high_weight: f32,
}

fn bilinear_taps_align_false(input: usize, output: usize) -> Vec<BilinearTap> {
    let scale = input as f32 / output as f32;
    (0..output)
        .map(|index| {
            let source = ((index as f32 + 0.5) * scale - 0.5).max(0.0);
            let low = (source as usize).min(input - 1);
            let high = (low + 1).min(input - 1);
            let high_weight = (source - low as f32).clamp(0.0, 1.0);
            BilinearTap {
                low,
                high,
                low_weight: 1.0 - high_weight,
                high_weight,
            }
        })
        .collect()
}

/// Per-box cropped logits accumulated during the strip `ink_strip` pass.
pub(super) struct BoxCropLogits {
    pub ix0: usize,
    pub iy0: usize,
    pub ix1: usize,
    pub iy1: usize,
    /// `strokes` (`ch 0`) raw `addmm` logits, `[box_h * box_w]`.
    pub strokes: Vec<f32>,
    /// `outline` (`ch 1`) raw `addmm` logits, `[box_h * box_w]`.
    pub outline: Vec<f32>,
}

impl BoxCropLogits {
    pub(super) fn new(bbox: [f32; 4], fit_w: usize, fit_h: usize, low: f32) -> Self {
        let bx0 = bbox[0].floor() as isize;
        let by0 = bbox[1].floor() as isize;
        let bx1 = bbox[2].floor() as isize;
        let by1 = bbox[3].floor() as isize;
        let ix0 = (bx0 - 3).clamp(0, fit_w as isize) as usize;
        let iy0 = (by0 - 3).clamp(0, fit_h as isize) as usize;
        let ix1 = (bx1 + 4).clamp(0, fit_w as isize) as usize;
        let iy1 = (by1 + 4).clamp(0, fit_h as isize) as usize;
        let len = iy1.saturating_sub(iy0) * ix1.saturating_sub(ix0);
        Self {
            ix0,
            iy0,
            ix1,
            iy1,
            strokes: vec![low; len],
            outline: vec![low; len],
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.ix1 <= self.ix0 || self.iy1 <= self.iy0
    }
}

/// Evaluates `bias + read[i] @ last_valid` for every box intersecting strip `[sy0..sy1]`,
/// writing per-box `strokes`/`outline` logits and updating the page `prior` buffer.
#[allow(clippy::too_many_arguments)]
pub(super) fn paint_strip_boxes(
    last_strip: &[u16],
    py0: usize,
    py1: usize,
    sy0: usize,
    sy1: usize,
    w_pad: usize,
    read_sel: &[[f32; 2 * LAST_CHANNELS]],
    bias: [f32; 2],
    low: f32,
    n_text: usize,
    precision: Precision,
    box_logits: &mut [BoxCropLogits],
    prior: &mut [f32],
) {
    let strip_total_h = py1 - py0;
    let oy0 = sy0 - py0;
    let strip_plane = strip_total_h * w_pad;

    box_logits
        .par_iter_mut()
        .zip(read_sel.par_iter())
        .for_each(|(crop, read_i)| {
            if crop.is_empty() {
                return;
            }
            let y_start = sy0.max(crop.iy0);
            let y_end = sy1.min(crop.iy1);
            if y_end <= y_start {
                return;
            }
            let bw = crop.ix1 - crop.ix0;
            let r0 = &read_i[..LAST_CHANNELS];
            let r1 = &read_i[LAST_CHANNELS..];
            for y in y_start..y_end {
                let dst_off = (y - crop.iy0) * bw;
                let row0 = &mut crop.strokes[dst_off..dst_off + bw];
                let row1 = &mut crop.outline[dst_off..dst_off + bw];
                row0.fill(bias[0]);
                row1.fill(bias[1]);
                let strip_row = oy0 + (y - sy0);
                for c in 0..LAST_CHANNELS {
                    let w0 = r0[c];
                    let w1 = r1[c];
                    let src_off = c * strip_plane + strip_row * w_pad + crop.ix0;
                    let src = &last_strip[src_off..src_off + bw];
                    for ((d0, d1), &raw) in row0.iter_mut().zip(row1.iter_mut()).zip(src) {
                        let v = precision.decode(raw);
                        *d0 += w0 * v;
                        *d1 += w1 * v;
                    }
                }
            }
        });

    let plane_pad = prior.len() / 2;
    for (i, crop) in box_logits.iter().enumerate() {
        if crop.is_empty() {
            continue;
        }
        let y_start = sy0.max(crop.iy0);
        let y_end = sy1.min(crop.iy1);
        if y_end <= y_start {
            continue;
        }
        let slot = usize::from(i >= n_text);
        let slot_off = slot * plane_pad;
        let bw = crop.ix1 - crop.ix0;
        for y in y_start..y_end {
            let src_off = (y - crop.iy0) * bw;
            let dst_off = slot_off + y * w_pad + crop.ix0;
            let s0 = &crop.strokes[src_off..src_off + bw];
            let s1 = &crop.outline[src_off..src_off + bw];
            let p_dst = &mut prior[dst_off..dst_off + bw];
            for ((&z0, &z1), p) in s0.iter().zip(s1).zip(p_dst.iter_mut()) {
                let z = z0.max(z1).max(low);
                if z > *p {
                    *p = z;
                }
            }
        }
    }
}

/// Decodes per-box combined, `stroke_mask`, and `outline_mask` in original image coordinates.
pub(super) fn decode_detections(
    page: &PreprocessedPage,
    selected: &SelectedProposals,
    box_logits: &[BoxCropLogits],
    more: &[f32],
    low: f32,
) -> KoharuLayoutDetections {
    let (orig_w, orig_h) = (page.orig_w as usize, page.orig_h as usize);
    let (h_pad, w_pad) = (page.bucket.bucket_h, page.bucket.bucket_w);
    let (fit_h, fit_w) = (page.bucket.fit_h, page.bucket.fit_w);
    let plane_pad = h_pad * w_pad;

    let row_taps = bilinear_taps_align_false(fit_h, orig_h);
    let col_taps = bilinear_taps_align_false(fit_w, orig_w);

    let inv_scale_x = orig_w as f32 / fit_w as f32;
    let inv_scale_y = orig_h as f32 / fit_h as f32;

    let detections: Vec<KoharuLayoutDetection> = selected
        .proposals
        .par_iter()
        .enumerate()
        .map(|(i, proposal)| {
            let slot = usize::from(i >= selected.n_text);
            let more_slot = &more[slot * plane_pad..(slot + 1) * plane_pad];
            let crop = &box_logits[i];
            let (mask, area, stroke_mask, outline_mask) =
                upsample_box_masks(crop, more_slot, w_pad, low, &row_taps, &col_taps);
            let b = proposal.bbox;
            let bbox = [
                (b[0] * inv_scale_x).clamp(0.0, page.orig_w as f32),
                (b[1] * inv_scale_y).clamp(0.0, page.orig_h as f32),
                (b[2] * inv_scale_x).clamp(0.0, page.orig_w as f32),
                (b[3] * inv_scale_y).clamp(0.0, page.orig_h as f32),
            ];
            let label = if proposal.is_text {
                "text".to_owned()
            } else {
                "onomatopoeia".to_owned()
            };
            KoharuLayoutDetection {
                label,
                score: proposal.score,
                bbox,
                area,
                mask: Arc::new(mask),
                stroke_mask: stroke_mask.map(Arc::new),
                outline_mask: outline_mask.map(Arc::new),
            }
        })
        .collect();

    KoharuLayoutDetections {
        image_width: page.orig_w,
        image_height: page.orig_h,
        detections,
    }
}

fn upsample_box_masks(
    crop: &BoxCropLogits,
    more_slot: &[f32],
    w_pad: usize,
    low: f32,
    row_taps: &[BilinearTap],
    col_taps: &[BilinearTap],
) -> (
    KoharuLayoutMask,
    u32,
    Option<KoharuLayoutMask>,
    Option<KoharuLayoutMask>,
) {
    if crop.is_empty() {
        return (KoharuLayoutMask::default(), 0, None, None);
    }
    let touches =
        |tap: &BilinearTap, lo: usize, hi_excl: usize| tap.high >= lo && tap.low < hi_excl;
    let Some(oy0) = row_taps.iter().position(|t| touches(t, crop.iy0, crop.iy1)) else {
        return (KoharuLayoutMask::default(), 0, None, None);
    };
    let oy1 = row_taps
        .iter()
        .rposition(|t| touches(t, crop.iy0, crop.iy1))
        .unwrap()
        + 1;
    let Some(ox0) = col_taps.iter().position(|t| touches(t, crop.ix0, crop.ix1)) else {
        return (KoharuLayoutMask::default(), 0, None, None);
    };
    let ox1 = col_taps
        .iter()
        .rposition(|t| touches(t, crop.ix0, crop.ix1))
        .unwrap()
        + 1;

    let bw = crop.ix1 - crop.ix0;
    let sample_at = |x: usize, y: usize| -> (f32, f32, f32) {
        if x >= crop.ix0 && x < crop.ix1 && y >= crop.iy0 && y < crop.iy1 {
            let idx = (y - crop.iy0) * bw + (x - crop.ix0);
            let m = more_slot[y * w_pad + x];
            let s0 = crop.strokes[idx];
            let s1 = crop.outline[idx];
            let comb = s0.max(s1).max(low) + m;
            let st = s0.max(low) + m;
            let ol = s1.max(low) + m;
            (comb, st, ol)
        } else {
            (low, low, low)
        }
    };

    let win_w = ox1 - ox0;
    let win_h = oy1 - oy0;
    let mut comb_buf = vec![0u8; win_w * win_h];
    let mut stroke_buf = vec![0u8; win_w * win_h];
    let mut outline_buf = vec![0u8; win_w * win_h];

    for (ly, rtap) in row_taps[oy0..oy1].iter().enumerate() {
        for (lx, ctap) in col_taps[ox0..ox1].iter().enumerate() {
            let p00 = sample_at(ctap.low, rtap.low);
            let p01 = sample_at(ctap.high, rtap.low);
            let p10 = sample_at(ctap.low, rtap.high);
            let p11 = sample_at(ctap.high, rtap.high);
            let interp = |a: f32, b: f32, c: f32, d: f32| {
                let top = ctap.low_weight * a + ctap.high_weight * b;
                let bot = ctap.low_weight * c + ctap.high_weight * d;
                rtap.low_weight * top + rtap.high_weight * bot
            };
            let comb = interp(p00.0, p01.0, p10.0, p11.0);
            if comb >= 0.0 {
                let pos = ly * win_w + lx;
                comb_buf[pos] = u8::MAX;
                let st = interp(p00.1, p01.1, p10.1, p11.1);
                let ol = interp(p00.2, p01.2, p10.2, p11.2);
                if st >= 0.0 {
                    stroke_buf[pos] = u8::MAX;
                } else if ol >= 0.0 {
                    outline_buf[pos] = u8::MAX;
                }
            }
        }
    }

    let (comb_mask, area) = trim_mask(
        &comb_buf,
        ox0 as u32,
        oy0 as u32,
        win_w as u32,
        win_h as u32,
    );
    let (stroke_mask, stroke_area) = trim_mask(
        &stroke_buf,
        ox0 as u32,
        oy0 as u32,
        win_w as u32,
        win_h as u32,
    );
    let (outline_mask, outline_area) = trim_mask(
        &outline_buf,
        ox0 as u32,
        oy0 as u32,
        win_w as u32,
        win_h as u32,
    );

    (
        comb_mask,
        area,
        (stroke_area > 0).then_some(stroke_mask),
        (outline_area > 0).then_some(outline_mask),
    )
}

fn trim_mask(buf: &[u8], ox: u32, oy: u32, w: u32, h: u32) -> (KoharuLayoutMask, u32) {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0u32, 0u32);
    let mut area = 0u32;
    for y in 0..h {
        let row = &buf[(y * w) as usize..((y + 1) * w) as usize];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                let xu = x as u32;
                area += 1;
                x0 = x0.min(xu);
                y0 = y0.min(y);
                x1 = x1.max(xu + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if area == 0 {
        return (KoharuLayoutMask::default(), 0);
    }
    let tw = x1 - x0;
    let th = y1 - y0;
    let mut pixels = Vec::with_capacity((tw * th) as usize);
    for y in y0..y1 {
        let start = (y * w + x0) as usize;
        pixels.extend_from_slice(&buf[start..start + tw as usize]);
    }
    (
        KoharuLayoutMask {
            x: ox + x0,
            y: oy + y0,
            width: tw,
            height: th,
            pixels,
        },
        area,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::koharu_layout_3::ChooseRule;

    #[test]
    fn select_bucket_matches_python_apexm7_pipeline() {
        let p = select_bucket(1080, 770);
        assert_eq!((p.bucket_h, p.bucket_w), (1536, 1088));
        let s = select_bucket(1170, 1654);
        assert_eq!((s.bucket_h, s.bucket_w), (1088, 1536));
        let sq = select_bucket(1000, 1000);
        assert_eq!((sq.bucket_h, sq.bucket_w), (1280, 1280));
        let tall = select_bucket(2000, 900);
        assert_eq!((tall.bucket_h, tall.bucket_w), (1536, 768));
        let wide = select_bucket(2074, 3840);
        assert_eq!((wide.bucket_h, wide.bucket_w), (864, 1536));
    }

    #[test]
    fn choose_and_filter_applies_second_chance_nms_and_dialogue_first_order() {
        let cfg = ModelHyperparams {
            vit_scale: 0.5625,
            proposals: 100,
            bar: 0.4,
            rule: ChooseRule {
                share: 0.7,
                bar: 0.4,
                second_chance: 0.2,
            },
            low: -4.0,
        };
        let boxes = [
            10.0, 10.0, 50.0, 50.0, //
            100.0, 100.0, 160.0, 160.0, //
            102.0, 102.0, 158.0, 158.0, //
            200.0, 200.0, 260.0, 260.0,
        ];
        let scores = [0.80, 0.70, 0.55, 0.30];
        let kinds = [1, 0, 0, 1];
        let check = [2.0, 0.0, 0.0, 3.0];

        let sel = choose_and_filter(
            &cfg,
            &boxes,
            &scores,
            &kinds,
            &check,
            KoharuLayout3Thresholds::default(),
        );
        assert_eq!(sel.n_text, 1);
        let indices: Vec<_> = sel.proposals.iter().map(|p| p.index).collect();
        let is_text: Vec<_> = sel.proposals.iter().map(|p| p.is_text).collect();
        assert_eq!(indices, vec![1, 0, 3]);
        assert_eq!(is_text, vec![true, false, false]);
    }
}
