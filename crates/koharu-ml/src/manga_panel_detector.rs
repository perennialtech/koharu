//! Manga panel detection with `forkger/manga-panel-rfdetr` (Apache-2.0, 576x576).
//!
//! Checkpoint:
//! https://huggingface.co/forkger/manga-panel-rfdetr/tree/4affe8220ac7869e8b0ae9469364147ab9e7d7a5

use anyhow::{Context, Result, anyhow, ensure};
use fast_image_resize::{
    FilterType, ResizeAlg, ResizeOptions,
    pixels::{U8x3, U8x4},
};
use image::{DynamicImage, RgbImage, RgbaImage};
use koharu_tensorrt::{Binding, DeviceBuffer, Session as TrtSession, Stream};
use ort::{session::Session, value::TensorRef};
use serde::Serialize;

use crate::{
    Device,
    backend::{Shapes, onnx_session, tensorrt_session},
};

const NUM_LABELS: usize = 5;
const PANEL_CLASS_INDEX: usize = 1;
const NUM_QUERIES: usize = 300;
const SIZE: usize = 576;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
const F32: usize = std::mem::size_of::<f32>();

crate::model_repository!("forkger/manga-panel-rfdetr" @ "4affe8220ac7869e8b0ae9469364147ab9e7d7a5" {
    MODEL = "manga-panel-rfdetr-med-576.onnx",
});

#[derive(Debug, Clone, Serialize)]
pub struct MangaPanelDetection {
    pub score: f32,
    /// `left, top, right, bottom` in source image pixels.
    pub bbox: [f32; 4],
}

enum Backend {
    Onnx(Session),
    /// Field order drops the session before the stream it ran on.
    TensorRt {
        session: Box<TrtSession>,
        stream: Stream,
    },
}

pub struct MangaPanelDetector {
    backend: Backend,
}

impl std::fmt::Debug for MangaPanelDetector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MangaPanelDetector").finish_non_exhaustive()
    }
}

impl MangaPanelDetector {
    pub const RECOMMENDED_PANEL_THRESHOLD: f32 = 0.45;

    pub async fn load(device: Device) -> Result<Self> {
        let path = MODEL
            .resolve()
            .await
            .context("failed to resolve manga panel detector model")?;
        let backend = if let Some(index) = crate::backend::tensorrt_device(device, 75) {
            tokio_rayon::spawn(move || {
                let stream = Stream::new(index)?;
                let session = tensorrt_session(index, &path, "manga-panel-detector", false, &[])?;
                Ok::<_, anyhow::Error>(Backend::TensorRt {
                    session: Box::new(session),
                    stream,
                })
            })
            .await
            .context("failed to load manga panel detector on TensorRT-RTX")?
        } else {
            tokio_rayon::spawn(move || {
                Ok::<_, anyhow::Error>(Backend::Onnx(onnx_session(&device, &path, Shapes::Fixed)?))
            })
            .await
            .context("failed to load manga panel detector")?
        };
        Ok(Self { backend })
    }

    /// Returns every panel detection scoring at or above `threshold`, best first.
    pub fn inference(
        &mut self,
        image: &DynamicImage,
        threshold: f32,
    ) -> Result<Vec<MangaPanelDetection>> {
        ensure!(
            (0.0..=1.0).contains(&threshold),
            "panel detector threshold must be between 0 and 1"
        );
        let pixel_values = preprocess(image)?;
        let (dets, labels) = self.forward(&pixel_values)?;
        Ok(decode(
            &dets,
            &labels,
            image.width(),
            image.height(),
            threshold,
        ))
    }

    fn forward(&mut self, pixel_values: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        match &mut self.backend {
            Backend::Onnx(session) => {
                let input = TensorRef::from_array_view(([1, 3, SIZE, SIZE], pixel_values))?;
                let outputs = session.run(ort::inputs!["input" => input])?;
                let (dets_shape, dets) = outputs["dets"].try_extract_tensor::<f32>()?;
                let (labels_shape, labels) = outputs["labels"].try_extract_tensor::<f32>()?;
                ensure!(
                    dets_shape.as_ref() == [1, NUM_QUERIES as i64, 4],
                    "unexpected manga panel dets shape {dets_shape:?}"
                );
                ensure!(
                    labels_shape.as_ref() == [1, NUM_QUERIES as i64, NUM_LABELS as i64],
                    "unexpected manga panel labels shape {labels_shape:?}"
                );
                Ok((dets.to_vec(), labels.to_vec()))
            }
            Backend::TensorRt { session, stream } => {
                let pixel_buf = DeviceBuffer::from_slice(pixel_values, stream)?;
                let dets_buf = DeviceBuffer::new(NUM_QUERIES * 4 * F32, stream)?;
                let labels_buf = DeviceBuffer::new(NUM_QUERIES * NUM_LABELS * F32, stream)?;
                let shape = [1, 3, SIZE as i64, SIZE as i64];
                session.run(
                    &[
                        Binding::input("input", &pixel_buf, &shape),
                        Binding::output("dets", &dets_buf),
                        Binding::output("labels", &labels_buf),
                    ],
                    stream,
                )?;
                let mut dets = vec![0.0; NUM_QUERIES * 4];
                let mut labels = vec![0.0; NUM_QUERIES * NUM_LABELS];
                dets_buf.download(&mut dets, stream)?;
                labels_buf.download(&mut labels, stream)?;
                Ok((dets, labels))
            }
        }
    }
}

fn preprocess(image: &DynamicImage) -> Result<Vec<f32>> {
    ensure!(
        image.width() > 0 && image.height() > 0,
        "cannot detect panels in an empty image"
    );
    let options = ResizeOptions::new().resize_alg(ResizeAlg::Convolution(FilterType::Bilinear));
    let failed = |error| anyhow!("failed to resize image for panel detection: {error}");
    let (resized, stride) = match image {
        DynamicImage::ImageRgba8(image) => {
            let mut resized = RgbaImage::new(SIZE as u32, SIZE as u32);
            crate::resize_image::<U8x4>(image, &mut resized, &options.use_alpha(false))
                .map_err(failed)?;
            (resized.into_raw(), 4)
        }
        image => {
            let converted;
            let source = match image {
                DynamicImage::ImageRgb8(image) => image,
                image => {
                    converted = image.to_rgb8();
                    &converted
                }
            };
            let mut resized = RgbImage::new(SIZE as u32, SIZE as u32);
            crate::resize_image::<U8x3>(source, &mut resized, &options).map_err(failed)?;
            (resized.into_raw(), 3)
        }
    };
    let normalized: [[f32; 256]; 3] =
        std::array::from_fn(|c| std::array::from_fn(|v| (v as f32 / 255.0 - MEAN[c]) / STD[c]));
    let plane = SIZE * SIZE;
    let mut pixel_values = vec![0.0; 3 * plane];
    for (index, pixel) in resized.chunks_exact(stride).enumerate() {
        for channel in 0..3 {
            pixel_values[channel * plane + index] =
                normalized[channel][usize::from(pixel[channel])];
        }
    }
    Ok(pixel_values)
}

fn decode(
    dets: &[f32],
    labels: &[f32],
    image_width: u32,
    image_height: u32,
    threshold: f32,
) -> Vec<MangaPanelDetection> {
    let (w, h) = (image_width as f32, image_height as f32);
    let mut detections = Vec::new();
    for query in 0..NUM_QUERIES {
        let logit = labels[query * NUM_LABELS + PANEL_CLASS_INDEX];
        let score = 1.0 / (1.0 + (-logit.clamp(-40.0, 40.0)).exp());
        if score < threshold {
            continue;
        }
        let [cx, cy, bw, bh]: [f32; 4] = dets[query * 4..query * 4 + 4]
            .try_into()
            .expect("panel box has four coordinates");
        let (cx, cy, bw, bh) = (cx * w, cy * h, bw * w, bh * h);
        let x0 = (cx - bw * 0.5).clamp(0.0, w);
        let y0 = (cy - bh * 0.5).clamp(0.0, h);
        let x1 = (cx + bw * 0.5).clamp(0.0, w);
        let y1 = (cy + bh * 0.5).clamp(0.0, h);
        if x1 > x0 && y1 > y0 {
            detections.push(MangaPanelDetection {
                score,
                bbox: [x0, y0, x1, y1],
            });
        }
    }
    detections.sort_by(|left, right| right.score.total_cmp(&left.score));
    detections
}

#[cfg(test)]
mod tests {
    use image::{DynamicImage, Rgba, RgbaImage};

    use super::*;

    #[test]
    fn rgba_preprocessing_matches_rgb() {
        let rgba = DynamicImage::ImageRgba8(RgbaImage::from_fn(411, 703, |x, y| {
            Rgba([
                (x * 5 + y * 3) as u8,
                (x * y) as u8,
                (x ^ y) as u8,
                (x + y) as u8,
            ])
        }));
        let rgb = DynamicImage::ImageRgb8(rgba.to_rgb8());
        assert_eq!(preprocess(&rgba).unwrap(), preprocess(&rgb).unwrap());
    }

    #[test]
    fn decode_selects_only_panel_class_sorted_by_score() {
        let mut dets = vec![0.0; NUM_QUERIES * 4];
        let mut labels = vec![-10.0; NUM_QUERIES * NUM_LABELS];
        labels[0] = 5.0;
        dets[0..4].copy_from_slice(&[0.5, 0.5, 0.4, 0.4]);
        labels[NUM_LABELS + PANEL_CLASS_INDEX] = 0.5;
        dets[4..8].copy_from_slice(&[0.25, 0.25, 0.5, 0.5]);
        labels[2 * NUM_LABELS + PANEL_CLASS_INDEX] = 3.0;
        dets[8..12].copy_from_slice(&[0.75, 0.5, 0.5, 1.0]);

        let out = decode(&dets, &labels, 100, 200, 0.45);
        assert_eq!(out.len(), 2);
        assert!(out[0].score > out[1].score);
        assert_eq!(out[0].bbox, [50.0, 0.0, 100.0, 200.0]);
        assert_eq!(out[1].bbox, [0.0, 0.0, 50.0, 100.0]);
    }
}
