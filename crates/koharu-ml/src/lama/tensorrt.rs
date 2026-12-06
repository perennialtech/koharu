//! LaMa-Halo on TensorRT-RTX: one dynamic-shape engine covering all crop shapes.
//!
//! Exports `LaMaHaloGenerator` (`HaloDetectorUNet` in FP32 + BN-folded
//! Big-LaMa FFC backbone in FP16 with FP32 dynamic ortho DFTs and deterministic
//! monochrome lock on painted pixels). Pixels outside `mask ∪ detected_halo`
//! pass through bit-identical to the input image.

use std::sync::Mutex;

use anyhow::{Context, Result, anyhow};
use image::{GrayImage, Luma, RgbImage};
use imageproc::{distance_transform::Norm, morphology::dilate};
use koharu_tensorrt::{Binding, DeviceBuffer, Session, ShapeRange, Stream};
use rayon::prelude::*;

// Single dynamic-shape export of LaMa-Halo-18 v12_tpu_v11bb_s4khalo (thr_pre=0.60,
// thr_comp=0.65); koharu-lab/projects/manga-inpaint/scripts/export_lama_halo_dynamic_trt.py
// produces it.
crate::model_repository!("8q0sb/koharu-onnx" @ "69b11a4a9f90a8fdb0a0a0024e77ac7b6155caf6" {
    ENGINE = "lama-halo/lama-halo-dynamic.onnx",
});

const HALO_RING_RADIUS: u8 = 6;

/// Discrete crop shapes as (width, height). Pipeline tiles are at most 768 px
/// on a side and most are wider or taller than 512, so bucketing to these four
/// shapes keeps CUDA graph capture and runtime cache sizes bounded while cutting
/// pixels per tile against squares alone.
const SHAPES: [(u32, u32); 4] = [(512, 512), (512, 768), (768, 512), (768, 768)];

/// The smallest engine shape that holds a `width` x `height` crop.
pub(super) fn crop_size(width: u32, height: u32) -> Option<(u32, u32)> {
    SHAPES
        .into_iter()
        .filter(|&(engine_width, engine_height)| width <= engine_width && height <= engine_height)
        .min_by_key(|&(engine_width, engine_height)| engine_width * engine_height)
}

pub(super) struct Network {
    state: Mutex<State>,
}

struct State {
    session: Session,
    image: DeviceBuffer,
    mask: DeviceBuffer,
    signed_dist: DeviceBuffer,
    output: DeviceBuffer,
    stream: Stream,
}

impl std::fmt::Debug for Network {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.debug_struct("Network").finish_non_exhaustive()
    }
}

impl Network {
    pub(super) async fn load(device: u32) -> Result<Self> {
        let export = ENGINE
            .resolve()
            .await
            .context("failed to resolve the dynamic LaMa-Halo export")?;
        tokio_rayon::spawn(move || Self::open(device, &export)).await
    }

    fn open(device: u32, export: &std::path::Path) -> Result<Self> {
        let stream = Stream::new(device)?;
        let session = crate::backend::tensorrt_session(
            device,
            export,
            "lama-halo",
            true,
            &[
                ShapeRange {
                    name: "image",
                    min: &[1, 3, 512, 512],
                    opt: &[1, 3, 768, 768],
                    max: &[1, 3, 768, 768],
                },
                ShapeRange {
                    name: "mask",
                    min: &[1, 1, 512, 512],
                    opt: &[1, 1, 768, 768],
                    max: &[1, 1, 768, 768],
                },
                ShapeRange {
                    name: "signed_dist",
                    min: &[1, 1, 512, 512],
                    opt: &[1, 1, 768, 768],
                    max: &[1, 1, 768, 768],
                },
            ],
        )?;
        let max_pixels = SHAPES
            .iter()
            .map(|&(w, h)| w as usize * h as usize)
            .max()
            .unwrap_or(0);
        Ok(Self {
            state: Mutex::new(State {
                session,
                image: DeviceBuffer::new(device, max_pixels * 3 * 4)?,
                mask: DeviceBuffer::new(device, max_pixels * 4)?,
                signed_dist: DeviceBuffer::new(device, max_pixels * 4)?,
                output: DeviceBuffer::new(device, max_pixels * 3 * 4)?,
                stream,
            }),
        })
    }

    /// Inpaints one crop, matching `InpaintModel::pad_forward` on libtorch
    /// except that the crop is mirrored out to the engine's shape rather than
    /// to the next multiple of 8.
    pub(super) fn forward(&self, image: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        let (width, height) = image.dimensions();
        let Some((engine_width, engine_height)) = crop_size(width, height) else {
            return self.forward_resized(image, mask);
        };
        let mut state = self
            .state
            .lock()
            .map_err(|_| anyhow!("LaMa-Halo TensorRT state lock is poisoned"))?;
        let (side_x, side_y) = (engine_width as usize, engine_height as usize);
        let plane = side_x * side_y;

        // Planar RGB in [0, 1] and a binary mask, with symmetric padding as
        // in pad_img_to_modulo.
        let columns = (0..side_x)
            .map(|x| super::processor::symmetric_index(x as u32, width) as usize)
            .collect::<Vec<_>>();
        let pixels = image.as_raw();
        let mask_pixels = mask.as_raw();
        let mut planes = vec![0f32; plane * 3];
        planes
            .par_chunks_mut(side_x)
            .enumerate()
            .for_each(|(row, target)| {
                let (channel, y) = (row / side_y, row % side_y);
                let source_row =
                    super::processor::symmetric_index(y as u32, height) as usize * width as usize;
                for (value, &x) in target.iter_mut().zip(&columns) {
                    *value = f32::from(pixels[(source_row + x) * 3 + channel]) / 255.0;
                }
            });
        let mut binary = vec![0f32; plane];
        binary
            .par_chunks_mut(side_x)
            .enumerate()
            .for_each(|(y, target)| {
                let source_row =
                    super::processor::symmetric_index(y as u32, height) as usize * width as usize;
                for (value, &x) in target.iter_mut().zip(&columns) {
                    *value = if mask_pixels[source_row + x] > 0 {
                        1.0
                    } else {
                        0.0
                    };
                }
            });
        let signed_dist = super::processor::signed_distance(&binary, side_x, side_y);

        let State {
            session,
            image: image_buf,
            mask: mask_buf,
            signed_dist: signed_dist_buf,
            output: output_buf,
            stream,
        } = &mut *state;

        image_buf.upload(&planes, stream)?;
        mask_buf.upload(&binary, stream)?;
        signed_dist_buf.upload(&signed_dist, stream)?;
        let image_shape = [1, 3, i64::from(engine_height), i64::from(engine_width)];
        let mask_shape = [1, 1, i64::from(engine_height), i64::from(engine_width)];
        session.run(
            &[
                Binding::input("image", image_buf, &image_shape),
                Binding::input("mask", mask_buf, &mask_shape),
                Binding::input("signed_dist", signed_dist_buf, &mask_shape),
                Binding::output("output", output_buf),
            ],
            stream,
        )?;
        output_buf.download(&mut planes, stream)?;

        // Round so untouched pixels outside `mask ∪ detected_halo` round-trip
        // bit-identically with the input RGB bytes.
        let mut output = RgbImage::new(width, height);
        output
            .as_flat_samples_mut()
            .samples
            .par_chunks_mut(width as usize * 3)
            .enumerate()
            .for_each(|(y, row)| {
                for x in 0..width as usize {
                    let source = y * side_x + x;
                    for channel in 0..3 {
                        row[x * 3 + channel] = (planes[channel * plane + source].clamp(0.0, 1.0)
                            * 255.0)
                            .round() as u8;
                    }
                }
            });
        Ok(output)
    }

    /// Only direct callers with large HD-strategy crops get here; pipeline
    /// tiles fit an engine. Runs at the largest shape and keeps the original's
    /// pixels outside the mask + 6 px exterior halo ring.
    fn forward_resized(&self, image: &RgbImage, mask: &GrayImage) -> Result<RgbImage> {
        let (width, height) = image.dimensions();
        let (largest, _) = SHAPES[SHAPES.len() - 1];
        let (resized_width, resized_height) =
            super::processor::resize_dimensions(width, height, largest);
        let small = self.forward(
            &super::processor::resize_rgb(image, resized_width, resized_height)?,
            &super::processor::resize_gray(mask, resized_width, resized_height)?,
        )?;
        let mut output = super::processor::resize_rgb(&small, width, height)?;
        let binary_mask = GrayImage::from_fn(width, height, |x, y| {
            Luma([if mask.get_pixel(x, y)[0] >= 127 {
                255
            } else {
                0
            }])
        });
        let keep_ring = dilate(&binary_mask, Norm::L1, HALO_RING_RADIUS);
        for (index, value) in keep_ring.as_raw().iter().enumerate() {
            if *value == 0 {
                let offset = index * 3;
                output.as_flat_samples_mut().samples[offset..offset + 3]
                    .copy_from_slice(&image.as_raw()[offset..offset + 3]);
            }
        }
        Ok(output)
    }
}
