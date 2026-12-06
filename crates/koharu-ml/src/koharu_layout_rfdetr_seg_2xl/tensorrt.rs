//! RF-DETR's network and tiled FP16 mask head on TensorRT-RTX.
//!
//! The network graph computes the DINOv2 backbone in FP16 (with standard ONNX
//! Attention imported as fused `IAttention`) and keeps LayerNorms and the
//! transformer decoder / box / class heads in FP32. The mask head runs in FP16
//! over 2x2 overlapping 84x84 spatial tiles (252x252 mask logits with a 12 px
//! halo covering the six 3x3 depthwise blocks plus bilinear resize), cutting
//! mask-head activation scratch from 987 MiB to ~143 MiB while matching the
//! full-frame head.
//!
//! All device I/O buffers are allocated transiently per call so no GPU buffer
//! stays pinned between stages.

use std::path::Path;

use anyhow::{Result, ensure};
use half::f16;
use koharu_tensorrt::{Binding, DeviceBuffer, Session, ShapeRange, Stream};
use rayon::prelude::*;

use super::model::{
    HIDDEN_DIM, MASK_RESOLUTION, NUM_CLASSES_WITH_BACKGROUND, NUM_QUERIES, RESOLUTION,
    SPATIAL_RESOLUTION,
};

const PIXEL_VALUES: usize = 3 * RESOLUTION * RESOLUTION;
const SPATIAL_FEATURES: usize = HIDDEN_DIM * SPATIAL_RESOLUTION * SPATIAL_RESOLUTION;
const MASK_PIXELS: usize = MASK_RESOLUTION * MASK_RESOLUTION;
const TILE_SPATIAL: usize = 84;
const TILE_MASK: usize = TILE_SPATIAL * 3;
const QUADRANT_MASK: usize = MASK_RESOLUTION / 2;
const TILE_OFFSET_SPATIAL: usize = SPATIAL_RESOLUTION - TILE_SPATIAL;
const TILE_CROP_MASK: usize = TILE_MASK - QUADRANT_MASK;
const F16: usize = std::mem::size_of::<u16>();
const F32: usize = std::mem::size_of::<f32>();

/// Field order drops the sessions before the stream they ran on.
pub(super) struct Network {
    network: Session,
    mask_head: Session,
    /// Host copy of the latest `forward`'s `[HIDDEN_DIM, 160, 160]` features
    /// for 2x2 tiled `masks` projection (keeps 0 MiB pinned on GPU).
    spatial_features: Vec<f32>,
    stream: Stream,
    device: u32,
}

/// Host copies of the network outputs postprocessing reads.
pub(super) struct Outputs {
    pub pred_logits: Vec<f32>,
    pub pred_boxes: Vec<f32>,
    pub query_features: Vec<f32>,
}

impl Network {
    pub(super) fn load(device: u32, network: &Path, mask_head: &Path) -> Result<Self> {
        let stream = Stream::new(device)?;
        let network =
            crate::backend::tensorrt_session(device, network, "koharu-layout-highres", false, &[])?;
        let hidden = HIDDEN_DIM as i64;
        let mask_head = crate::backend::tensorrt_session(
            device,
            mask_head,
            "koharu-layout-highres-mask-head",
            false,
            &[ShapeRange {
                name: "query_features",
                min: &[1, 1, hidden],
                opt: &[1, 32, hidden],
                max: &[1, NUM_QUERIES as i64, hidden],
            }],
        )?;
        Ok(Self {
            network,
            mask_head,
            spatial_features: Vec::new(),
            stream,
            device,
        })
    }

    pub(super) fn forward(&mut self, pixel_values: &[f32]) -> Result<Outputs> {
        ensure!(
            pixel_values.len() == PIXEL_VALUES,
            "RF-DETR expects {PIXEL_VALUES} input values, got {}",
            pixel_values.len()
        );
        let mut pixel_buf = DeviceBuffer::new(self.device, PIXEL_VALUES * F32)?;
        let pred_logits_buf =
            DeviceBuffer::new(self.device, NUM_QUERIES * NUM_CLASSES_WITH_BACKGROUND * F32)?;
        let pred_boxes_buf = DeviceBuffer::new(self.device, NUM_QUERIES * 4 * F32)?;
        let spatial_buf = DeviceBuffer::new(self.device, SPATIAL_FEATURES * F32)?;
        let query_buf = DeviceBuffer::new(self.device, NUM_QUERIES * HIDDEN_DIM * F32)?;

        pixel_buf.upload(pixel_values, &self.stream)?;
        let shape = [1, 3, RESOLUTION as i64, RESOLUTION as i64];
        self.network.run(
            &[
                Binding::input("pixel_values", &pixel_buf, &shape),
                Binding::output("pred_logits", &pred_logits_buf),
                Binding::output("pred_boxes", &pred_boxes_buf),
                Binding::output("spatial_features", &spatial_buf),
                Binding::output("query_features", &query_buf),
            ],
            &self.stream,
        )?;
        drop(pixel_buf);

        let mut outputs = Outputs {
            pred_logits: vec![0.0; NUM_QUERIES * NUM_CLASSES_WITH_BACKGROUND],
            pred_boxes: vec![0.0; NUM_QUERIES * 4],
            query_features: vec![0.0; NUM_QUERIES * HIDDEN_DIM],
        };
        pred_logits_buf.download(&mut outputs.pred_logits, &self.stream)?;
        pred_boxes_buf.download(&mut outputs.pred_boxes, &self.stream)?;
        query_buf.download(&mut outputs.query_features, &self.stream)?;
        self.spatial_features.resize(SPATIAL_FEATURES, 0.0);
        spatial_buf.download(&mut self.spatial_features, &self.stream)?;
        Ok(outputs)
    }

    /// Mask logits for `selected`, the packed `[K, HIDDEN_DIM]` features of
    /// the queries postprocessing keeps, projected in 2x2 overlapping tiles
    /// against the spatial features of the latest `forward`.
    pub(super) fn masks(&mut self, selected: &[f32]) -> Result<Vec<f32>> {
        let queries = selected.len() / HIDDEN_DIM;
        ensure!(
            (1..=NUM_QUERIES).contains(&queries) && selected.len() == queries * HIDDEN_DIM,
            "RF-DETR's mask head takes 1 to {NUM_QUERIES} queries, got {} values",
            selected.len()
        );
        ensure!(
            self.spatial_features.len() == SPATIAL_FEATURES,
            "RF-DETR mask head called before forward"
        );

        let tile_sf_elems = HIDDEN_DIM * TILE_SPATIAL * TILE_SPATIAL;
        let tile_mask_elems = queries * TILE_MASK * TILE_MASK;
        let mut tile_sf_buf = DeviceBuffer::new(self.device, tile_sf_elems * F32)?;
        let mut query_buf = DeviceBuffer::new(self.device, selected.len() * F32)?;
        let tile_mask_buf = DeviceBuffer::new(self.device, tile_mask_elems * F16)?;
        query_buf.upload(selected, &self.stream)?;

        let spatial_shape = [
            1,
            HIDDEN_DIM as i64,
            TILE_SPATIAL as i64,
            TILE_SPATIAL as i64,
        ];
        let query_shape = [1, queries as i64, HIDDEN_DIM as i64];

        let mut tile_sf_host = vec![0.0f32; tile_sf_elems];
        let mut tile_mask_f16 = vec![0u16; tile_mask_elems];
        let mut masks = vec![0.0f32; queries * MASK_PIXELS];
        let sf_plane = SPATIAL_RESOLUTION * SPATIAL_RESOLUTION;

        for (ty, (sy, cy)) in [(0usize, 0usize), (TILE_OFFSET_SPATIAL, TILE_CROP_MASK)]
            .into_iter()
            .enumerate()
        {
            for (tx, (sx, cx)) in [(0usize, 0usize), (TILE_OFFSET_SPATIAL, TILE_CROP_MASK)]
                .into_iter()
                .enumerate()
            {
                tile_sf_host
                    .par_chunks_mut(TILE_SPATIAL * TILE_SPATIAL)
                    .enumerate()
                    .for_each(|(c, dst_plane)| {
                        let src_plane = &self.spatial_features[c * sf_plane..(c + 1) * sf_plane];
                        for y in 0..TILE_SPATIAL {
                            let src_off = (sy + y) * SPATIAL_RESOLUTION + sx;
                            dst_plane[y * TILE_SPATIAL..(y + 1) * TILE_SPATIAL]
                                .copy_from_slice(&src_plane[src_off..src_off + TILE_SPATIAL]);
                        }
                    });
                tile_sf_buf.upload(&tile_sf_host, &self.stream)?;
                self.mask_head.run(
                    &[
                        Binding::input("spatial_features", &tile_sf_buf, &spatial_shape),
                        Binding::input("query_features", &query_buf, &query_shape),
                        Binding::output("mask_logits", &tile_mask_buf),
                    ],
                    &self.stream,
                )?;
                tile_mask_buf.download(&mut tile_mask_f16, &self.stream)?;

                let dst_y0 = ty * QUADRANT_MASK;
                let dst_x0 = tx * QUADRANT_MASK;
                let tile_plane = TILE_MASK * TILE_MASK;
                masks
                    .par_chunks_mut(MASK_PIXELS)
                    .enumerate()
                    .for_each(|(q, dst_mask)| {
                        let src_tile = &tile_mask_f16[q * tile_plane..(q + 1) * tile_plane];
                        for y in 0..QUADRANT_MASK {
                            let src_row = &src_tile[(cy + y) * TILE_MASK + cx..][..QUADRANT_MASK];
                            let dst_row = &mut dst_mask[(dst_y0 + y) * MASK_RESOLUTION + dst_x0..]
                                [..QUADRANT_MASK];
                            for (dst, &bits) in dst_row.iter_mut().zip(src_row) {
                                *dst = f16::from_bits(bits).to_f32();
                            }
                        }
                    });
            }
        }
        Ok(masks)
    }
}
