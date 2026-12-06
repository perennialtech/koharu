//! ogkalu's RT-DETRv2 comic text and bubble detector on TensorRT-RTX.
//!
//! Runs the pinned fixed-shape 640x640 FP32 ONNX graph on TensorRT-RTX so
//! Turing+ deployments do not need to load ONNX Runtime solely for bubble
//! detection and share the process-wide TensorRT activation scratch buffer.

use std::path::Path;

use anyhow::{Result, ensure};
use koharu_tensorrt::{Binding, DeviceBuffer, Session, Stream};

use super::model::{NUM_LABELS, NUM_QUERIES, Output, SIZE};

const PIXEL_VALUES: usize = 3 * SIZE * SIZE;
const LOGITS: usize = NUM_QUERIES * NUM_LABELS;
const PRED_BOXES: usize = NUM_QUERIES * 4;
const F32: usize = std::mem::size_of::<f32>();

/// Field order drops the buffers and session before the stream they ran on.
pub(super) struct Network {
    session: Session,
    pixel_values: DeviceBuffer,
    logits: DeviceBuffer,
    pred_boxes: DeviceBuffer,
    stream: Stream,
}

impl Network {
    pub(super) fn load(device: u32, path: &Path) -> Result<Self> {
        let stream = Stream::new(device)?;
        // Disable TF32 to match the ONNX Runtime FP32 path; TF32 shifts
        // RT-DETRv2 boxes by several pixels on dense pages.
        let session = crate::backend::tensorrt_session_with_tf32(
            device,
            path,
            "comic-text-and-bubble-detector",
            true,
            false,
            &[],
        )?;
        let buffer = |floats: usize| DeviceBuffer::new(device, floats * F32);
        Ok(Self {
            session,
            pixel_values: buffer(PIXEL_VALUES)?,
            logits: buffer(LOGITS)?,
            pred_boxes: buffer(PRED_BOXES)?,
            stream,
        })
    }

    pub(super) fn forward(&mut self, pixel_values: &[f32]) -> Result<Output> {
        ensure!(
            pixel_values.len() == PIXEL_VALUES,
            "comic detector expects {PIXEL_VALUES} input values, got {}",
            pixel_values.len()
        );
        self.pixel_values.upload(pixel_values, &self.stream)?;
        let shape = [1, 3, SIZE as i64, SIZE as i64];
        self.session.run(
            &[
                Binding::input("pixel_values", &self.pixel_values, &shape),
                Binding::output("logits", &self.logits),
                Binding::output("pred_boxes", &self.pred_boxes),
            ],
            &self.stream,
        )?;
        let mut logits = vec![0.0; LOGITS];
        let mut pred_boxes = vec![0.0; PRED_BOXES];
        self.logits.download(&mut logits, &self.stream)?;
        self.pred_boxes.download(&mut pred_boxes, &self.stream)?;
        Ok(Output { logits, pred_boxes })
    }
}
