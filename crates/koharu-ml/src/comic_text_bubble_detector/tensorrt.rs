//! ogkalu's RT-DETRv2 comic text and bubble detector on TensorRT-RTX.
//!
//! Runs the pinned fixed-shape 640x640 FP16/FP32 mixed-precision ONNX graph on
//! TensorRT-RTX with transient per-call I/O buffers so Turing+ deployments do
//! not load ONNX Runtime or pin I/O VRAM between calls.

use std::path::Path;

use anyhow::{Result, ensure};
use koharu_tensorrt::{Binding, DeviceBuffer, Session, Stream};

use super::model::{NUM_LABELS, NUM_QUERIES, Output, SIZE};

const PIXEL_VALUES: usize = 3 * SIZE * SIZE;
const LOGITS: usize = NUM_QUERIES * NUM_LABELS;
const PRED_BOXES: usize = NUM_QUERIES * 4;
const F32: usize = std::mem::size_of::<f32>();

/// Field order drops the session before the stream it ran on.
pub(super) struct Network {
    session: Session,
    stream: Stream,
    device: u32,
}

impl Network {
    pub(super) fn load(device: u32, path: &Path) -> Result<Self> {
        let stream = Stream::new(device)?;
        // Disable TF32 on FP32 layers to preserve RT-DETRv2 box accuracy.
        let session = crate::backend::tensorrt_session_with_tf32(
            device,
            path,
            "comic-text-and-bubble-detector",
            false,
            false,
            &[],
        )?;
        Ok(Self {
            session,
            stream,
            device,
        })
    }

    pub(super) fn forward(&mut self, pixel_values: &[f32]) -> Result<Output> {
        ensure!(
            pixel_values.len() == PIXEL_VALUES,
            "comic detector expects {PIXEL_VALUES} input values, got {}",
            pixel_values.len()
        );
        let mut pixel_buf = DeviceBuffer::new(self.device, PIXEL_VALUES * F32)?;
        let logits_buf = DeviceBuffer::new(self.device, LOGITS * F32)?;
        let boxes_buf = DeviceBuffer::new(self.device, PRED_BOXES * F32)?;

        pixel_buf.upload(pixel_values, &self.stream)?;
        let shape = [1, 3, SIZE as i64, SIZE as i64];
        self.session.run(
            &[
                Binding::input("pixel_values", &pixel_buf, &shape),
                Binding::output("logits", &logits_buf),
                Binding::output("pred_boxes", &boxes_buf),
            ],
            &self.stream,
        )?;
        let mut logits = vec![0.0; LOGITS];
        let mut pred_boxes = vec![0.0; PRED_BOXES];
        logits_buf.download(&mut logits, &self.stream)?;
        boxes_buf.download(&mut pred_boxes, &self.stream)?;
        Ok(Output { logits, pred_boxes })
    }
}
