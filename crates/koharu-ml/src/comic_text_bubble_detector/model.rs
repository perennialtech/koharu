//! ogkalu's RT-DETRv2 (ResNet-50-vd) comic text and bubble detector on ONNX
//! Runtime or TensorRT-RTX.
//!
//! The graph is transformers v4.57.6 `RTDetrV2ForObjectDetection` in eval
//! mode, exported from the pinned checkpoint at a fixed 640x640 input:
//! https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/rt_detr_v2/modeling_rt_detr_v2.py
//! The checkpoint's own `detector.onnx` comes from the original RT-DETR code
//! and moves boxes by up to a pixel against these weights, so it is not used.

use std::path::Path;

use anyhow::{Result, ensure};
use koharu_tensorrt::{Binding, DeviceBuffer, Session as TrtSession, Stream};
use ort::{session::Session, value::TensorRef};

use crate::{
    Device,
    backend::{Shapes, onnx_session, tensorrt_session},
};

pub(super) const NUM_LABELS: usize = 3;
pub(super) const NUM_QUERIES: usize = 300;
pub(super) const SIZE: usize = 640;

const PIXEL_VALUES: usize = 3 * SIZE * SIZE;
const LOGITS: usize = NUM_QUERIES * NUM_LABELS;
const PRED_BOXES: usize = NUM_QUERIES * 4;
const F32: usize = std::mem::size_of::<f32>();

#[derive(Debug)]
pub(super) struct Output {
    /// Final decoder layer class logits, `[NUM_QUERIES, NUM_LABELS]`.
    pub logits: Vec<f32>,
    /// Final decoder layer boxes as normalized `cx, cy, w, h`, `[NUM_QUERIES, 4]`.
    pub pred_boxes: Vec<f32>,
}

pub(super) enum Model {
    Onnx(Session),
    /// Field order drops the session before the stream it ran on.
    TensorRt {
        session: Box<TrtSession>,
        stream: Stream,
        device: u32,
    },
}

impl std::fmt::Debug for Model {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Onnx(session) => formatter
                .debug_struct("Model")
                .field("session", session)
                .finish(),
            Self::TensorRt { .. } => formatter.debug_struct("Model").finish_non_exhaustive(),
        }
    }
}

impl Model {
    pub(super) fn load(device: &Device, path: &Path) -> Result<Self> {
        // FP32 on CUDA, without TF32: BF16 moves boxes by several pixels and
        // drops about 6% of the transformers FP32 detections on the hard-page
        // set, and TF32 still moves boxes by up to 7 px, while FP32 on CUDA
        // matches the CPU to 0.02 px. The 43M-parameter network is cheap at
        // FP32.
        Ok(Self::Onnx(onnx_session(device, path, Shapes::Fixed)?))
    }

    pub(super) fn load_tensorrt(device: u32, path: &Path) -> Result<Self> {
        let stream = Stream::new(device)?;
        let session = tensorrt_session(device, path, "comic-text-and-bubble-detector", false, &[])?;
        Ok(Self::TensorRt {
            session: Box::new(session),
            stream,
            device,
        })
    }

    /// Runs the detector on planar `[1, 3, SIZE, SIZE]` RGB in `[0, 1]`.
    pub(super) fn forward(&mut self, pixel_values: &[f32]) -> Result<Output> {
        match self {
            Self::Onnx(session) => {
                let input = TensorRef::from_array_view(([1, 3, SIZE, SIZE], pixel_values))?;
                let outputs = session.run(ort::inputs![input])?;
                let (logits_shape, logits) = outputs["logits"].try_extract_tensor::<f32>()?;
                let (boxes_shape, pred_boxes) =
                    outputs["pred_boxes"].try_extract_tensor::<f32>()?;
                ensure!(
                    logits_shape.as_ref() == [1, NUM_QUERIES as i64, NUM_LABELS as i64],
                    "unexpected comic detector logits shape {logits_shape:?}"
                );
                ensure!(
                    boxes_shape.as_ref() == [1, NUM_QUERIES as i64, 4],
                    "unexpected comic detector box shape {boxes_shape:?}"
                );
                Ok(Output {
                    logits: logits.to_vec(),
                    pred_boxes: pred_boxes.to_vec(),
                })
            }
            Self::TensorRt {
                session,
                stream,
                device,
            } => {
                ensure!(
                    pixel_values.len() == PIXEL_VALUES,
                    "comic detector expects {PIXEL_VALUES} input values, got {}",
                    pixel_values.len()
                );
                let pixel_buf = DeviceBuffer::from_slice(*device, pixel_values, stream)?;
                let logits_buf = DeviceBuffer::new(*device, LOGITS * F32)?;
                let boxes_buf = DeviceBuffer::new(*device, PRED_BOXES * F32)?;
                let shape = [1, 3, SIZE as i64, SIZE as i64];
                session.run(
                    &[
                        Binding::input("pixel_values", &pixel_buf, &shape),
                        Binding::output("logits", &logits_buf),
                        Binding::output("pred_boxes", &boxes_buf),
                    ],
                    stream,
                )?;
                let mut logits = vec![0.0; LOGITS];
                let mut pred_boxes = vec![0.0; PRED_BOXES];
                logits_buf.download(&mut logits, stream)?;
                boxes_buf.download(&mut pred_boxes, stream)?;
                Ok(Output { logits, pred_boxes })
            }
        }
    }
}
