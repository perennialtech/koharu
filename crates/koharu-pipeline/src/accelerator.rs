use std::{collections::VecDeque, sync::Mutex, time::Duration};

use koharu_ml::Device;
use tokio::sync::oneshot;

use crate::{Stage, stages::Stages};

const PRIORITY_LEVELS: usize = 3;

fn stage_priority(stage: Stage) -> usize {
    match stage {
        // OCR directly unblocks remote translation (the primary wall-clock
        // bottleneck), so run it ahead of queued detections and inpainting.
        Stage::Ocr => 0,
        Stage::Detection => 1,
        Stage::Inpainting | Stage::Translation => 2,
    }
}

struct LaneState {
    busy: bool,
    waiters: [VecDeque<oneshot::Sender<()>>; PRIORITY_LEVELS],
}

pub(crate) struct AcceleratorPermit<'a> {
    gate: &'a AcceleratorGate,
}

impl Drop for AcceleratorPermit<'_> {
    fn drop(&mut self) {
        self.gate.release();
    }
}

pub(crate) struct AcceleratorGate {
    device: Device,
    lane: Option<Mutex<LaneState>>,
}

impl AcceleratorGate {
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            // Heterogeneous CUDA model pairs took 2.5–4 times longer together
            // than back-to-back on the target workload.
            device: *device,
            lane: matches!(device, Device::Cuda { .. }).then(|| {
                Mutex::new(LaneState {
                    busy: false,
                    waiters: std::array::from_fn(|_| VecDeque::new()),
                })
            }),
        }
    }

    pub(crate) async fn acquire(&self, stage: Stage) -> Option<AcceleratorPermit<'_>> {
        let lane = self.lane.as_ref()?;
        let mut rx = {
            let mut state = lane.lock().unwrap_or_else(|e| e.into_inner());
            if !state.busy {
                state.busy = true;
                return Some(AcceleratorPermit { gate: self });
            }
            let (tx, rx) = oneshot::channel();
            state.waiters[stage_priority(stage)].push_back(tx);
            rx
        };

        struct CancelGuard<'a> {
            gate: &'a AcceleratorGate,
            rx: &'a mut oneshot::Receiver<()>,
            armed: bool,
        }
        impl Drop for CancelGuard<'_> {
            fn drop(&mut self) {
                if self.armed {
                    self.rx.close();
                    if self.rx.try_recv().is_ok() {
                        self.gate.release();
                    }
                }
            }
        }

        let mut guard = CancelGuard {
            gate: self,
            rx: &mut rx,
            armed: true,
        };
        let _ = (&mut *guard.rx).await;
        guard.armed = false;
        Some(AcceleratorPermit { gate: self })
    }

    fn release(&self) {
        let Some(lane) = self.lane.as_ref() else {
            return;
        };
        let mut state = lane.lock().unwrap_or_else(|e| e.into_inner());
        for queue in &mut state.waiters {
            while let Some(waiter) = queue.pop_front() {
                if waiter.send(()).is_ok() {
                    return;
                }
            }
        }
        state.busy = false;
    }

    pub(crate) fn release_scratch(&self) {
        koharu_ml::release_scratch(&self.device);
    }

    pub(crate) async fn recover(
        &self,
        requested: Stage,
        stages: &Stages,
    ) -> Option<AcceleratorPermit<'_>> {
        let Device::Cuda { index: device, .. } = self.device else {
            return None;
        };
        let permit = self.acquire(requested).await?;
        for stage in Stage::ALL {
            if stage != requested && stages.processor(stage).unload() {
                tracing::debug!(%stage, "unloaded model while recovering from memory pressure");
            }
        }
        self.release_scratch();
        // Give the driver a sampling interval to reclaim freed allocations.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let sample = tokio::task::spawn_blocking(move || koharu_ml::cuda_memory(device));
        match tokio::time::timeout(Duration::from_millis(500), sample).await {
            Ok(Ok(Ok((free, total)))) => {
                tracing::debug!(device, free, total, "CUDA memory before retry")
            }
            result => tracing::debug!(?result, "CUDA memory sample unavailable before retry"),
        }
        Some(permit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn prioritizes_ocr_before_detection_before_inpainting() {
        let gate = AcceleratorGate::new(&Device::Cuda {
            index: 0,
            compute_capability: 86,
        });
        let held = gate.acquire(Stage::Detection).await.unwrap();
        let order = std::sync::Arc::new(Mutex::new(Vec::new()));

        let mut inp_fut = Box::pin(gate.acquire(Stage::Inpainting));
        let mut det_fut = Box::pin(gate.acquire(Stage::Detection));
        let mut ocr_fut = Box::pin(gate.acquire(Stage::Ocr));

        // Poll each once so all three register in the lane's wait queues.
        assert!(futures::poll!(&mut inp_fut).is_pending());
        assert!(futures::poll!(&mut det_fut).is_pending());
        assert!(futures::poll!(&mut ocr_fut).is_pending());

        drop(held);
        tokio::join!(
            async {
                let permit = inp_fut.await.unwrap();
                order.lock().unwrap().push(Stage::Inpainting);
                drop(permit);
            },
            async {
                let permit = det_fut.await.unwrap();
                order.lock().unwrap().push(Stage::Detection);
                drop(permit);
            },
            async {
                let permit = ocr_fut.await.unwrap();
                order.lock().unwrap().push(Stage::Ocr);
                drop(permit);
            },
        );
        assert_eq!(
            *order.lock().unwrap(),
            vec![Stage::Ocr, Stage::Detection, Stage::Inpainting]
        );
    }
}
