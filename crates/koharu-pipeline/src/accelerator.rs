use std::time::Duration;

use koharu_ml::Device;
use tokio::sync::{Semaphore, SemaphorePermit};

use crate::{Stage, stages::Stages};

pub(crate) struct AcceleratorGate {
    device: Device,
    lane: Option<Semaphore>,
}

impl AcceleratorGate {
    pub(crate) fn new(device: &Device) -> Self {
        Self {
            // Heterogeneous CUDA model pairs took 2.5–4 times longer together
            // than back-to-back on the target workload.
            device: *device,
            lane: matches!(device, Device::Cuda { .. }).then(|| Semaphore::new(1)),
        }
    }

    pub(crate) async fn acquire(&self) -> Option<SemaphorePermit<'_>> {
        Some(
            self.lane
                .as_ref()?
                .acquire()
                .await
                .expect("accelerator lane is never closed"),
        )
    }

    pub(crate) fn release_scratch(&self) {
        koharu_ml::release_scratch(&self.device);
    }

    pub(crate) async fn recover(
        &self,
        requested: Stage,
        stages: &Stages,
    ) -> Option<SemaphorePermit<'_>> {
        let Device::Cuda { index: device, .. } = self.device else {
            return None;
        };
        let permit = self.acquire().await?;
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
