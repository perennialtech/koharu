use std::time::Duration;

use tokio::sync::{Semaphore, SemaphorePermit};

use crate::{Stage, stages::Stages};

pub(crate) struct AcceleratorGate {
    device: koharu_ml::Device,
    lane: Option<Semaphore>,
}

impl AcceleratorGate {
    pub(crate) fn new(device: &koharu_ml::Device) -> Self {
        Self {
            device: device.clone(),
            // Heterogeneous CUDA model pairs took 2.5–4 times longer together
            // than back-to-back on the target workload.
            lane: (device.backend == koharu_ml::Backend::Cuda).then(|| Semaphore::new(1)),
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
        let permit = self.acquire().await?;
        for stage in Stage::ALL {
            if stage != requested && stages.unload(stage) {
                tracing::debug!(%stage, "unloaded model while recovering from memory pressure");
            }
        }
        self.release_scratch();
        // Give the driver a sampling interval to reclaim freed allocations.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let device = self.device.index;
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
