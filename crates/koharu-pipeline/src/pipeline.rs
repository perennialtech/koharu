use std::sync::Arc;

use anyhow::Result;
use koharu_scene::Snapshot;

use crate::{
    Committer, PipelineConfig, PipelineError, Report, Request, execution::Execution,
    stage_runner::StageRunner,
};

#[derive(Clone)]
pub struct Pipeline {
    runner: Arc<tokio::sync::Mutex<StageRunner>>,
}

impl Pipeline {
    pub fn load(device: koharu_ml::Device) -> Result<Self> {
        Self::from_config(
            PipelineConfig::load()?,
            koharu_translator::ProvidersConfig::load()?,
            device,
        )
    }

    #[tracing::instrument(skip_all)]
    pub fn from_config(
        config: PipelineConfig,
        providers: koharu_translator::ProvidersConfig,
        device: koharu_ml::Device,
    ) -> Result<Self> {
        let translator = koharu_translator::Translator::from_config(providers)?;
        Ok(Self {
            runner: Arc::new(tokio::sync::Mutex::new(StageRunner::new(
                config, translator, &device,
            ))),
        })
    }

    /// Unloads all cached stage models and releases shared TensorRT scratch
    /// memory once no pipeline execution is in flight.
    pub async fn unload_models(&self) -> bool {
        self.runner.lock().await.unload_all()
    }

    #[tracing::instrument(skip_all)]
    pub async fn execute(
        &self,
        snapshot: Snapshot,
        request: Request,
        committer: &mut dyn Committer,
    ) -> std::result::Result<Report, PipelineError> {
        let runner = self.runner.lock().await;
        Execution::new(&runner, snapshot, request, committer)?
            .run()
            .await
    }
}
