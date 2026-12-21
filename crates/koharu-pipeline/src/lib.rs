//! In-process, scene-native model orchestration for Koharu.

mod accelerator;
mod config;
mod error;
mod images;
mod model_cell;
mod request;
mod scheduler;
mod scope;
mod stage_runner;
mod stages;

pub use config::{DetectionModel, InpaintingModel, OcrModel, PipelineConfig, TranslationConfig};
pub use error::{ErrorKind, PipelineError};
pub use request::{
    InpaintingMask, Operation, Progress, ProgressSink, Request, RequestTranslation, Stage,
    StopToken,
};
pub use scope::{Bounds, Scope};
pub use stages::{
    DetectionFusionConfig, FusedDetectionLayout, GlyphClaimCounts, InferredTypography,
    KoharuLayoutRFDetrSeg2XLConfig, LayoutItem, ReplayedDetectionPage, ReplayedOcrCrop,
    fuse_detections, replay_detection_page, replay_ocr_crops,
};

use images::ImageCache;
use model_cell::ModelCell;

use anyhow::{Context, Result, ensure};
use async_trait::async_trait;
use futures::{StreamExt, stream::FuturesUnordered};
use koharu_scene::{EntityId, Patch, Revision, Snapshot};
use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use scheduler::Scheduler;
use scope::NormalizedScope;
use stage_runner::{StageCompletion, StageRunner};
use stages::StageInput;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunStatus {
    Completed,
    Stopped,
}

#[derive(Debug)]
pub struct Report {
    pub status: RunStatus,
    pub base: Revision,
    pub final_revision: Revision,
    pub completed: usize,
    pub total: usize,
    pub elapsed: Duration,
}

#[derive(Debug)]
pub struct StageOutput {
    pub page: EntityId,
    pub stage: Stage,
    pub patch: Patch,
}

#[async_trait]
pub trait Committer: Send {
    async fn commit(&mut self, output: StageOutput) -> Result<Snapshot>;
}

#[async_trait]
impl Committer for koharu_scene::Session {
    async fn commit(&mut self, output: StageOutput) -> Result<Snapshot> {
        Ok(self.commit(output.patch).await?.snapshot)
    }
}

#[derive(Clone)]
pub struct Pipeline {
    runner: Arc<tokio::sync::RwLock<StageRunner>>,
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
            runner: Arc::new(tokio::sync::RwLock::new(StageRunner::new(
                config, translator, &device,
            ))),
        })
    }

    /// Loads every stage model up front so the first page does not pay model
    /// initialization latency.
    pub async fn preload_models(&self) -> Result<()> {
        self.runner.write().await.preload_all().await
    }

    /// Unloads all cached stage models and releases shared TensorRT scratch
    /// memory once no pipeline execution is in flight.
    pub async fn unload_models(&self) -> bool {
        self.runner.write().await.unload_all()
    }

    #[tracing::instrument(skip_all)]
    pub async fn execute(
        &self,
        mut snapshot: Snapshot,
        request: Request,
        committer: &mut dyn Committer,
    ) -> Result<Report, PipelineError> {
        let runner = self.runner.read().await;
        let started = Instant::now();
        let base = snapshot.revision();
        let invalid = |error| PipelineError::new(ErrorKind::InvalidInput, None, error);
        let stages = request.operation.stages().map_err(invalid)?;
        let scope = NormalizedScope::new(&snapshot, &request.scope, &stages).map_err(invalid)?;
        if let Some(mask) = &request.inpainting_mask
            && (!scope.pages.contains(&mask.page) || !stages.contains(&Stage::Inpainting))
        {
            return Err(PipelineError::new(
                ErrorKind::InvalidInput,
                Some(Stage::Inpainting),
                anyhow::anyhow!("the inpainting mask page is outside the inpainting scope"),
            ));
        }

        let total = scope.pages.len() * stages.len();
        let mut scheduler = Scheduler::new(&scope.pages, &stages);
        if let Some(sink) = &request.progress {
            sink(Progress::Started {
                pages: scope.pages.clone(),
                stages,
            });
        }
        let mut running = FuturesUnordered::new();
        let mut images = BTreeMap::<_, Arc<ImageCache>>::new();
        let mut completed = 0;
        let mut failure = None;
        loop {
            while !request.stop.stopped()
                && failure.is_none()
                && let Some((page, stage)) = scheduler.start_next()
            {
                let input = StageInput {
                    scene: snapshot.clone(),
                    page,
                    entities: scope.entities.clone(),
                    region: scope.region,
                    images: images.entry(page).or_default().clone(),
                    inpainting_mask: request
                        .inpainting_mask
                        .as_ref()
                        .filter(|mask| stage == Stage::Inpainting && mask.page == page)
                        .cloned(),
                    translation: request
                        .translation
                        .as_ref()
                        .filter(|_| stage == Stage::Translation)
                        .cloned(),
                };
                running.push(runner.run(stage, input, &request));
            }

            let Some(output) = running.next().await else {
                break;
            };
            // Drain native work even after a stop or failure, without publishing it.
            if request.stop.stopped() || failure.is_some() {
                continue;
            }
            let (page, stage) = (output.page, output.stage);
            match output.apply(&mut snapshot, committer, &request.stop).await {
                Ok(Some(event)) => {
                    if scheduler.complete_stage(page, stage) {
                        images.remove(&page);
                    }
                    completed += 1;
                    request.emit(event);
                }
                Ok(None) => {}
                Err(error) => failure = Some(error),
            }
        }

        if let Some(error) = failure {
            return Err(error);
        }
        let status = if request.stop.stopped() {
            RunStatus::Stopped
        } else if completed == total {
            RunStatus::Completed
        } else {
            return Err(PipelineError::new(
                ErrorKind::InvalidOutput,
                None,
                anyhow::anyhow!(
                    "pipeline scheduler stopped after {completed} of {total} work items"
                ),
            ));
        };
        Ok(Report {
            status,
            base,
            final_revision: snapshot.revision(),
            completed,
            total,
            elapsed: started.elapsed(),
        })
    }
}

impl StageCompletion {
    async fn apply(
        self,
        scene: &mut Snapshot,
        committer: &mut dyn Committer,
        stop: &StopToken,
    ) -> Result<Option<Progress>, PipelineError> {
        let Self {
            page,
            stage,
            model,
            elapsed,
            patch,
        } = self;
        let Some(patch) = patch? else {
            return Ok(Some(Progress::Skipped { page, stage }));
        };
        let patch = patch
            .rebase_on(scene)
            .context("failed to rebase stage output onto the latest scene")
            .map_err(|error| PipelineError::new(ErrorKind::InvalidOutput, Some(stage), error))?
            .with_label(format!("Pipeline {stage} for page {page}"));
        if stop.stopped() {
            return Ok(None);
        }
        let commit_error = |error| PipelineError::new(ErrorKind::Commit, Some(stage), error);
        let next = committer
            .commit(StageOutput { page, stage, patch })
            .await
            .with_context(|| format!("failed to commit {stage} output for page {page}"))
            .map_err(commit_error)?;
        validate_commit(scene, &next).map_err(commit_error)?;
        *scene = next;
        Ok(Some(Progress::Finished {
            page,
            stage,
            model: model.into(),
            elapsed,
        }))
    }
}

fn validate_commit(previous: &Snapshot, next: &Snapshot) -> Result<()> {
    ensure!(
        previous.project_id() == next.project_id(),
        "committer returned a snapshot from another project"
    );
    ensure!(
        next.revision() > previous.revision(),
        "committer did not advance the scene revision"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
