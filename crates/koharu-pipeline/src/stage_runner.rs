use std::time::{Duration, Instant};

use koharu_scene::{EntityId, Patch};

use crate::{
    ErrorKind, PipelineConfig, PipelineError, Progress, Request, Stage,
    accelerator::AcceleratorGate,
    stages::{StageInput, Stages},
};

pub(crate) struct StageRunner {
    stages: Stages,
    accelerator: AcceleratorGate,
}

pub(crate) struct StageCompletion {
    pub page: EntityId,
    pub stage: Stage,
    pub model: &'static str,
    pub elapsed: Duration,
    pub patch: Result<Option<Patch>, PipelineError>,
}

impl StageRunner {
    pub(crate) fn new(
        config: PipelineConfig,
        translator: koharu_translator::Translator,
        device: &koharu_ml::Device,
    ) -> Self {
        Self {
            stages: Stages::new(config, translator, device),
            accelerator: AcceleratorGate::new(device),
        }
    }

    #[tracing::instrument(skip_all)]
    pub(crate) async fn run(
        &self,
        stage: Stage,
        input: StageInput,
        request: &Request,
    ) -> StageCompletion {
        let started = Instant::now();
        let page = input.page;
        let processor = self.stages.processor(stage);
        let model = processor.model();
        let stop = &request.stop;
        let fail = |kind, error: anyhow::Error| {
            processor.unload();
            let message = match kind {
                ErrorKind::ModelLoad => format!("failed to load {model}"),
                _ => format!("{model} failed"),
            };
            PipelineError::new(kind, Some(stage), error.context(message))
        };

        let run = async {
            if stop.stopped()
                || processor
                    .skip(&input)
                    .map_err(|e| fail(ErrorKind::Processing, e))?
            {
                return Ok(None);
            }

            // Local accelerator stages share one lane to prevent heterogeneous
            // TensorRT/CUDA contention and VRAM spikes. Remote HTTP translation
            // allocates no local CUDA memory and overlaps cleanly with both
            // same-page inpainting and the next page's detection/OCR/inpainting.
            let mut permit = if stage == Stage::Translation {
                None
            } else {
                self.accelerator.acquire(stage).await
            };
            let mut retried = false;
            while !stop.stopped() {
                request.emit(Progress::Loading {
                    page,
                    stage,
                    model: model.into(),
                });
                let (kind, error) = match processor.load().await {
                    Err(error) => (ErrorKind::ModelLoad, error),
                    Ok(()) if stop.stopped() => break,
                    Ok(()) => {
                        request.emit(Progress::Running {
                            page,
                            stage,
                            model: model.into(),
                        });
                        match processor.process(&input).await {
                            Ok(patch) => return Ok((!patch.is_empty()).then_some(patch)),
                            Err(error) => (ErrorKind::Processing, error),
                        }
                    }
                };
                if retried
                    || stop.stopped()
                    || stage == Stage::Translation
                    || !is_out_of_memory(&error)
                {
                    return Err(fail(kind, error));
                }
                drop(permit);
                tracing::warn!(%stage, %page, %error, "retrying stage after memory pressure");
                permit = self.accelerator.recover(stage, &self.stages).await;
                retried = true;
            }
            Ok(None)
        };

        // Hosted requests can be dropped. Native stages must keep their permit
        // until blocking inference returns.
        let patch = if stage == Stage::Translation {
            tokio::select! {
                biased;
                () = stop.cancelled() => Ok(None),
                outcome = run => outcome,
            }
        } else {
            run.await
        };
        StageCompletion {
            page,
            stage,
            model,
            elapsed: started.elapsed(),
            patch,
        }
    }

    pub(crate) async fn preload_all(&self) -> anyhow::Result<()> {
        let _permit = self.accelerator.acquire(Stage::Detection).await;
        for stage in Stage::ALL {
            self.stages.processor(stage).load().await?;
        }
        Ok(())
    }

    pub(crate) fn unload_all(&self) -> bool {
        let mut unloaded = false;
        for stage in Stage::ALL {
            unloaded |= self.stages.processor(stage).unload();
        }
        self.accelerator.release_scratch();
        unloaded
    }
}

fn is_out_of_memory(error: &anyhow::Error) -> bool {
    error.chain().any(|source| {
        let message = source.to_string().to_ascii_lowercase();
        message.contains("out of memory")
            || message.contains("cuda_error_out_of_memory")
            // TensorRT reports "Error Code 2: OutOfMemory".
            || message.contains("outofmemory")
            || message.contains("not enough memory")
            // ONNX Runtime's CUDA arena swallows the cudaMalloc error and
            // reports only this.
            || message.contains("failed to allocate memory for requested buffer")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn onnx_runtime_arena_exhaustion_is_out_of_memory() {
        let error = anyhow::anyhow!(
            "Non-zero status code returned while running Conv node. Status Message: \
             bfc_arena.cc:359 Failed to allocate memory for requested buffer of size 268435456"
        )
        .context("comic-text-bubble-detector failed");
        assert!(is_out_of_memory(&error));
    }
}
