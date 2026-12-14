//! The worker process, which owns the models and GPU devices.
//!
//! The server starts it and kills it with SIGKILL, so nothing here shuts down
//! cleanly: the kernel and driver reclaim device memory when the process dies.

use std::{collections::BTreeMap, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use axum::body::Bytes;
use koharu_pipeline::{
    Pipeline, PipelineError, Request as PipelineRequest, RequestTranslation, RunStatus, StopToken,
};
use koharu_rasterizer::{CpuRasterizer, RasterOptions};
use koharu_renderer::Renderer;
use koharu_scene::{AssetInput, AssetMetadata, AssetRole, At, PageDraft, Session};
use tokio::sync::mpsc;

use crate::{
    Arguments,
    jobs::{Failure, Input, StageProgress},
    wire::{self, Reply, Request},
};

/// Initializes the runtimes, then translates pages until the server closes the socket.
pub(crate) async fn run(arguments: &Arguments) -> Result<()> {
    let (mut reader, mut writer) = wire::stdin_socket()
        .context("worker stdin is not a socket")?
        .into_split();
    let (pipeline_config, provider_config) = arguments.configs()?;
    let device = koharu_ml::device(false);
    let mut features = vec![koharu_ml::Feature::TensorRt];
    if device.compute_capability() < 80 {
        features.push(koharu_ml::Feature::Torch);
    }
    if device.compute_capability() < 75 {
        features.push(koharu_ml::Feature::OnnxRuntime);
    }
    koharu_ml::init(&features)
        .await
        .context("cannot initialize model runtimes")?;
    let worker = Worker {
        pipeline: Pipeline::from_config(pipeline_config, provider_config, device)?,
        renderer: Renderer::new()?,
        rasterizer: CpuRasterizer::new(),
    };

    // Replies come from the pipeline's progress callback as well as this
    // task, so one task owns the write half.
    let (replies, mut outgoing) = mpsc::unbounded_channel::<(Reply, Bytes)>();
    tokio::spawn(async move {
        while let Some((reply, body)) = outgoing.recv().await {
            if wire::send(&mut writer, &reply, &body).await.is_err() {
                break;
            }
        }
    });

    // `Stop` arrives while a translation runs, so another task reads.
    let (pages, mut queue) = mpsc::unbounded_channel();
    tokio::spawn(async move {
        let mut current = StopToken::default();
        while let Ok((request, body)) = wire::receive(&mut reader).await {
            match request {
                Request::Translate(mut input) => {
                    input.source = body;
                    current = StopToken::default();
                    if pages.send((input, current.clone())).is_err() {
                        break;
                    }
                }
                Request::Stop => current.stop(),
            }
        }
    });

    let idle_unload = (arguments.idle_unload_seconds > 0)
        .then(|| Duration::from_secs(arguments.idle_unload_seconds));
    if idle_unload.is_none() {
        worker
            .pipeline
            .preload_models()
            .await
            .context("cannot preload models")?;
        tracing::info!("preloaded models; idle unloading disabled");
    }

    let _ = replies.send((Reply::Ready, Bytes::new()));
    let mut models_loaded = idle_unload.is_none();
    loop {
        let next = match (idle_unload, models_loaded) {
            (Some(timeout), true) => match tokio::time::timeout(timeout, queue.recv()).await {
                Ok(item) => item,
                Err(_) => {
                    if worker.pipeline.unload_models().await {
                        tracing::info!("unloaded idle models to reclaim GPU memory");
                    }
                    models_loaded = false;
                    continue;
                }
            },
            _ => queue.recv().await,
        };
        let Some((input, stop)) = next else {
            break;
        };
        models_loaded = true;
        let reply = match worker.translate(input, &stop, &replies).await {
            Ok(Some(png)) => (Reply::Translated, png),
            Ok(None) => (Reply::Stopped, Bytes::new()),
            Err(error) => {
                let failure = match error.downcast::<PipelineError>() {
                    Ok(error) => Failure::from(error),
                    Err(error) => {
                        tracing::error!(error = ?error, "image translation failed");
                        Failure::processing()
                    }
                };
                (Reply::Failed(failure), Bytes::new())
            }
        };
        let _ = replies.send(reply);
        if idle_unload.is_some() && queue.is_empty() {
            koharu_ml::release_scratch(&device);
        }
    }
    Ok(())
}

struct Worker {
    pipeline: Pipeline,
    renderer: Renderer,
    rasterizer: CpuRasterizer,
}

impl Worker {
    async fn translate(
        &self,
        input: Input,
        stop: &StopToken,
        replies: &mpsc::UnboundedSender<(Reply, Bytes)>,
    ) -> Result<Option<Bytes>> {
        let Input {
            source,
            media_type,
            width,
            height,
            language,
            instructions,
            engines,
        } = input;
        let mut session = Session::memory().await?;
        let mut edit = session.snapshot().edit();
        let page = edit.add_page(
            PageDraft::new("page", f64::from(width), f64::from(height)),
            At::End,
        )?;
        edit.set_asset(
            page,
            &AssetRole::new("source")?,
            AssetInput::new(
                source,
                media_type,
                AssetMetadata {
                    width: Some(width),
                    height: Some(height),
                    attributes: BTreeMap::new(),
                },
            ),
        )?;
        let snapshot = session.commit(edit.finish()?).await?.snapshot;
        let progress = replies.clone();
        let report = self
            .pipeline
            .execute(
                snapshot,
                PipelineRequest {
                    translation: Some(RequestTranslation {
                        target_language: language,
                        instructions,
                        engines,
                    }),
                    stop: stop.clone(),
                    progress: Some(Arc::new(move |event| {
                        if let Some(update) = StageProgress::from_event(event) {
                            let _ = progress.send((Reply::Progress(update), Bytes::new()));
                        }
                    })),
                    ..PipelineRequest::default()
                },
                &mut session,
            )
            .await?;
        if report.status == RunStatus::Stopped || stop.stopped() {
            return Ok(None);
        }
        let frame = self.renderer.render(&session.snapshot(), page).await?;
        if stop.stopped() {
            return Ok(None);
        }
        let frame = frame.raster_frame()?;
        let rasterizer = self.rasterizer.clone();
        tokio::task::spawn_blocking(move || {
            let raster = rasterizer.rasterize(&frame, RasterOptions::default())?;
            Ok(Some(Bytes::from(raster.encode_png()?)))
        })
        .await?
    }
}
