//! Runs queued jobs on the worker process and restarts it when it dies.
//!
//! The server never loads the model runtimes or GPU drivers itself, so it can
//! exit normally. The worker is killed rather than shut down.

use std::{
    collections::HashMap,
    os::{fd::OwnedFd, unix::net::UnixStream},
    path::Path,
    process::Stdio,
    sync::Arc,
};

use anyhow::{Context, Result, bail};
use axum::body::Bytes;
use tokio::{
    net::unix::OwnedWriteHalf,
    process::{Child, Command},
    sync::{mpsc, watch},
    task::JoinHandle,
};
use uuid::Uuid;

use crate::{
    jobs::{Failure, Job},
    wire::{self, Reply, Request},
};

/// The command that starts a worker: this executable with the server's own
/// arguments plus `--worker`. The worker inherits the environment.
pub(crate) fn worker_command(executable: &Path) -> Command {
    let mut command = Command::new(executable);
    command.args(std::env::args_os().skip(1)).arg("--worker");
    // Expandable segments reduce fragmentation across page and tile sizes.
    if std::env::var_os("PYTORCH_CUDA_ALLOC_CONF").is_none() {
        command.env("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True");
    }
    // Bound glibc per-thread arenas so freed TensorRT host allocations are
    // returned cleanly to the OS instead of staying fragmented across ~70 threads.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    if std::env::var_os("MALLOC_ARENA_MAX").is_none() {
        command.env("MALLOC_ARENA_MAX", "2");
    }
    command
}

/// Runs up to `concurrency` queued jobs at once on the worker process and
/// restarts the worker if it dies. Fails if a worker exits before it is ready,
/// which means it cannot load its models and restarting would not help.
pub(crate) async fn run(
    command: impl Fn() -> Command,
    mut queue: mpsc::UnboundedReceiver<Arc<Job>>,
    mut shutdown: watch::Receiver<bool>,
    concurrency: usize,
) -> Result<()> {
    let concurrency = concurrency.max(1);
    loop {
        let mut worker = tokio::select! {
            biased;
            () = stopped(&mut shutdown) => return Ok(()),
            worker = Worker::start(command()) => worker?,
        };
        let mut in_flight = HashMap::<Uuid, (Arc<Job>, JoinHandle<()>)>::new();
        let (cancel_tx, mut cancel_rx) = mpsc::unbounded_channel::<Uuid>();
        let mut queue_closed = false;

        let died = loop {
            if queue_closed && in_flight.is_empty() {
                return Ok(());
            }
            tokio::select! {
                biased;
                () = stopped(&mut shutdown) => {
                    for (_, (_, watcher)) in in_flight.drain() {
                        watcher.abort();
                    }
                    return Ok(());
                }
                reply = worker.replies.recv() => match reply {
                    Some((Reply::Progress { id, progress }, _)) => {
                        if let Some((job, _)) = in_flight.get(&id) {
                            job.progress(progress);
                        }
                    }
                    Some((Reply::Translated { id }, png)) => {
                        if let Some((job, watcher)) = in_flight.remove(&id) {
                            watcher.abort();
                            job.finish(Ok(Some(png)));
                        }
                    }
                    Some((Reply::Stopped { id }, _)) => {
                        if let Some((job, watcher)) = in_flight.remove(&id) {
                            watcher.abort();
                            job.finish(Ok(None));
                        }
                    }
                    Some((Reply::Failed { id, failure }, _)) => {
                        if let Some((job, watcher)) = in_flight.remove(&id) {
                            watcher.abort();
                            job.finish(Err(failure));
                        }
                    }
                    Some((Reply::Ready, _)) | None => break true,
                },
                Some(id) = cancel_rx.recv() => {
                    if in_flight.contains_key(&id)
                        && wire::send(&mut worker.writer, &Request::Stop { id }, &[])
                            .await
                            .is_err()
                    {
                        break true;
                    }
                }
                job = queue.recv(), if !queue_closed && in_flight.len() < concurrency => {
                    let Some(job) = job else {
                        queue_closed = true;
                        continue;
                    };
                    let Some(input) = job.start() else {
                        continue;
                    };
                    let id = job.id();
                    let source = input.source.clone();
                    let watcher = {
                        let job = Arc::clone(&job);
                        let cancel_tx = cancel_tx.clone();
                        tokio::spawn(async move {
                            job.cancelled().await;
                            let _ = cancel_tx.send(id);
                        })
                    };
                    in_flight.insert(id, (job, watcher));
                    if wire::send(&mut worker.writer, &Request::Translate { id, input }, &source)
                        .await
                        .is_err()
                    {
                        break true;
                    }
                }
            }
        };

        if died {
            if *shutdown.borrow() {
                for (_, (_, watcher)) in in_flight.drain() {
                    watcher.abort();
                }
                return Ok(());
            }
            for (_, (job, watcher)) in in_flight.drain() {
                watcher.abort();
                job.finish(Err(Failure::processing()));
            }
            let _ = worker.child.start_kill();
            let status = worker.child.wait().await;
            tracing::error!(?status, "translation worker exited, restarting it");
        }
    }
}

async fn stopped(shutdown: &mut watch::Receiver<bool>) {
    let _ = shutdown.wait_for(|stopping| *stopping).await;
}

struct Worker {
    /// Dropping it kills the worker.
    child: Child,
    writer: OwnedWriteHalf,
    replies: mpsc::UnboundedReceiver<(Reply, Bytes)>,
}

impl Worker {
    /// Starts a worker and waits until it has loaded its models.
    async fn start(mut command: Command) -> Result<Self> {
        let (ours, theirs) = UnixStream::pair()?;
        let mut child = command
            .stdin(Stdio::from(OwnedFd::from(theirs)))
            .kill_on_drop(true)
            .spawn()
            .context("cannot start the translation worker")?;
        // Dropping `command` closed our copy of the worker's end, so the
        // socket reaches end of file when the worker dies.
        drop(command);
        ours.set_nonblocking(true)?;
        let (mut reader, writer) = tokio::net::UnixStream::from_std(ours)?.into_split();
        // Reading in its own task keeps a message whole across select branches.
        let (sender, mut replies) = mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Ok(reply) = wire::receive(&mut reader).await {
                if sender.send(reply).is_err() {
                    break;
                }
            }
        });
        match replies.recv().await {
            Some((Reply::Ready, _)) => {
                tracing::info!(pid = child.id(), "translation worker ready");
                Ok(Self {
                    child,
                    writer,
                    replies,
                })
            }
            _ => bail!(
                "translation worker exited during startup: {}",
                child.wait().await?
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use koharu_translator::Language;

    use super::*;
    use crate::jobs::{Input, Jobs, Status};

    const FAKE_WORKER: &str = "KOHARU_FAKE_WORKER";

    fn page(instructions: Option<&str>) -> Input {
        Input {
            source: Bytes::from_static(b"page"),
            media_type: "image/png".to_owned(),
            width: 1,
            height: 1,
            language: Language::English,
            instructions: instructions.map(ToOwned::to_owned),
            engines: None,
        }
    }

    async fn wait_until_finished(jobs: &Jobs, id: uuid::Uuid) -> Arc<Job> {
        let job = jobs.get(&id.to_string()).unwrap();
        tokio::time::timeout(
            Duration::from_secs(10),
            job.subscribe()
                .wait_for(|state| state.snapshot().status.terminal_event().is_some()),
        )
        .await
        .unwrap()
        .unwrap();
        job
    }

    /// Acts as a worker that supports crashing ("crash"), holding until
    /// stopped ("hold"), and translating every other page into "png".
    async fn fake_worker() {
        let (mut reader, mut writer) = wire::stdin_socket().unwrap().into_split();
        let (tx, mut rx) = mpsc::unbounded_channel::<(Reply, Bytes)>();
        tokio::spawn(async move {
            while let Some((reply, body)) = rx.recv().await {
                if wire::send(&mut writer, &reply, &body).await.is_err() {
                    break;
                }
            }
        });
        tx.send((Reply::Ready, Bytes::new())).unwrap();
        let mut held = HashMap::<Uuid, ()>::new();
        while let Ok((request, _)) = wire::receive::<Request>(&mut reader).await {
            match request {
                Request::Translate { id, input } => match input.instructions.as_deref() {
                    Some("crash") => std::process::abort(),
                    Some("hold") => {
                        held.insert(id, ());
                    }
                    _ => {
                        tx.send((Reply::Translated { id }, Bytes::from_static(b"png")))
                            .unwrap();
                    }
                },
                Request::Stop { id } => {
                    if held.remove(&id).is_some() {
                        tx.send((Reply::Stopped { id }, Bytes::new())).unwrap();
                    }
                }
            }
        }
    }

    #[tokio::test]
    async fn a_crashed_worker_fails_its_job_and_restarts() {
        if std::env::var_os(FAKE_WORKER).is_some() {
            return fake_worker().await;
        }
        let (jobs, queue) = Jobs::new();
        let supervisor = tokio::spawn(run(
            || {
                let mut command = Command::new(std::env::current_exe().unwrap());
                command
                    .args([
                        "--exact",
                        "supervisor::tests::a_crashed_worker_fails_its_job_and_restarts",
                    ])
                    .env(FAKE_WORKER, "1")
                    .stdout(Stdio::null());
                command
            },
            queue,
            jobs.subscribe_shutdown(),
            1,
        ));
        let crashed = jobs.submit(page(Some("crash"))).unwrap().id;
        let next = jobs.submit(page(None)).unwrap().id;

        assert_eq!(
            wait_until_finished(&jobs, crashed).await.snapshot().status,
            Status::Failed
        );
        let next = wait_until_finished(&jobs, next).await;
        assert_eq!(next.snapshot().status, Status::Completed);
        assert_eq!(next.result().unwrap(), "png");

        jobs.shutdown();
        supervisor.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn concurrent_jobs_complete_and_cancel_independently() {
        if std::env::var_os(FAKE_WORKER).is_some() {
            return fake_worker().await;
        }
        let (jobs, queue) = Jobs::new();
        let supervisor = tokio::spawn(run(
            || {
                let mut command = Command::new(std::env::current_exe().unwrap());
                command
                    .args([
                        "--exact",
                        "supervisor::tests::concurrent_jobs_complete_and_cancel_independently",
                    ])
                    .env(FAKE_WORKER, "1")
                    .stdout(Stdio::null());
                command
            },
            queue,
            jobs.subscribe_shutdown(),
            2,
        ));
        let held = jobs.submit(page(Some("hold"))).unwrap().id;
        let fast = jobs.submit(page(None)).unwrap().id;

        // `fast` must complete while `held` is still running in the worker.
        let fast = wait_until_finished(&jobs, fast).await;
        assert_eq!(fast.snapshot().status, Status::Completed);
        assert_eq!(fast.result().unwrap(), "png");

        // Cancelling `held` must stop only `held`.
        jobs.get(&held.to_string()).unwrap().cancel();
        let held = wait_until_finished(&jobs, held).await;
        assert_eq!(held.snapshot().status, Status::Cancelled);

        jobs.shutdown();
        supervisor.await.unwrap().unwrap();
    }

    #[tokio::test]
    async fn a_worker_that_exits_during_startup_stops_the_supervisor() {
        let (jobs, queue) = Jobs::new();
        let result = run(
            || Command::new("false"),
            queue,
            jobs.subscribe_shutdown(),
            4,
        )
        .await;
        assert!(result.is_err());
    }
}
