//! File downloads with parallel range transfers and transient-error retries.

use std::{
    future::Future,
    path::Path,
    sync::{Arc, OnceLock},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use backon::{ExponentialBuilder, Retryable};
use futures::{StreamExt, TryStreamExt, stream};
use reqwest::{StatusCode, header};
use tokio::io::{AsyncSeekExt, AsyncWriteExt, BufWriter};

use crate::network;

const CHUNK_SIZE: u64 = 64 * 1024 * 1024;
const RETRY_MAX_DELAY: Duration = Duration::from_secs(5);
const RETRY_MIN_DELAY: Duration = Duration::from_millis(250);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(120);
const WRITE_BUFFER_SIZE: usize = 256 * 1024;

type DownloadClient = Arc<reqwest_middleware::ClientWithMiddleware>;

static CLIENT: OnceLock<DownloadClient> = OnceLock::new();

#[derive(Clone, Copy)]
struct Chunk {
    start: u64,
    end: u64,
}

impl Chunk {
    const fn len(self) -> u64 {
        self.end - self.start + 1
    }
}

fn client(http: reqwest::Client, max_retries: usize) -> DownloadClient {
    CLIENT
        .get_or_init(|| {
            Arc::new(
                reqwest_middleware::ClientBuilder::new(http)
                    .with(reqwest_retry::RetryTransientMiddleware::new_with_policy(
                        reqwest_retry::policies::ExponentialBackoff::builder()
                            .build_with_max_retries(max_retries as u32),
                    ))
                    .build(),
            )
        })
        .clone()
}

async fn cleanup_on_err(destination: &Path, result: Result<()>) -> Result<()> {
    if result.is_err() {
        let _ = tokio::fs::remove_file(destination).await;
    }
    result
}

pub(crate) async fn fetch(url: &str, destination: &Path) -> Result<()> {
    let config = network::config()?;
    let http = network::http()?;
    let read_timeout = Duration::from_secs(config.read_timeout.max(1));
    let max_retries = config.max_retries as usize;
    let client = client(http, max_retries);
    let result = fetch_http(&client, url, destination, read_timeout, max_retries).await;
    cleanup_on_err(destination, result).await
}

/// For a retryable stream error, `retry_after` supplies the minimum delay
/// (zero when the server did not specify one).
pub(crate) async fn receive<F, S, B, E>(
    name: &str,
    destination: &Path,
    config: network::Config,
    open: impl Fn() -> F,
    retry_after: impl Fn(&E) -> Option<Duration>,
) -> Result<()>
where
    F: Future<Output = Result<(Option<u64>, S), E>>,
    S: futures::Stream<Item = Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::error::Error + Send + Sync + 'static,
{
    let read_timeout = Duration::from_secs(config.read_timeout.max(1));
    let result = (|| async {
        let file = tokio::fs::File::create(destination).await?;
        let (total, stream) = tokio::time::timeout(read_timeout, open())
            .await
            .context("opening download stream timed out")??;
        write_stream(file, total.unwrap_or(0), read_timeout, stream).await
    })
    .retry(backoff(config.max_retries as usize))
    .adjust(|error, backoff| {
        let backoff = backoff?;
        if error.is::<tokio::time::error::Elapsed>()
            || error
                .downcast_ref::<LengthMismatch>()
                .is_some_and(|length| length.completed < length.total)
        {
            return Some(backoff);
        }
        let minimum = retry_after(error.downcast_ref::<E>()?)?;
        Some(stream_retry_delay(backoff, minimum))
    })
    .notify(|error, delay| tracing::warn!(?delay, %error, "restarting {name}"))
    .await;
    cleanup_on_err(destination, result).await
}

fn stream_retry_delay(backoff: Duration, retry_after: Duration) -> Duration {
    backoff.max(retry_after).min(MAX_RETRY_AFTER)
}

async fn fetch_http(
    client: &reqwest_middleware::ClientWithMiddleware,
    url: &str,
    destination: &Path,
    read_timeout: Duration,
    max_retries: usize,
) -> Result<()> {
    let response = tokio::time::timeout(
        read_timeout,
        client
            .get(url)
            .header(header::RANGE, "bytes=0-0")
            .header(header::ACCEPT_ENCODING, "identity")
            .send(),
    )
    .await
    .context("download probe timed out")??;
    if response.status() == StatusCode::PARTIAL_CONTENT {
        let content_range = response
            .headers()
            .get(header::CONTENT_RANGE)
            .context("range probe omitted Content-Range")?
            .to_str()?;
        let (_, total) = content_range
            .split_once('/')
            .context("range probe returned invalid Content-Range")?;
        let total = total.parse::<u64>()?;
        if total == 0 {
            tokio::fs::File::create(destination).await?;
            return Ok(());
        }
        return fetch_ranges(client, url, destination, total, read_timeout, max_retries).await;
    }
    if response.status() == StatusCode::RANGE_NOT_SATISFIABLE
        && response
            .headers()
            .get(header::CONTENT_RANGE)
            .is_some_and(|value| value == "bytes */0")
    {
        tokio::fs::File::create(destination).await?;
        return Ok(());
    }
    let response = response.error_for_status()?;
    drop(response);
    (|| fetch_stream(client, url, destination, read_timeout))
        .retry(backoff(max_retries))
        .when(retryable)
        .notify(|error, delay| tracing::warn!(?delay, %error, "retrying download stream"))
        .await
}

async fn fetch_stream(
    client: &reqwest_middleware::ClientWithMiddleware,
    url: &str,
    destination: &Path,
    read_timeout: Duration,
) -> Result<()> {
    let response = tokio::time::timeout(
        read_timeout,
        client
            .get(url)
            .header(header::ACCEPT_ENCODING, "identity")
            .send(),
    )
    .await
    .context("download request timed out")??
    .error_for_status()?;
    let total = response.content_length().unwrap_or(0);
    write_stream(
        tokio::fs::File::create(destination).await?,
        total,
        read_timeout,
        response.bytes_stream(),
    )
    .await
}

async fn fetch_ranges(
    client: &reqwest_middleware::ClientWithMiddleware,
    url: &str,
    destination: &Path,
    total: u64,
    read_timeout: Duration,
    max_retries: usize,
) -> Result<()> {
    tokio::fs::File::create(destination)
        .await?
        .set_len(total)
        .await?;
    let chunks = (0..total).step_by(CHUNK_SIZE as usize).map(|start| Chunk {
        start,
        end: (start + CHUNK_SIZE).min(total) - 1,
    });
    stream::iter(chunks)
        .map(|chunk| async move {
            (|| fetch_range(client, url, destination, total, chunk, read_timeout))
                .retry(backoff(max_retries))
                .when(retryable)
                .notify(|error, delay| {
                    tracing::warn!(start = chunk.start, end = chunk.end, ?delay, %error, "retrying download range");
                })
                .await
        })
        .buffer_unordered(connection_count())
        .try_collect::<()>()
        .await?;
    Ok(())
}

async fn fetch_range(
    client: &reqwest_middleware::ClientWithMiddleware,
    url: &str,
    destination: &Path,
    total: u64,
    chunk: Chunk,
    read_timeout: Duration,
) -> Result<()> {
    let response = tokio::time::timeout(
        read_timeout,
        client
            .get(url)
            .header(
                header::RANGE,
                format!("bytes={}-{}", chunk.start, chunk.end),
            )
            .header(header::ACCEPT_ENCODING, "identity")
            .send(),
    )
    .await
    .context("download range request timed out")??
    .error_for_status()?;
    let expected = format!("bytes {}-{}/{}", chunk.start, chunk.end, total);
    let actual = response
        .headers()
        .get(header::CONTENT_RANGE)
        .context("download range omitted Content-Range")?
        .to_str()?;
    if actual != expected {
        bail!("download range returned {actual}, expected {expected}");
    }

    let mut file = tokio::fs::OpenOptions::new()
        .write(true)
        .open(destination)
        .await?;
    file.seek(std::io::SeekFrom::Start(chunk.start)).await?;
    let mut file = BufWriter::with_capacity(WRITE_BUFFER_SIZE, file);
    let mut body = response.bytes_stream();
    let mut received = 0;
    while let Some(bytes) = tokio::time::timeout(read_timeout, body.next())
        .await
        .context("download range read timed out")?
    {
        let bytes = bytes?;
        file.write_all(&bytes).await?;
        received += bytes.len() as u64;
    }
    file.flush().await?;
    ensure!(
        received == chunk.len(),
        "download range ended after {received} bytes"
    );
    Ok(())
}

async fn write_stream<S, B, E>(
    file: tokio::fs::File,
    total: u64,
    read_timeout: Duration,
    mut body: S,
) -> Result<()>
where
    S: futures::Stream<Item = std::result::Result<B, E>> + Unpin,
    B: AsRef<[u8]>,
    E: std::error::Error + Send + Sync + 'static,
{
    let mut output = BufWriter::with_capacity(WRITE_BUFFER_SIZE, file);
    let mut completed = 0;
    let transfer = async {
        while let Some(bytes) = tokio::time::timeout(read_timeout, body.next())
            .await
            .context("download read timed out")?
        {
            let bytes = bytes?;
            output.write_all(bytes.as_ref()).await?;
            completed += bytes.as_ref().len() as u64;
        }
        Ok::<_, anyhow::Error>(())
    }
    .await;
    // A Tokio file may still have a blocking write in flight when the body fails.
    output.flush().await?;
    transfer?;
    if total > 0 && completed != total {
        return Err(anyhow::Error::msg(LengthMismatch { completed, total }));
    }
    Ok(())
}

#[derive(Debug)]
struct LengthMismatch {
    completed: u64,
    total: u64,
}

impl std::fmt::Display for LengthMismatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "download ended after {} of {} bytes",
            self.completed, self.total
        )
    }
}

fn backoff(max_retries: usize) -> ExponentialBuilder {
    ExponentialBuilder::default()
        .with_min_delay(RETRY_MIN_DELAY)
        .with_max_delay(RETRY_MAX_DELAY)
        .with_max_times(max_retries)
        .with_jitter()
}

fn connection_count() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(8)
        .saturating_mul(2)
        .clamp(8, 32)
}

fn retryable(error: &anyhow::Error) -> bool {
    error
        .chain()
        .find_map(|cause| cause.downcast_ref::<reqwest::Error>())
        .map(|error| error.is_body() || error.is_decode())
        .unwrap_or(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stream_retries_honor_the_server_delay_up_to_two_minutes() {
        let backoff = Duration::from_millis(250);
        for (server_seconds, expected) in [
            (0, backoff),
            (60, Duration::from_secs(60)),
            (3600, Duration::from_secs(120)),
        ] {
            assert_eq!(
                stream_retry_delay(backoff, Duration::from_secs(server_seconds)),
                expected
            );
        }
    }
}
