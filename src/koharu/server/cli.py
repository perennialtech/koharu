"""CLI entrypoint (`koharu-server`) running FastAPI and the in-process ML pipeline."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import signal
import sys
from collections.abc import Awaitable, Callable, Sequence

import uvicorn

from koharu._render import PageRenderer
from koharu.pipeline.orchestrator import Pipeline, PipelineConfig, PipelineError
from koharu.pipeline.translator import Provider, ProvidersConfig, parse_provider
from koharu.runtime.hf import DINOV3_LICENSE_URL, HuggingFaceFile, require_dinov3_license
from koharu.server.app import Engines, create_app
from koharu.server.jobs import Failure, Job, JobInput, Jobs

logger = logging.getLogger(__name__)


def _parse_boolish(value: str | None) -> bool:
    if value is None:
        return False
    low = value.strip().lower()
    if low in ("1", "true", "yes", "y", "on"):
        return True
    if low in ("0", "false", "no", "n", "off", ""):
        return False
    raise argparse.ArgumentTypeError(f"invalid boolean value '{value}'")


def _parse_listen(value: str) -> tuple[str, int]:
    if ":" not in value:
        raise argparse.ArgumentTypeError(f"expected HOST:PORT, got '{value}'")
    host, port_str = value.rsplit(":", 1)
    host = host.strip("[]")
    try:
        port = int(port_str)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid port '{port_str}'") from exc
    if not (0 <= port <= 65535):
        raise argparse.ArgumentTypeError(f"port out of range: {port}")
    return host, port


def _parse_translators(raw_items: Sequence[str]) -> list[Provider]:
    engines: list[Provider] = []
    for item in raw_items:
        for part in item.split(","):
            part = part.strip()
            if part:
                engines.append(parse_provider(part))
    return engines


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="koharu-server",
        description=(
            "Translate manga page images over HTTP.\n\n"
            "Translation credentials come from environment variables:\n"
            "  DEEPL_API_KEY, GOOGLE_CLOUD_TRANSLATION_API_KEY, AZURE_TRANSLATOR_KEY,\n"
            "  OPENROUTER_API_KEY, and optional OPENAI_COMPATIBLE_API_KEY."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--listen",
        default=os.environ.get("KOHARU_LISTEN", "0.0.0.0:8080"),
        help="Address for the HTTP listener (env: KOHARU_LISTEN, default: 0.0.0.0:8080).",
    )
    parser.add_argument(
        "--translator",
        action="append",
        default=[],
        help=(
            "Translation engine to try when a request names none. Repeat or separate with commas "
            "to fail over in order (env: KOHARU_TRANSLATORS). Providers: google-web, "
            "microsoft-edge, deeplx, deepl, google-cloud, azure, openrouter, openai-compatible."
        ),
    )
    parser.add_argument(
        "--openrouter-model",
        default=os.environ.get("KOHARU_OPENROUTER_MODEL"),
        help="Model the openrouter provider uses (env: KOHARU_OPENROUTER_MODEL).",
    )
    parser.add_argument(
        "--openai-compatible-model",
        default=os.environ.get("KOHARU_OPENAI_COMPATIBLE_MODEL"),
        help="Model the openai-compatible provider uses (env: KOHARU_OPENAI_COMPATIBLE_MODEL).",
    )
    parser.add_argument(
        "--deeplx-base-url",
        default=os.environ.get("KOHARU_DEEPLX_BASE_URL"),
        help="DeepLX server root (env: KOHARU_DEEPLX_BASE_URL).",
    )
    parser.add_argument(
        "--openai-compatible-base-url",
        default=os.environ.get("KOHARU_OPENAI_COMPATIBLE_BASE_URL"),
        help="OpenAI-compatible endpoint including /v1 (env: KOHARU_OPENAI_COMPATIBLE_BASE_URL).",
    )
    parser.add_argument(
        "--azure-region",
        default=os.environ.get("KOHARU_AZURE_REGION"),
        help="Azure AI Translator resource region (env: KOHARU_AZURE_REGION).",
    )
    parser.add_argument(
        "--idle-unload-seconds",
        type=int,
        default=int(os.environ.get("KOHARU_IDLE_UNLOAD_SECONDS", "60")),
        help=(
            "Seconds of idle time before unloading GPU models. Set to 0 to preload models at "
            "startup and keep them resident (env: KOHARU_IDLE_UNLOAD_SECONDS, default: 60)."
        ),
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("KOHARU_CONCURRENCY", "4")),
        help="Maximum concurrent pages in flight (env: KOHARU_CONCURRENCY, default: 4).",
    )
    parser.add_argument(
        "--accept-dinov3-license",
        action="store_true",
        default=_parse_boolish(os.environ.get("KOHARU_ACCEPT_DINOV3_LICENSE")),
        help=(
            "Accept Meta's DINOv3 License before downloading or loading koharu-layout-3 weights "
            f"({DINOV3_LICENSE_URL}) (env: KOHARU_ACCEPT_DINOV3_LICENSE)."
        ),
    )
    return parser


def build_configs(
    args: argparse.Namespace,
) -> tuple[PipelineConfig, ProvidersConfig]:
    if args.concurrency < 1:
        raise ValueError("--concurrency must be >= 1")
    if args.idle_unload_seconds < 0:
        raise ValueError("--idle-unload-seconds must be >= 0")

    raw_translators = list(args.translator)
    if not raw_translators and os.environ.get("KOHARU_TRANSLATORS"):
        raw_translators = [os.environ["KOHARU_TRANSLATORS"]]
    engines = _parse_translators(raw_translators)

    pipeline = PipelineConfig(accept_dinov3_license=bool(args.accept_dinov3_license))
    if engines:
        pipeline.engines = engines

    providers = ProvidersConfig(
        deeplx_base_url=args.deeplx_base_url or None,
        openai_compatible_base_url=args.openai_compatible_base_url or None,
        openai_compatible_model=args.openai_compatible_model or None,
        openrouter_model=args.openrouter_model or None,
        azure_region=args.azure_region or None,
    )
    for engine in pipeline.engines:
        try:
            providers.validate(engine)
        except ValueError as exc:
            raise ValueError(f"cannot use translator {engine.value}: {exc}") from exc
    return pipeline, providers


async def run_jobs(
    jobs: Jobs,
    process_fn: Callable[[Job, JobInput], Awaitable[bytes | None]],
    *,
    concurrency: int = 4,
    on_idle: Callable[[], None] | None = None,
    on_busy: Callable[[], None] | None = None,
) -> None:
    """Dispatch up to `concurrency` concurrent jobs directly in-process."""
    slots = asyncio.Semaphore(max(1, concurrency))
    active: set[asyncio.Task[None]] = set()
    in_flight = 0

    async def _execute(job: Job, inp: JobInput) -> None:
        nonlocal in_flight
        try:
            png = await process_fn(job, inp)
            job.finish(png=png)
        except PipelineError as exc:
            logger.error("translation pipeline failed job=%s: %s", job.id, exc)
            job.finish(failure=Failure(code=exc.code, stage=exc.stage))
        except Exception:
            logger.exception("image translation failed job=%s", job.id)
            job.finish(failure=Failure.processing())
        finally:
            slots.release()
            in_flight -= 1
            if in_flight == 0 and on_idle is not None and not jobs.shutdown_event.is_set():
                on_idle()

    try:
        while not jobs.shutdown_event.is_set():
            await slots.acquire()
            job = await jobs.queue.get()
            if job is None:
                slots.release()
                break
            inp = job.start()
            if inp is None:
                slots.release()
                continue
            in_flight += 1
            if on_busy is not None:
                on_busy()
            task = asyncio.create_task(_execute(job, inp))
            active.add(task)
            task.add_done_callback(active.discard)
    finally:
        if active:
            await asyncio.gather(*active, return_exceptions=True)


def _resolve_font_dataset(repo: str, rev: str, filename: str) -> str:
    return str(HuggingFaceFile(repo, rev, filename, repo_type="dataset").resolve())


async def _serve(args: argparse.Namespace) -> None:
    require_dinov3_license(bool(args.accept_dinov3_license))
    pipeline_config, providers_config = build_configs(args)
    host, port = _parse_listen(args.listen)

    jobs = Jobs()
    jobs.start_cleanup()
    pipeline = Pipeline(pipeline_config, providers_config, device=0)
    renderer = PageRenderer(font_resolver=_resolve_font_dataset)
    app = create_app(jobs, Engines(providers=providers_config, default=pipeline_config.engines))

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="warning",
        access_log=False,
        timeout_graceful_shutdown=8,
    )
    server = uvicorn.Server(config)
    server.install_signal_handlers = lambda: None  # type: ignore[method-assign]

    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, jobs.shutdown)

    idle_unload_seconds = int(args.idle_unload_seconds)
    idle_timer: asyncio.Task[None] | None = None
    busy = False

    def _cancel_idle() -> None:
        nonlocal idle_timer, busy
        busy = True
        if idle_timer is not None:
            idle_timer.cancel()
            idle_timer = None

    def _schedule_idle() -> None:
        nonlocal idle_timer, busy
        busy = False
        if idle_unload_seconds <= 0:
            return
        if idle_timer is not None:
            idle_timer.cancel()

        async def _unload_later() -> None:
            try:
                await pipeline.release_idle_scratch()
                await asyncio.sleep(idle_unload_seconds)
                if not busy and await pipeline.unload_models():
                    logger.info("unloaded idle models to reclaim GPU memory")
            except asyncio.CancelledError:
                return

        idle_timer = asyncio.create_task(_unload_later())

    async def _process(job: Job, inp: JobInput) -> bytes | None:
        return await pipeline.process_page(
            source_bytes=inp.source,
            language=inp.language,
            instructions=inp.instructions,
            engines=inp.engines,
            renderer=renderer,
            stop=job.stop,
            emit=job.progress,
        )

    async def _runner() -> None:
        if idle_unload_seconds == 0:
            await pipeline.preload_models()
            logger.info("preloaded models; idle unloading disabled")
        logger.info("translation worker ready pid=%d", os.getpid())
        await run_jobs(
            jobs,
            _process,
            concurrency=args.concurrency,
            on_idle=_schedule_idle,
            on_busy=_cancel_idle,
        )

    runner_task = asyncio.create_task(_runner())
    http_task = asyncio.create_task(server.serve())
    logger.info("Koharu HTTP server listening address=%s:%d", host, port)

    async def _watch_shutdown() -> None:
        await jobs.shutdown_event.wait()
        server.should_exit = True

    sd_watcher = asyncio.create_task(_watch_shutdown())
    try:
        done, _ = await asyncio.wait({runner_task, http_task}, return_when=asyncio.FIRST_COMPLETED)
        jobs.shutdown()
        server.should_exit = True
        for task in (runner_task, http_task):
            if task not in done:
                try:
                    await asyncio.wait_for(task, timeout=8.0)
                except TimeoutError:
                    task.cancel()
        for task in (runner_task, http_task):
            if task.done() and not task.cancelled():
                exc = task.exception()
                if exc is not None:
                    raise exc
    finally:
        sd_watcher.cancel()
        if idle_timer is not None:
            idle_timer.cancel()
        jobs.shutdown()
        await pipeline.close()


def _configure_logging() -> None:
    level_name = os.environ.get("KOHARU_LOG", os.environ.get("RUST_LOG", "INFO")).upper()
    level = logging.DEBUG if "DEBUG" in level_name else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
        force=True,
    )


def main(argv: Sequence[str] | None = None) -> None:
    _configure_logging()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)

    try:
        asyncio.run(_serve(args))
    except SystemExit as exc:
        code = int(exc.code) if isinstance(exc.code, int) else 1
        if code != 0:
            sys.exit(code)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
