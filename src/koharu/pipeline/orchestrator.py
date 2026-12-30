"""4-stage async page pipeline with single-lane priority CUDA scheduling and OOM recovery."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import time
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from PIL import Image

from koharu.models.bubbles import RECOMMENDED_BUBBLE_THRESHOLD, ComicTextBubbleDetector
from koharu.models.hayai_ocr import HayaiOcr
from koharu.models.lama_halo import LaMaHalo, crop_size
from koharu.models.layout3 import KoharuLayout3
from koharu.models.panels import RECOMMENDED_PANEL_THRESHOLD, MangaPanelDetector
from koharu.pipeline.detection import (
    ProcessedDetectionPage,
    bubble_points,
    combine_detections,
    postprocess_page,
    rectangle_points,
    text_points,
)
from koharu.pipeline.inpainting import (
    LAMA_TILE_CONTEXT,
    FlatFillRegion,
    fill_uniform_regions,
    inpaint_remaining,
)
from koharu.pipeline.ocr import (
    PreparedOcrTarget,
    join_sub_ocr_texts,
    normalize_ocr_text,
    prepare_ocr_targets,
)
from koharu.pipeline.translator import (
    LanguageInfo,
    Provider,
    ProvidersConfig,
    TranslationRequest,
    Translator,
    is_ocr_stroke_noise,
)
from koharu.runtime.trt import Stream, cuda_memory, is_out_of_memory, release_scratch

logger = logging.getLogger(__name__)


class Stage(StrEnum):
    DETECTION = "detection"
    OCR = "ocr"
    TRANSLATION = "translation"
    INPAINTING = "inpainting"


ALL_STAGES: tuple[Stage, ...] = (
    Stage.DETECTION,
    Stage.OCR,
    Stage.TRANSLATION,
    Stage.INPAINTING,
)


class StageStatus(StrEnum):
    PENDING = "pending"
    LOADING = "loading"
    RUNNING = "running"
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
    CANCELLED = "cancelled"


class FailureCode(StrEnum):
    MODEL_LOAD_FAILED = "model_load_failed"
    PROCESSING_FAILED = "processing_failed"


@dataclass(slots=True)
class StageProgress:
    stage: Stage
    status: StageStatus
    model: str | None = None
    elapsed_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage.value,
            "status": self.status.value,
            "model": self.model,
            "elapsed_ms": self.elapsed_ms,
        }


@dataclass(slots=True)
class PipelineError(RuntimeError):
    code: FailureCode
    stage: Stage | None
    message: str

    def __str__(self) -> str:
        return self.message


@dataclass(slots=True)
class PipelineConfig:
    accept_dinov3_license: bool = False
    engines: list[Provider] = field(
        default_factory=lambda: [Provider.GOOGLE_WEB, Provider.MICROSOFT_EDGE]
    )


def _stage_priority(stage: Stage) -> int:
    if stage == Stage.OCR:
        return 0
    if stage == Stage.DETECTION:
        return 1
    return 2


class AcceleratorGate:
    """Single-lane priority lock for local CUDA stages: OCR > Detection > Inpainting."""

    def __init__(self) -> None:
        self._busy = False
        self._waiters: tuple[deque[asyncio.Future[None]], ...] = (deque(), deque(), deque())

    async def acquire(self, stage: Stage) -> None:
        if not self._busy:
            self._busy = True
            return
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[None] = loop.create_future()
        self._waiters[_stage_priority(stage)].append(fut)
        try:
            await fut
        except BaseException:
            if fut.done() and not fut.cancelled():
                self.release()
            raise

    def release(self) -> None:
        for q in self._waiters:
            while q:
                fut = q.popleft()
                if not fut.done():
                    fut.set_result(None)
                    return
        self._busy = False


class _DetectionModels:
    def __init__(self, accept_dinov3_license: bool, device: int, stream: Stream) -> None:
        self.layout = KoharuLayout3(
            accept_dinov3_license=accept_dinov3_license, device=device, stream=stream
        )
        self.panels = MangaPanelDetector(device=device, stream=stream)
        self.bubbles = ComicTextBubbleDetector(device=device, stream=stream)

    def close(self) -> None:
        self.layout.close()
        self.panels.close()
        self.bubbles.close()


def _noop_emit(_progress: StageProgress) -> None:
    return None


def build_render_scene(
    page: ProcessedDetectionPage,
    *,
    target_language: str,
    translations: Sequence[str | None] | None = None,
) -> dict[str, Any]:
    """Build the JSON scene dict consumed by `koharu._render.PageRenderer`."""
    height, width = page.page_text_mask.shape[:2]
    panels = [
        {"points": rectangle_points(d.bbox)}
        for item in page.layout
        if (d := page.detections[item.index]).label == "panel"
    ]
    bubbles = [
        {"id": item.index, "points": bubble_points(d)}
        for item in page.layout
        if (d := page.detections[item.index]).label == "bubble"
    ]
    texts: list[dict[str, Any]] = []
    for item, inf in zip(page.layout, page.inferred, strict=True):
        det = page.detections[item.index]
        if det.label != "text":
            continue
        t_idx = len(texts)
        typo = (
            {
                "size": inf.size,
                "color": [inf.color[0], inf.color[1], inf.color[2], 255],
                "stroke_color": (
                    [inf.stroke_color[0], inf.stroke_color[1], inf.stroke_color[2], 255]
                    if inf.stroke_color is not None
                    else None
                ),
                "stroke_width": inf.stroke_width,
                "writing_mode": inf.writing_mode,
            }
            if inf is not None
            else None
        )
        texts.append(
            {
                "points": text_points(det, inf.angle_degrees if inf is not None else None),
                "bubble_id": item.bubble,
                "source": "",
                "translation": (
                    translations[t_idx]
                    if translations is not None and t_idx < len(translations)
                    else None
                ),
                "target_language": target_language,
                "direction": inf.writing_mode if inf is not None else None,
                "typography": typo,
            }
        )
    return {
        "width": width,
        "height": height,
        "panels": panels,
        "bubbles": bubbles,
        "texts": texts,
    }


def _decode_source(source_bytes: bytes) -> tuple[Image.Image, np.ndarray, np.ndarray | None]:
    with Image.open(io.BytesIO(source_bytes)) as raw:
        has_alpha = raw.mode in ("RGBA", "LA", "PA") or "transparency" in raw.info
        if has_alpha:
            rgba = np.asarray(raw.convert("RGBA"), dtype=np.uint8)
            rgb = np.ascontiguousarray(rgba[:, :, :3])
            return Image.fromarray(rgb, mode="RGB"), rgb, rgba
        rgb_img = raw.convert("RGB")
        return rgb_img, np.asarray(rgb_img, dtype=np.uint8), None


class Pipeline:
    """Owns resident GPU models, translator, and single-lane CUDA scheduling."""

    def __init__(
        self,
        config: PipelineConfig,
        providers: ProvidersConfig | None = None,
        device: int = 0,
    ) -> None:
        self.config = config
        self.device = device
        self.translator = Translator(providers or ProvidersConfig())
        self.gate = AcceleratorGate()
        # Single dedicated CUDA thread keeps thread-local CUDA context state bound cleanly.
        self._cuda_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="koharu-cuda")
        self._stream: Stream | None = None
        self._det_models: _DetectionModels | None = None
        self._ocr_model: HayaiOcr | None = None
        self._lama_model: LaMaHalo | None = None

    async def _run_cuda(self, fn: Callable[..., Any], *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._cuda_pool, fn, *args)

    def _ensure_stream_sync(self) -> Stream:
        if self._stream is None:
            self._stream = Stream(self.device)
        return self._stream

    def _unload_stage_sync(self, stage: Stage) -> bool:
        if stage == Stage.DETECTION and self._det_models is not None:
            self._det_models.close()
            self._det_models = None
            return True
        if stage == Stage.OCR and self._ocr_model is not None:
            self._ocr_model.close()
            self._ocr_model = None
            return True
        if stage == Stage.INPAINTING and self._lama_model is not None:
            self._lama_model.close()
            self._lama_model = None
            return True
        return False

    def _load_stage_sync(self, stage: Stage) -> None:
        if stage == Stage.DETECTION and self._det_models is None:
            self._det_models = _DetectionModels(
                self.config.accept_dinov3_license, self.device, self._ensure_stream_sync()
            )
        elif stage == Stage.OCR and self._ocr_model is None:
            self._ocr_model = HayaiOcr(device=self.device, stream=self._ensure_stream_sync())
        elif stage == Stage.INPAINTING and self._lama_model is None:
            self._lama_model = LaMaHalo(device=self.device, stream=self._ensure_stream_sync())

    async def preload_models(self) -> None:
        await self.gate.acquire(Stage.DETECTION)
        try:
            for stage in (Stage.DETECTION, Stage.OCR, Stage.INPAINTING):
                await self._run_cuda(self._load_stage_sync, stage)
        finally:
            self.gate.release()

    async def unload_models(self) -> bool:
        await self.gate.acquire(Stage.DETECTION)
        try:

            def _unload() -> bool:
                changed = False
                for st in (Stage.DETECTION, Stage.OCR, Stage.INPAINTING):
                    changed |= self._unload_stage_sync(st)
                if self._stream is not None:
                    self._stream.close()
                    self._stream = None
                release_scratch(self.device)
                return changed

            return await self._run_cuda(_unload)
        finally:
            self.gate.release()

    async def release_idle_scratch(self) -> None:
        await self.gate.acquire(Stage.INPAINTING)
        try:
            await self._run_cuda(release_scratch, self.device)
        finally:
            self.gate.release()

    async def close(self) -> None:
        await self.unload_models()
        await self.translator.aclose()
        self._cuda_pool.shutdown(wait=True)

    async def _run_gpu_stage(
        self,
        stage: Stage,
        model_name: str,
        stop: asyncio.Event,
        emit: Callable[[StageProgress], None],
        work: Callable[[], Any],
        *,
        emit_completed: bool = True,
    ) -> Any:
        started = time.monotonic()
        await self.gate.acquire(stage)
        retried = False
        try:
            while not stop.is_set():
                emit(StageProgress(stage=stage, status=StageStatus.LOADING, model=model_name))
                try:
                    await self._run_cuda(self._load_stage_sync, stage)
                except Exception as exc:
                    if not retried and not stop.is_set() and is_out_of_memory(exc):
                        retried = True
                        await self._recover_oom(stage, exc)
                        continue
                    await self._run_cuda(self._unload_stage_sync, stage)
                    raise PipelineError(
                        FailureCode.MODEL_LOAD_FAILED, stage, f"failed to load {model_name}: {exc}"
                    ) from exc

                if stop.is_set():
                    return None
                emit(StageProgress(stage=stage, status=StageStatus.RUNNING, model=model_name))
                try:
                    result = await self._run_cuda(work)
                except Exception as exc:
                    if not retried and not stop.is_set() and is_out_of_memory(exc):
                        retried = True
                        await self._recover_oom(stage, exc)
                        continue
                    await self._run_cuda(self._unload_stage_sync, stage)
                    raise PipelineError(
                        FailureCode.PROCESSING_FAILED, stage, f"{model_name} failed: {exc}"
                    ) from exc

                if emit_completed:
                    emit(
                        StageProgress(
                            stage=stage,
                            status=StageStatus.COMPLETED,
                            model=model_name,
                            elapsed_ms=int((time.monotonic() - started) * 1000),
                        )
                    )
                return result
            return None
        finally:
            self.gate.release()

    async def _recover_oom(self, requested: Stage, exc: BaseException) -> None:
        logger.warning("retrying stage %s after memory pressure: %s", requested.value, exc)

        def _clear_others() -> None:
            for other in (Stage.DETECTION, Stage.OCR, Stage.INPAINTING):
                if other != requested:
                    self._unload_stage_sync(other)
            release_scratch(self.device)

        await self._run_cuda(_clear_others)
        self.gate.release()
        try:
            await asyncio.sleep(0.1)
            try:
                free_b, total_b = await asyncio.wait_for(
                    self._run_cuda(cuda_memory, self.device), timeout=0.5
                )
                logger.debug("CUDA memory before retry: free=%d total=%d", free_b, total_b)
            except Exception:
                pass
        finally:
            await self.gate.acquire(requested)

    async def detect_page(
        self,
        source_img: Image.Image,
        source_rgb: np.ndarray | None = None,
        *,
        stop: asyncio.Event | None = None,
        emit: Callable[[StageProgress], None] = _noop_emit,
    ) -> ProcessedDetectionPage | None:
        """Run Stage 1 (GPU detection models + CPU postprocessing) on one page."""
        stop_ev = stop or asyncio.Event()
        det_started = time.monotonic()

        def _detect_gpu() -> tuple[Any, Any, Any]:
            assert self._det_models is not None
            m = self._det_models
            layout = m.layout.inference(source_img)
            panels = m.panels.inference(source_img, RECOMMENDED_PANEL_THRESHOLD)
            comic = m.bubbles.inference(source_img, RECOMMENDED_BUBBLE_THRESHOLD)
            return layout, panels, comic

        raw_det = await self._run_gpu_stage(
            Stage.DETECTION,
            "koharu-layout-3",
            stop_ev,
            emit,
            _detect_gpu,
            emit_completed=False,
        )
        if raw_det is None or stop_ev.is_set():
            return None
        layout, panels, comic = raw_det
        rgb = (
            source_rgb
            if source_rgb is not None
            else np.asarray(source_img.convert("RGB"), dtype=np.uint8)
        )
        page = await asyncio.to_thread(
            lambda: postprocess_page(
                rgb,
                combine_detections(rgb, layout, panels, comic, RECOMMENDED_BUBBLE_THRESHOLD),
            )
        )
        emit(
            StageProgress(
                stage=Stage.DETECTION,
                status=StageStatus.COMPLETED,
                model="koharu-layout-3",
                elapsed_ms=int((time.monotonic() - det_started) * 1000),
            )
        )
        return None if stop_ev.is_set() else page

    async def ocr_page(
        self,
        source_rgb: np.ndarray,
        page: ProcessedDetectionPage,
        *,
        stop: asyncio.Event | None = None,
        emit: Callable[[StageProgress], None] = _noop_emit,
    ) -> tuple[list[PreparedOcrTarget], list[str]] | None:
        """Run Stage 2 (Hayai OCR + normalization) on one detected page."""
        stop_ev = stop or asyncio.Event()
        targets = await asyncio.to_thread(prepare_ocr_targets, source_rgb, page)
        if not targets:
            emit(StageProgress(stage=Stage.OCR, status=StageStatus.SKIPPED))
            return [], []

        flat_crops: list[Image.Image] = []
        spans: list[tuple[int, int]] = []
        for t in targets:
            start = len(flat_crops)
            if t.sub_crops:
                flat_crops.extend(t.sub_crops)
            else:
                flat_crops.append(t.crop)
            spans.append((start, len(flat_crops)))

        def _run_ocr() -> list[str]:
            assert self._ocr_model is not None
            raw = self._ocr_model.inference(flat_crops)
            out: list[str] = []
            for start, end in spans:
                if end - start == 1:
                    out.append(normalize_ocr_text(raw[start]))
                else:
                    out.append(join_sub_ocr_texts(raw[start:end]))
            return out

        source_texts = await self._run_gpu_stage(Stage.OCR, "hayai-ocr", stop_ev, emit, _run_ocr)
        if source_texts is None or stop_ev.is_set():
            return None
        return targets, source_texts

    async def process_page(
        self,
        *,
        source_bytes: bytes,
        language: LanguageInfo,
        instructions: str | None,
        engines: Sequence[Provider] | None,
        renderer: Any,
        stop: asyncio.Event,
        emit: Callable[[StageProgress], None],
    ) -> bytes | None:
        """Run Detection -> (OCR -> Translation) || Inpainting -> Rust PyO3 Render."""
        source_img, source_rgb, source_rgba = await asyncio.to_thread(_decode_source, source_bytes)
        height, width = source_rgb.shape[:2]

        # Stage 1: GPU Detection, then CPU postprocessing off the CUDA lane.
        page = await self.detect_page(source_img, source_rgb, stop=stop, emit=emit)
        if page is None:
            return None

        # Precompute scene geometry once and share bubble polygons with flat-fill inpainting.
        scene = await asyncio.to_thread(build_render_scene, page, target_language=language.tag)
        if stop.is_set():
            return None
        flat_fill_regions = [
            ff
            for b in scene["bubbles"]
            if (ff := FlatFillRegion.from_points(b["points"], width, height)) is not None
        ]

        # Stage 2+3 (OCR -> Translation) and Stage 4 (Inpainting) run concurrently.
        async def _ocr_and_translate() -> tuple[
            list[PreparedOcrTarget], list[str], list[str | None]
        ]:
            ocr_res = await self.ocr_page(source_rgb, page, stop=stop, emit=emit)
            if ocr_res is None or stop.is_set():
                return [], [], []
            ocr_targets, source_texts = ocr_res
            if not source_texts:
                emit(StageProgress(stage=Stage.TRANSLATION, status=StageStatus.SKIPPED))
                return [], [], []

            tr_started = time.monotonic()
            emit(
                StageProgress(
                    stage=Stage.TRANSLATION, status=StageStatus.RUNNING, model="translator"
                )
            )

            translate_indices: list[int] = []
            translate_sources: list[str] = []
            translations: list[str | None] = [None] * len(source_texts)
            for idx, src in enumerate(source_texts):
                if not src.strip():
                    continue
                if is_ocr_stroke_noise(src):
                    translations[idx] = ""
                else:
                    translate_indices.append(idx)
                    translate_sources.append(src)

            use_engines = list(engines) if engines else list(self.config.engines)
            req = TranslationRequest(
                segments=translate_sources,
                target_language=language,
                instructions=instructions,
                image=(
                    source_img if translate_sources and any(e.is_llm for e in use_engines) else None
                ),
            )
            tr_task = asyncio.create_task(self.translator.translate(use_engines, req))
            stop_task = asyncio.create_task(stop.wait())
            _, pending = await asyncio.wait(
                {tr_task, stop_task}, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            if stop.is_set():
                return [], [], []
            try:
                tr_res = tr_task.result()
            except Exception as exc:
                raise PipelineError(
                    FailureCode.PROCESSING_FAILED, Stage.TRANSLATION, f"translator failed: {exc}"
                ) from exc

            for idx, src, dst in zip(
                translate_indices, translate_sources, tr_res.translations, strict=True
            ):
                translations[idx] = "…" if src.strip() == "…" else dst

            emit(
                StageProgress(
                    stage=Stage.TRANSLATION,
                    status=StageStatus.COMPLETED,
                    model=tr_res.engine.value,
                    elapsed_ms=int((time.monotonic() - tr_started) * 1000),
                )
            )
            return ocr_targets, source_texts, translations

        async def _inpaint() -> np.ndarray | None:
            mask = page.page_text_mask
            if not np.any(mask):
                emit(StageProgress(stage=Stage.INPAINTING, status=StageStatus.SKIPPED))
                return None

            inp_started = time.monotonic()

            def _flat_fill() -> tuple[np.ndarray, np.ndarray]:
                out = source_rgb.copy()
                pending = mask.copy()
                fill_uniform_regions(out, pending, mask, flat_fill_regions)
                return out, pending

            out_rgb, pending = await asyncio.to_thread(_flat_fill)
            if stop.is_set():
                return None
            if not np.any(pending >= 127):
                emit(
                    StageProgress(
                        stage=Stage.INPAINTING,
                        status=StageStatus.COMPLETED,
                        model="lama",
                        elapsed_ms=int((time.monotonic() - inp_started) * 1000),
                    )
                )
                return out_rgb

            def _run_lama() -> np.ndarray:
                assert self._lama_model is not None
                return inpaint_remaining(
                    out_rgb, pending, LAMA_TILE_CONTEXT, crop_size, self._lama_model.inference
                )

            return await self._run_gpu_stage(Stage.INPAINTING, "lama", stop, emit, _run_lama)

        try:
            async with asyncio.TaskGroup() as tg:
                ocr_tr_task = tg.create_task(_ocr_and_translate())
                inpaint_task = tg.create_task(_inpaint())
        except* PipelineError as eg:
            raise eg.exceptions[0] from None
        except* Exception as eg:
            raise eg.exceptions[0] from None
        if stop.is_set():
            return None
        ocr_targets, source_texts, translations = ocr_tr_task.result()
        cleaned_rgb = inpaint_task.result()

        text_positions = [
            pos
            for pos, item in enumerate(page.layout)
            if page.detections[item.index].label == "text"
        ]
        entry_by_pos = dict(zip(text_positions, scene["texts"], strict=True))
        for target, src, tr in zip(ocr_targets, source_texts, translations, strict=True):
            entry = entry_by_pos[target.layout_pos]
            entry["source"] = src
            entry["translation"] = tr
            entry["direction"] = target.direction

        scene_json = json.dumps(scene, separators=(",", ":"))
        if stop.is_set():
            return None

        def _render() -> bytes:
            if source_rgba is not None:
                if cleaned_rgb is not None:
                    base = source_rgba.copy()
                    changed = (page.page_text_mask >= 127) | np.any(
                        cleaned_rgb != source_rgb, axis=2
                    )
                    base[changed, :3] = cleaned_rgb[changed]
                    base[changed, 3] = 255
                else:
                    base = source_rgba
                return renderer.render_page(base.tobytes(), True, scene_json)
            base_rgb = cleaned_rgb if cleaned_rgb is not None else source_rgb
            return renderer.render_page(base_rgb.tobytes(), False, scene_json)

        return await asyncio.to_thread(_render)
