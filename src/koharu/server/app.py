"""FastAPI HTTP/SSE/OpenAPI interface and upload validation/sRGB normalization."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

import numpy as np
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from PIL import Image, ImageCms
from starlette.datastructures import UploadFile

from koharu.pipeline.translator import (
    ENGLISH,
    LANGUAGES,
    Provider,
    ProvidersConfig,
    parse_language,
    parse_provider,
)
from koharu.server.jobs import JobInput, Jobs

logger = logging.getLogger(__name__)

MAX_SURFACE_DIMENSION = 32_768
MAX_SURFACE_PIXELS = 268_435_456
_ALLOWED_FORMATS = frozenset({"JPEG", "PNG", "WEBP"})
_SRGB_PROFILE = ImageCms.createProfile("sRGB")
_PROBE_LEVELS = np.linspace(0, 255, 9, dtype=np.uint8)
_RGB_PROBE_ARR = np.stack(
    np.meshgrid(_PROBE_LEVELS, _PROBE_LEVELS, _PROBE_LEVELS, indexing="ij"), axis=-1
).reshape(27, 27, 3)
_RGB_PROBE_IMG = Image.fromarray(_RGB_PROBE_ARR, mode="RGB")
_GRAY_RAMP_IMG = Image.fromarray(np.arange(256, dtype=np.uint8).reshape(1, 256), mode="L")


def normalize_upload(data: bytes) -> bytes:
    """Validate a JPEG/PNG/WebP upload against surface limits and normalize non-sRGB ICC."""
    Image.MAX_IMAGE_PIXELS = MAX_SURFACE_PIXELS
    try:
        with Image.open(io.BytesIO(data)) as img:
            if (img.format or "") not in _ALLOWED_FORMATS:
                raise ValueError("Expected a valid JPEG, PNG, or WebP image")
            width, height = img.size
            if (
                width <= 0
                or height <= 0
                or width > MAX_SURFACE_DIMENSION
                or height > MAX_SURFACE_DIMENSION
                or width * height > MAX_SURFACE_PIXELS
            ):
                raise ValueError("Expected a valid JPEG, PNG, or WebP image")
            img.load()
            icc = img.info.get("icc_profile")
            if icc:
                converted = _normalize_icc_srgb(img, icc)
                if converted is not None:
                    return converted
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Expected a valid JPEG, PNG, or WebP image") from exc
    return data


def _normalize_icc_srgb(img: Image.Image, icc: bytes) -> bytes | None:
    with contextlib.suppress(Exception):
        src_prof = ImageCms.ImageCmsProfile(io.BytesIO(icc))
        cspace = src_prof.profile.xcolor_space.strip()
        work = (
            img.convert("RGBA" if "transparency" in img.info else "RGB") if img.mode == "P" else img
        )
        if cspace == "RGB" and work.mode in ("RGB", "RGBA"):
            probe_conv = np.asarray(
                ImageCms.profileToProfile(_RGB_PROBE_IMG, src_prof, _SRGB_PROFILE, outputMode="RGB")
            )
            if (
                int(np.max(np.abs(_RGB_PROBE_ARR.astype(np.int16) - probe_conv.astype(np.int16))))
                <= 1
            ):
                return None
            conv = ImageCms.profileToProfile(work, src_prof, _SRGB_PROFILE, outputMode=work.mode)
        elif cspace == "GRAY" and work.mode in ("L", "LA"):
            lut = np.asarray(
                ImageCms.profileToProfile(
                    _GRAY_RAMP_IMG, src_prof, _SRGB_PROFILE, outputMode="RGB"
                ).getchannel(0),
                dtype=np.uint8,
            ).ravel()
            l_chan = work if work.mode == "L" else work.getchannel("L")
            l_arr = np.asarray(l_chan, dtype=np.uint8)
            mapped = lut[l_arr]
            if int(np.max(np.abs(l_arr.astype(np.int16) - mapped.astype(np.int16)))) <= 1:
                return None
            conv = (
                Image.fromarray(mapped, mode="L")
                if work.mode == "L"
                else Image.merge("LA", (Image.fromarray(mapped, mode="L"), work.getchannel("A")))
            )
        else:
            return None
        buf = io.BytesIO()
        conv.save(buf, format="PNG", compress_level=1)
        return buf.getvalue()
    return None


@dataclass(slots=True)
class Engines:
    providers: ProvidersConfig
    default: list[Provider]


def _problem(status: int, detail: str) -> JSONResponse:
    try:
        title = HTTPStatus(status).phrase
    except ValueError:
        title = "Error"
    return JSONResponse(
        status_code=status,
        media_type="application/problem+json",
        content={"status": status, "title": title, "detail": detail},
    )


def create_app(jobs: Jobs, engines: Engines) -> FastAPI:
    app = FastAPI(
        title="Koharu",
        version="0.84.0",
        description="Translate manga page images over HTTP.",
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    @app.get("/docs/", include_in_schema=False)
    async def docs_slash() -> RedirectResponse:
        return RedirectResponse(url="/docs")

    @app.get("/languages")
    async def list_languages() -> dict[str, Any]:
        return {
            "default": ENGLISH.tag,
            "languages": [{"tag": lang.tag, "name": lang.name} for lang in LANGUAGES],
        }

    @app.get("/translators")
    async def list_translators() -> dict[str, Any]:
        return {
            "default": [p.value for p in engines.default],
            "engines": [
                {
                    "provider": p.value,
                    "name": p.display_name,
                    "model": engines.providers.model(p),
                }
                for p in engines.providers.available_providers()
            ],
        }

    @app.post("/translations", status_code=202)
    async def submit(request: Request) -> Response:
        content_type = request.headers.get("content-type", "")
        if "multipart/form-data" not in content_type.lower():
            return _problem(400, "Expected multipart/form-data")
        try:
            form = await request.form()
        except Exception:
            return _problem(400, "Expected multipart/form-data")

        image_bytes: bytes | None = None
        target_language = ENGLISH
        seen_target_language = False
        instructions: str | None = None
        seen_instructions = False
        translators: list[Provider] = []

        try:
            for field_name, value in form.multi_items():
                if field_name == "image" and image_bytes is None:
                    if isinstance(value, UploadFile):
                        image_bytes = await value.read()
                    elif isinstance(value, str):
                        image_bytes = value.encode("utf-8")
                    else:
                        return _problem(400, "Expected multipart/form-data")
                elif field_name == "target_language" and not seen_target_language:
                    seen_target_language = True
                    if not isinstance(value, str):
                        return _problem(400, "Expected multipart/form-data")
                    try:
                        target_language = parse_language(value)
                    except ValueError:
                        return _problem(400, "Unknown target language")
                elif field_name == "instructions" and not seen_instructions:
                    seen_instructions = True
                    if not isinstance(value, str):
                        return _problem(400, "Expected multipart/form-data")
                    instructions = value
                elif field_name == "translator":
                    if not isinstance(value, str):
                        return _problem(400, "Expected multipart/form-data")
                    try:
                        translators.append(parse_provider(value))
                    except ValueError:
                        return _problem(400, f"Unknown translator '{value}'")
                else:
                    return _problem(400, "Unexpected or repeated multipart field")
        finally:
            await form.close()

        if image_bytes is None:
            return _problem(400, "Missing image field")

        for engine in translators:
            try:
                engines.providers.validate(engine)
            except ValueError as exc:
                return _problem(400, str(exc))

        try:
            source = await asyncio.to_thread(normalize_upload, image_bytes)
        except ValueError:
            return _problem(400, "Expected a valid JPEG, PNG, or WebP image")
        except Exception:
            logger.exception("image validation task failed")
            return _problem(500, "Image validation failed")

        translation = jobs.submit(
            JobInput(
                source=source,
                language=target_language,
                instructions=instructions,
                engines=translators if translators else None,
            )
        )
        if translation is None:
            return _problem(503, "Translation worker unavailable")
        return JSONResponse(
            status_code=202,
            content=translation,
            headers={"Location": f"/translations/{translation['id']}"},
        )

    @app.get("/translations/{job_id}")
    async def get_status(job_id: str) -> Response:
        job = jobs.get(job_id)
        if job is None:
            return _problem(404, "Translation job not found")
        return JSONResponse(status_code=200, content=job.snapshot())

    @app.get("/translations/{job_id}/events")
    async def stream_events(job_id: str) -> Response:
        job = jobs.get(job_id)
        if job is None:
            return _problem(404, "Translation job not found")

        async def _generate() -> AsyncIterator[bytes]:
            if jobs.shutdown_event.is_set():
                return
            seen_version = job.version
            snap = job.snapshot()
            yield f"event: snapshot\ndata: {json.dumps(snap, separators=(',', ':'))}\n\n".encode()
            if job.status.terminal_event() is not None:
                return

            while True:
                next_version = await job.wait_for_change(seen_version, jobs.shutdown_event)
                if next_version is None:
                    return
                seen_version = next_version
                snap = job.snapshot()
                terminal = job.status.terminal_event()
                event_name = terminal or "progress"
                yield (
                    f"event: {event_name}\ndata: {json.dumps(snap, separators=(',', ':'))}\n\n"
                ).encode()
                if terminal is not None:
                    return

        return StreamingResponse(
            _generate(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/translations/{job_id}/cancel")
    async def cancel_job(job_id: str) -> Response:
        job = jobs.get(job_id)
        if job is None:
            return _problem(404, "Translation job not found")
        snap = job.cancel()
        if snap is None:
            return _problem(409, "Translation job already finished")
        return JSONResponse(status_code=200, content=snap)

    @app.get("/translations/{job_id}/result")
    async def get_result(job_id: str) -> Response:
        job = jobs.get(job_id)
        if job is None:
            return _problem(404, "Translation job not found")
        if job.result_bytes is None:
            return _problem(409, "Translation job has no completed result")
        return Response(content=job.result_bytes, media_type="image/png")

    def _custom_openapi() -> dict[str, Any]:
        if app.openapi_schema:
            return app.openapi_schema
        schema = FastAPI.openapi(app)
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        components["Upload"] = {
            "type": "object",
            "required": ["image"],
            "properties": {
                "image": {"type": "string", "format": "binary"},
                "target_language": {"type": "string", "nullable": True, "example": "en"},
                "instructions": {"type": "string", "nullable": True},
                "translator": {"type": "array", "items": {"type": "string"}},
            },
        }
        paths = schema.get("paths", {})
        if "/translations" in paths and "post" in paths["/translations"]:
            paths["/translations"]["post"]["requestBody"] = {
                "required": True,
                "content": {
                    "multipart/form-data": {"schema": {"$ref": "#/components/schemas/Upload"}}
                },
            }
        if (
            "/translations/{job_id}/result" in paths
            and "get" in paths["/translations/{job_id}/result"]
        ):
            paths["/translations/{job_id}/result"]["get"]["responses"]["200"] = {
                "description": "Translated image",
                "content": {"image/png": {"schema": {"type": "string", "format": "binary"}}},
            }
        app.openapi_schema = schema
        return schema

    app.openapi = _custom_openapi  # type: ignore[method-assign]
    return app
