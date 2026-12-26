"""HTTP/SSE/OpenAPI API, ICC normalization, CLI, PyO3 renderer, and job runner tests."""

from __future__ import annotations

import asyncio
import io
import json
import struct
import zlib

import httpx
import numpy as np
import pytest
from koharu._render import PageRenderer
from PIL import Image, ImageCms

from koharu.pipeline.orchestrator import Stage, StageProgress, StageStatus
from koharu.pipeline.translator import ENGLISH, LANGUAGES, Provider, ProvidersConfig
from koharu.server.app import Engines, create_app, normalize_upload
from koharu.server.cli import build_configs, build_parser, run_jobs
from koharu.server.jobs import Failure, Job, JobInput, Jobs, Status


def _make_png(w: int = 2, h: int = 2, color: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color).save(buf, format="PNG")
    return buf.getvalue()


def _engines() -> Engines:
    return Engines(providers=ProvidersConfig(), default=[Provider.GOOGLE_WEB])


@pytest.mark.asyncio
async def test_api_lifecycle_sse_cancel_and_openapi() -> None:
    jobs = Jobs()
    app = create_app(jobs, _engines())
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Languages & translators & OpenAPI
        langs = (await client.get("/languages")).json()
        assert langs["default"] == "en-US"
        assert len(langs["languages"]) == len(LANGUAGES)
        assert any(i["tag"] == "ja-JP" and i["name"] == "Japanese" for i in langs["languages"])

        trs = (await client.get("/translators")).json()
        assert trs["default"] == ["google-web"]
        providers = [e["provider"] for e in trs["engines"]]
        assert "google-web" in providers and "deeplx" not in providers

        spec = (await client.get("/openapi.json")).json()
        assert "/languages" in spec["paths"]
        assert spec["components"]["schemas"]["Upload"]["properties"]["image"]["format"] == "binary"
        assert (await client.get("/docs")).status_code == 200
        assert (await client.post("/translate")).status_code == 404

        # Invalid upload & removed fields rejected
        bad = await client.post(
            "/translations", files={"image": ("bad.png", b"not an image", "image/png")}
        )
        assert bad.status_code == 400
        assert bad.headers["content-type"] == "application/problem+json"

        for removed in ("decensor", "translate"):
            r = await client.post(
                "/translations",
                files={"image": ("p.png", _make_png(), "image/png")},
                data={removed: "true"},
            )
            assert r.status_code == 400

        # Submit valid job
        png = _make_png()
        resp = await client.post(
            "/translations",
            files={"image": ("page.png", png, "image/png")},
            data={"target_language": "ja", "instructions": "Keep names"},
        )
        assert resp.status_code == 202
        body = resp.json()
        jid = body["id"]
        assert resp.headers["location"] == f"/translations/{jid}"
        assert body["status"] == "queued"
        assert (await client.get(f"/translations/{jid}/result")).status_code == 409

        job = await jobs.queue.get()
        assert job is not None
        inp = job.start()
        assert inp is not None
        assert inp.language.tag == "ja-JP"
        assert inp.instructions == "Keep names"
        assert inp.source == png

        job.progress(
            StageProgress(
                stage=Stage.DETECTION, status=StageStatus.COMPLETED, model="detector", elapsed_ms=30
            )
        )
        st = (await client.get(f"/translations/{jid}")).json()
        assert st["status"] == "running"
        assert st["completed"] == 1
        assert st["stages"][0]["elapsed_ms"] == 30

        job.finish(png=png)
        st2 = (await client.get(f"/translations/{jid}")).json()
        assert st2["status"] == "completed"
        assert st2["result_url"] == f"/translations/{jid}/result"

        res = await client.get(f"/translations/{jid}/result")
        assert res.status_code == 200
        assert res.headers["content-type"] == "image/png"
        assert res.content == png

        # Terminal SSE yields one snapshot event and closes.
        events: list[str] = []
        async with client.stream("GET", f"/translations/{jid}/events") as s:
            async for line in s.aiter_lines():
                if line:
                    events.append(line)
        assert events[0] == "event: snapshot"
        assert '"status":"completed"' in events[1]
        assert len(events) == 2

        # Cancel queued job independently.
        q_resp = await client.post("/translations", files={"image": ("q.png", png, "image/png")})
        q_id = q_resp.json()["id"]
        c_resp = await client.post(f"/translations/{q_id}/cancel")
        assert c_resp.status_code == 200
        assert c_resp.json()["status"] == "cancelled"

        # Failure marks running stage as cancelled & sets error code.
        f_resp = await client.post("/translations", files={"image": ("f.png", png, "image/png")})
        f_id = f_resp.json()["id"]
        _ = await jobs.queue.get()
        f_job = await jobs.queue.get()
        assert f_job is not None
        f_job.start()
        f_job.progress(
            StageProgress(stage=Stage.DETECTION, status=StageStatus.LOADING, model="det")
        )
        f_job.finish(failure=Failure.processing())
        fst = (await client.get(f"/translations/{f_id}")).json()
        assert fst["status"] == "failed"
        assert fst["error"]["code"] == "processing_failed"
        assert fst["stages"][0]["status"] == "cancelled"


def test_normalize_upload_rejects_oversized_headers_and_converts_icc() -> None:
    # Forge a 65535x65535 PNG header without allocating pixels.
    base = bytearray(_make_png(2, 2))
    base[16:20] = struct.pack(">I", 65535)
    base[20:24] = struct.pack(">I", 65535)
    crc = zlib.crc32(base[12:29]) & 0xFFFFFFFF
    base[29:33] = struct.pack(">I", crc)
    with pytest.raises(ValueError):
        normalize_upload(bytes(base))

    # Reject non-image and unsupported format (GIF).
    with pytest.raises(ValueError):
        normalize_upload(b"not an image")
    gif_buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(gif_buf, format="GIF")
    with pytest.raises(ValueError):
        normalize_upload(gif_buf.getvalue())

    # sRGB ICC profile keeps original bytes untouched.
    srgb_prof = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = io.BytesIO()
    Image.new("RGB", (2, 2), (10, 200, 20)).save(buf, format="PNG", icc_profile=srgb_prof)
    srgb_bytes = buf.getvalue()
    assert normalize_upload(srgb_bytes) == srgb_bytes

    # Non-sRGB RGBA ICC profile converts pixels to sRGB while preserving alpha.
    p3_bytes = bytearray(srgb_prof)
    # Swap rXYZ and gXYZ tag entries in the ICC tag table to create a valid non-sRGB RGB profile.
    tag_count = struct.unpack_from(">I", p3_bytes, 128)[0]
    tags = {}
    for i in range(tag_count):
        off = 132 + i * 12
        sig = bytes(p3_bytes[off : off + 4])
        tags[sig] = (off, bytes(p3_bytes[off + 4 : off + 12]))
    if b"rXYZ" in tags and b"gXYZ" in tags:
        r_off, r_val = tags[b"rXYZ"]
        g_off, g_val = tags[b"gXYZ"]
        p3_bytes[r_off + 4 : r_off + 12] = g_val
        p3_bytes[g_off + 4 : g_off + 12] = r_val
        rgba_buf = io.BytesIO()
        Image.new("RGBA", (2, 2), (220, 30, 40, 123)).save(
            rgba_buf, format="PNG", icc_profile=bytes(p3_bytes)
        )
        converted = normalize_upload(rgba_buf.getvalue())
        assert converted != rgba_buf.getvalue()
        out_im = Image.open(io.BytesIO(converted))
        assert out_im.mode == "RGBA"
        px = out_im.getpixel((0, 0))
        assert px[3] == 123
        assert px[1] > 180 and px[0] < 80


def test_cli_arguments_and_configs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KOHARU_ACCEPT_DINOV3_LICENSE", raising=False)
    monkeypatch.delenv("KOHARU_TRANSLATORS", raising=False)
    parser = build_parser()
    args = parser.parse_args([])
    pipe, _ = build_configs(args)
    assert pipe.engines == [Provider.GOOGLE_WEB, Provider.MICROSOFT_EDGE]
    assert pipe.accept_dinov3_license is False

    args2 = parser.parse_args(
        [
            "--accept-dinov3-license",
            "--translator",
            "microsoft-edge,deeplx",
            "--translator",
            "openai-compatible",
            "--deeplx-base-url",
            "http://deeplx:1188",
            "--openai-compatible-base-url",
            "http://llm:8000/v1",
            "--openai-compatible-model",
            "qwen/qwen3:32b",
        ]
    )
    pipe2, _ = build_configs(args2)
    assert pipe2.accept_dinov3_license is True
    assert pipe2.engines == [Provider.MICROSOFT_EDGE, Provider.DEEPLX, Provider.OPENAI_COMPATIBLE]

    with pytest.raises(ValueError):
        build_configs(parser.parse_args(["--translator", "deeplx"]))


@pytest.mark.asyncio
async def test_run_jobs_handles_failure_concurrency_and_cancellation() -> None:
    async def process(job: Job, inp: JobInput) -> bytes | None:
        if inp.instructions == "fail":
            raise RuntimeError("boom")
        if inp.instructions == "hold":
            await job.stop.wait()
            return None
        return b"png"

    jobs = Jobs()
    idle_calls = 0

    def on_idle() -> None:
        nonlocal idle_calls
        idle_calls += 1

    runner = asyncio.create_task(run_jobs(jobs, process, concurrency=2, on_idle=on_idle))
    try:
        fail_id = jobs.submit(JobInput(source=b"p", language=ENGLISH, instructions="fail"))["id"]  # type: ignore[index]
        hold_id = jobs.submit(JobInput(source=b"p", language=ENGLISH, instructions="hold"))["id"]  # type: ignore[index]
        fast_id = jobs.submit(JobInput(source=b"p", language=ENGLISH))["id"]  # type: ignore[index]

        for jid in (fail_id, fast_id):
            job = jobs.get(jid)
            assert job is not None
            for _ in range(50):
                if job.status.terminal_event() is not None:
                    break
                await asyncio.sleep(0.01)
        assert jobs.get(fail_id).status == Status.FAILED  # type: ignore[union-attr]
        assert jobs.get(fast_id).status == Status.COMPLETED  # type: ignore[union-attr]
        assert jobs.get(fast_id).result_bytes == b"png"  # type: ignore[union-attr]

        held = jobs.get(hold_id)
        assert held is not None
        held.cancel()
        for _ in range(50):
            if held.status.terminal_event() is not None:
                break
            await asyncio.sleep(0.01)
        assert held.status == Status.CANCELLED
        assert idle_calls >= 1
    finally:
        jobs.shutdown()
        await asyncio.wait_for(runner, timeout=5.0)


def test_pyo3_page_renderer_deterministic_png() -> None:
    rgb = np.full((120, 160, 3), 255, dtype=np.uint8).tobytes()
    scene_json = json.dumps(
        {
            "width": 160,
            "height": 120,
            "panels": [{"points": [[0, 0], [160, 0], [160, 120], [0, 120]]}],
            "bubbles": [{"id": 0, "points": [[15, 15], [145, 15], [145, 105], [15, 105]]}],
            "texts": [
                {
                    "points": [[30, 30], [130, 30], [130, 90], [30, 90]],
                    "bubble_id": 0,
                    "source": "こんにちは",
                    "translation": "Hello world!",
                    "target_language": "en-US",
                    "direction": "horizontal",
                    "typography": {
                        "size": 20.0,
                        "color": [0, 0, 0, 255],
                        "stroke_color": None,
                        "stroke_width": None,
                        "writing_mode": "horizontal",
                    },
                }
            ],
        }
    )
    renderer = PageRenderer()
    png1 = renderer.render_page(rgb, False, scene_json)
    png2 = renderer.render_page(rgb, False, scene_json)
    assert png1 == png2
    im = Image.open(io.BytesIO(png1)).convert("RGB")
    assert im.size == (160, 120)
    assert min(im.get_flattened_data()) < (128, 128, 128)
