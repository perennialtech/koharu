from __future__ import annotations

import json
import struct
import zlib

import httpx
import pytest

from koharu_ui.client import KoharuClient, KoharuError


def make_png(width: int = 2, height: int = 2) -> bytes:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + ctype
            + data
            + struct.pack(">I", zlib.crc32(ctype + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"".join(b"\x00" + b"\xff\xff\xff" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def test_list_translators_and_languages():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/translators":
            return httpx.Response(
                200,
                json={
                    "default": ["openai-compatible", "google-web"],
                    "engines": [
                        {
                            "provider": "openai-compatible",
                            "name": "OpenAI-compatible",
                            "model": "google/gemma-4-26b-a4b-it",
                        },
                        {
                            "provider": "google-web",
                            "name": "Google Translate (web)",
                            "model": None,
                        },
                    ],
                },
            )
        if request.url.path == "/languages":
            return httpx.Response(
                200,
                json={
                    "default": "en-US",
                    "languages": [
                        {"tag": "en-US", "name": "English"},
                        {"tag": "ja-JP", "name": "Japanese"},
                    ],
                },
            )
        return httpx.Response(404)

    with KoharuClient("http://koharu.test", transport=httpx.MockTransport(handler)) as client:
        translators = client.list_translators()
        assert translators["default"] == ["openai-compatible", "google-web"]
        assert translators["engines"][0]["model"] == "google/gemma-4-26b-a4b-it"

        languages = client.list_languages()
        assert languages["default"] == "en-US"
        assert [(lang["tag"], lang["name"]) for lang in languages["languages"]] == [
            ("en-US", "English"),
            ("ja-JP", "Japanese"),
        ]


def test_submit_streams_sse_and_downloads_png():
    sample_png = make_png()
    captured: dict[str, bytes] = {}
    job_id = "00000000-0000-4000-8000-000000000001"

    def job_payload(status: str, completed: int, *, result_url: str | None = None) -> dict:
        return {
            "id": job_id,
            "status": status,
            "completed": completed,
            "total": 4,
            "stages": [
                {
                    "stage": "detection",
                    "status": "completed" if completed >= 1 else "pending",
                    "model": "koharu-layout-3" if completed >= 1 else None,
                    "elapsed_ms": 42 if completed >= 1 else None,
                }
            ],
            "queue_ms": 5,
            "elapsed_ms": 250 if status == "completed" else 42,
            "error": None,
            "result_url": result_url,
        }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST" and request.url.path == "/translations":
            captured["body"] = request.read()
            return httpx.Response(202, json=job_payload("queued", 0))
        if request.method == "GET" and request.url.path == f"/translations/{job_id}/events":
            completed_payload = job_payload(
                "completed", 4, result_url=f"/translations/{job_id}/result"
            )
            sse = (
                ": keepalive\n\n"
                f"event: snapshot\ndata: {json.dumps(job_payload('queued', 0))}\n\n"
                f"event: progress\ndata: {json.dumps(job_payload('running', 1))}\n\n"
                f"event: completed\ndata: {json.dumps(completed_payload)}\n\n"
            )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=sse.encode(),
            )
        if request.method == "GET" and request.url.path == f"/translations/{job_id}/result":
            return httpx.Response(200, headers={"Content-Type": "image/png"}, content=sample_png)
        return httpx.Response(404)

    with KoharuClient("http://koharu.test", transport=httpx.MockTransport(handler)) as client:
        queued = client.submit(
            sample_png,
            "page01.png",
            target_language="ja-JP",
            instructions="Keep honorifics",
            translators=["openai-compatible", "google-web"],
        )
        assert queued["id"] == job_id
        body = captured["body"]
        assert b'name="target_language"\r\n\r\nja-JP' in body
        assert b'name="instructions"\r\n\r\nKeep honorifics' in body
        assert body.count(b'name="translator"') == 2
        assert body.index(b"openai-compatible") < body.index(b"google-web")

        events = list(client.stream_events(job_id))
        assert [event["status"] for event in events] == ["queued", "running", "completed"]
        assert client.download_result(job_id) == sample_png


def test_problem_json_errors_and_cancel_conflict():
    job_id = "00000000-0000-4000-8000-000000000002"

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/translations":
            return httpx.Response(
                400,
                headers={"Content-Type": "application/problem+json"},
                json={
                    "status": 400,
                    "title": "Bad Request",
                    "detail": "Expected a valid JPEG, PNG, or WebP image",
                },
            )
        if request.url.path == f"/translations/{job_id}/cancel":
            return httpx.Response(
                409,
                headers={"Content-Type": "application/problem+json"},
                json={
                    "status": 409,
                    "title": "Conflict",
                    "detail": "Translation job already finished",
                },
            )
        return httpx.Response(404)

    with KoharuClient("http://koharu.test", transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(KoharuError, match="Expected a valid JPEG, PNG, or WebP image") as exc:
            client.submit(b"not-an-image", "broken.bin")
        assert exc.value.status_code == 400
        assert client.cancel(job_id) is None
