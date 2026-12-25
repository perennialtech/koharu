from __future__ import annotations

import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
from gradio_client import Client, handle_file
from test_client import make_png

from koharu_ui.app import build_app
from koharu_ui.client import KoharuClient


class _MockKoharuServer:
    """Real loopback HTTP/SSE stub implementing the koharu-server contract."""

    def __init__(self, result_png: bytes, *, block_events: threading.Event | None = None) -> None:
        self.result_png = result_png
        self.block_events = block_events
        self.event_started = threading.Event()
        self.submissions: list[bytes] = []
        self.cancelled_ids: list[str] = []
        self._counter = 0
        self._lock = threading.Lock()
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args) -> None:  # noqa: A002
                return

            def _send_json(self, code: int, payload: dict) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/translators":
                    self._send_json(
                        200,
                        {
                            "default": ["google-web"],
                            "engines": [
                                {
                                    "provider": "google-web",
                                    "name": "Google Translate (web)",
                                    "model": None,
                                }
                            ],
                        },
                    )
                    return
                if self.path == "/languages":
                    self._send_json(
                        200,
                        {
                            "default": "en-US",
                            "languages": [
                                {"tag": "en-US", "name": "English"},
                                {"tag": "ja-JP", "name": "Japanese"},
                            ],
                        },
                    )
                    return
                if self.path.startswith("/translations/") and self.path.endswith("/events"):
                    job_id = self.path.split("/")[2]
                    server_ref.event_started.set()
                    cancelled = False
                    if server_ref.block_events is not None:
                        server_ref.block_events.wait(timeout=5.0)
                        cancelled = job_id in server_ref.cancelled_ids
                    payload = {
                        "id": job_id,
                        "status": "cancelled" if cancelled else "completed",
                        "completed": 0 if cancelled else 4,
                        "total": 4,
                        "stages": (
                            []
                            if cancelled
                            else [
                                {
                                    "stage": "detection",
                                    "status": "completed",
                                    "model": "koharu-layout-3",
                                    "elapsed_ms": 15,
                                },
                                {
                                    "stage": "translation",
                                    "status": "completed",
                                    "model": "google-web",
                                    "elapsed_ms": 20,
                                },
                            ]
                        ),
                        "queue_ms": 1,
                        "elapsed_ms": 36,
                        "error": None,
                        "result_url": None if cancelled else f"/translations/{job_id}/result",
                    }
                    event_name = "cancelled" if cancelled else "completed"
                    body = f"event: {event_name}\ndata: {json.dumps(payload)}\n\n".encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if self.path.startswith("/translations/") and self.path.endswith("/result"):
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(server_ref.result_png)))
                    self.end_headers()
                    self.wfile.write(server_ref.result_png)
                    return
                self._send_json(404, {"status": 404, "title": "Not Found", "detail": "missing"})

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length else b""
                if self.path == "/translations":
                    with server_ref._lock:
                        server_ref._counter += 1
                        job_id = f"00000000-0000-4000-8000-{server_ref._counter:012d}"
                        server_ref.submissions.append(body)
                    self._send_json(
                        202,
                        {
                            "id": job_id,
                            "status": "queued",
                            "completed": 0,
                            "total": 4,
                            "stages": [],
                            "queue_ms": 0,
                            "elapsed_ms": None,
                            "error": None,
                            "result_url": None,
                        },
                    )
                    return
                if self.path.startswith("/translations/") and self.path.endswith("/cancel"):
                    job_id = self.path.split("/")[2]
                    server_ref.cancelled_ids.append(job_id)
                    if server_ref.block_events is not None:
                        server_ref.block_events.set()
                    self._send_json(
                        200,
                        {
                            "id": job_id,
                            "status": "cancelled",
                            "completed": 0,
                            "total": 4,
                            "stages": [],
                            "queue_ms": 0,
                            "elapsed_ms": 0,
                            "error": None,
                            "result_url": None,
                        },
                    )
                    return
                self._send_json(404, {"status": 404, "title": "Not Found", "detail": "missing"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockKoharuServer:
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


def test_gradio_single_and_batch_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio-tmp"))
    result_png = make_png(4, 4)
    page_a = tmp_path / "01.png"
    page_b = tmp_path / "02.png"
    page_a.write_bytes(make_png(2, 2))
    page_b.write_bytes(make_png(3, 3))

    with _MockKoharuServer(result_png) as backend, KoharuClient(backend.base_url) as client:
        demo = build_app(client)
        _, local_url, _ = demo.queue().launch(
            server_name="127.0.0.1",
            server_port=None,
            prevent_thread_lock=True,
            quiet=True,
            allowed_paths=[str(tmp_path / "gradio-tmp" / "koharu-ui")],
        )
        try:
            response = httpx.get(local_url, timeout=10.0)
            assert response.status_code == 200
            assert "Koharu" in response.text

            gr_client = Client(local_url, verbose=False)

            # Single-page flow through the unified translate endpoint.
            viewer_out, view_mode_out, _gallery_out, download_out, zip_out, status_md = (
                gr_client.predict(
                    file_paths=[handle_file(str(page_a))],
                    target_language="ja-JP",
                    translators=["google-web"],
                    instructions="Keep names",
                    api_name="/translate_pages",
                )
            )
            assert viewer_out is not None
            assert (
                view_mode_out["value"] if isinstance(view_mode_out, dict) else view_mode_out
            ) == "Translated"
            download_path = (
                download_out["value"] if isinstance(download_out, dict) else download_out
            )
            assert Path(download_path).read_bytes() == result_png
            assert not (zip_out.get("visible") if isinstance(zip_out, dict) else zip_out)
            status_val = status_md["value"] if isinstance(status_md, dict) else status_md
            assert "Completed" in status_val
            assert "Detection" in status_val
            assert "15 ms" in status_val

            # Toggle between Original and Translated views without re-running translation.
            orig_out = gr_client.predict(mode="Original", api_name="/toggle_view")
            trans_out = gr_client.predict(mode="Translated", api_name="/toggle_view")
            assert Path(orig_out).read_bytes() == page_a.read_bytes()
            assert Path(trans_out).read_bytes() == result_png

            # Multi-page flow produces ordered gallery + single PNG + lossless ZIP download.
            (
                batch_viewer,
                _batch_mode,
                gallery_out,
                batch_png_out,
                batch_zip_out,
                batch_md,
            ) = gr_client.predict(
                file_paths=[handle_file(str(page_a)), handle_file(str(page_b))],
                target_language="en-US",
                translators=[],
                instructions="",
                api_name="/translate_pages",
            )
            assert batch_viewer is not None
            gallery_val = gallery_out["value"] if isinstance(gallery_out, dict) else gallery_out
            assert len(gallery_val) == 2
            batch_status_val = batch_md["value"] if isinstance(batch_md, dict) else batch_md
            assert "2/2 completed" in batch_status_val
            png_path = batch_png_out["value"] if isinstance(batch_png_out, dict) else batch_png_out
            assert Path(png_path).read_bytes() == result_png
            zip_path = batch_zip_out["value"] if isinstance(batch_zip_out, dict) else batch_zip_out
            with zipfile.ZipFile(zip_path) as archive:
                assert archive.namelist() == ["01.png", "02.png"]
                assert archive.read("01.png") == result_png
                assert archive.read("02.png") == result_png
        finally:
            demo.close()


def test_gradio_cancel_requests_backend_cancellation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio-tmp"))
    page = tmp_path / "01.png"
    page.write_bytes(make_png(2, 2))
    gate = threading.Event()

    with (
        _MockKoharuServer(make_png(4, 4), block_events=gate) as backend,
        KoharuClient(backend.base_url) as client,
    ):
        demo = build_app(client)
        _, local_url, _ = demo.queue().launch(
            server_name="127.0.0.1",
            server_port=None,
            prevent_thread_lock=True,
            quiet=True,
            allowed_paths=[str(tmp_path / "gradio-tmp" / "koharu-ui")],
        )
        try:
            gr_client = Client(local_url, verbose=False)
            job = gr_client.submit(
                file_paths=[handle_file(str(page))],
                target_language="en-US",
                translators=[],
                instructions="",
                api_name="/translate_pages",
            )
            assert backend.event_started.wait(timeout=5.0)
            cancel_msg = gr_client.predict(api_name="/cancel_session")
            cancel_val = cancel_msg["value"] if isinstance(cancel_msg, dict) else cancel_msg
            assert "Cancelling" in cancel_val
            outputs = job.result(timeout=10.0)
            final_status = outputs[5]["value"] if isinstance(outputs[5], dict) else outputs[5]
            assert "Cancelled" in final_status
            assert len(backend.cancelled_ids) == 1
        finally:
            gate.set()
            demo.close()
