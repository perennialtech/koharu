"""Gradio web interface for Koharu."""

from __future__ import annotations

import argparse
import html
import os
import queue
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

from koharu_ui.client import TERMINAL_STATUSES, KoharuClient, KoharuError

BATCH_CONCURRENCY = 4
STAGE_LABELS = {"ocr": "OCR"}
DEFAULT_LANGUAGES = {"default": "en-US", "languages": [{"tag": "en-US", "name": "English"}]}

APP_CSS = """
:root.dark, body.dark { color-scheme: dark; }
.gradio-container {
    width: 100% !important;
    max-width: none !important;
    margin: 0 auto !important;
    padding: 14px 20px !important;
    box-sizing: border-box !important;
}
.gradio-container .main {
    width: 100% !important;
    max-width: none !important;
    margin: 0 !important;
}
.koharu-rail { gap: 10px !important; }
.koharu-title h2 { margin: 0 !important; font-size: 1.35rem !important; letter-spacing: -0.01em; }
.koharu-pages { height: 176px !important; overflow: hidden !important; }
.koharu-pages .file-preview-holder {
    scrollbar-width: thin;
    scrollbar-color: var(--border-color-primary) transparent;
}
.koharu-pages td.download, .koharu-pages a[download] { display: none !important; }
.koharu-pages td.filename { width: 100% !important; max-width: none !important; }
.koharu-alert {
    padding: 8px 10px;
    border-radius: 8px;
    border: 1px solid var(--error-border-color);
    background: var(--error-background-fill);
    font-size: 0.875rem;
}
.koharu-stage { gap: 8px !important; }
.koharu-viewer {
    height: clamp(360px, calc(100dvh - 264px), 1280px) !important;
    background: transparent !important;
    border: 1px solid var(--border-color-primary) !important;
    box-shadow: none !important;
}
.koharu-viewer:has(.empty) { border-style: dashed !important; }
.koharu-viewer .wrap, .koharu-viewer .image-container, .koharu-viewer .image-frame {
    height: 100% !important;
    max-height: 100% !important;
    background: transparent !important;
}
.koharu-viewer img {
    height: 100% !important;
    width: 100% !important;
    object-fit: contain !important;
}
.koharu-exports {
    min-height: 36px;
    align-items: center !important;
    justify-content: flex-end !important;
    gap: 8px !important;
}
.koharu-view-toggle {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    margin-right: auto !important;
    padding: 0 !important;
    overflow: visible !important;
}
.koharu-view-toggle .wrap {
    display: inline-flex !important;
    flex-wrap: nowrap !important;
    gap: 2px !important;
    padding: 3px !important;
    border-radius: 8px !important;
    background: var(--background-fill-secondary) !important;
    border: 1px solid var(--border-color-primary) !important;
}
.koharu-view-toggle label {
    display: inline-flex !important;
    align-items: center !important;
    padding: 5px 12px !important;
    border: none !important;
    border-radius: 6px !important;
    background: transparent !important;
    box-shadow: none !important;
    font-size: 0.85rem !important;
    line-height: 1.2 !important;
    white-space: nowrap !important;
    margin: 0 !important;
}
.koharu-view-toggle label.selected {
    background: var(--button-secondary-background-fill) !important;
    color: var(--body-text-color) !important;
    font-weight: 600 !important;
}
.koharu-view-toggle input[type="radio"] { display: none !important; }
.koharu-view-toggle span { margin: 0 !important; }
.koharu-download { flex: 0 0 auto !important; width: auto !important; min-width: 0 !important; }
.koharu-strip {
    height: 108px !important;
    background: transparent !important;
    border: 1px solid var(--border-color-primary) !important;
    box-shadow: none !important;
}
.koharu-strip .grid-wrap {
    padding: 6px !important;
    scrollbar-width: thin;
    scrollbar-color: var(--border-color-primary) transparent;
}
.koharu-strip .grid-container {
    grid-template-columns: repeat(auto-fill, minmax(112px, 144px)) !important;
}
.koharu-strip .thumbnail-item { height: 82px !important; aspect-ratio: auto !important; }
.k-panel {
    border: 1px solid var(--border-color-primary);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 0.84rem;
    line-height: 1.35;
}
.k-summary {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
}
.k-summary-main { font-weight: 600; color: var(--body-text-color); white-space: nowrap; }
.k-summary-meta {
    color: var(--body-text-color-subdued);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.k-page-name {
    font-size: 0.78rem;
    color: var(--body-text-color-subdued);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    margin-bottom: 6px;
}
.k-stages {
    display: flex;
    flex-direction: column;
    gap: 4px;
    border-top: 1px solid var(--border-color-primary);
    padding-top: 7px;
}
.k-stage-row { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 8px; }
.k-stage-name {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    white-space: nowrap;
    color: var(--body-text-color);
}
.k-stage-model {
    color: var(--body-text-color-subdued);
    font-size: 0.76rem;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    text-align: right;
}
.k-stage-time {
    font-variant-numeric: tabular-nums;
    color: var(--body-text-color-subdued);
    white-space: nowrap;
    text-align: right;
    min-width: 52px;
}
.k-dot { width: 7px; height: 7px; border-radius: 999px; display: inline-block; flex-shrink: 0; }
.k-dot-completed { background: #22c55e; }
.k-dot-running, .k-dot-loading { background: #f97316; }
.k-dot-failed { background: #ef4444; }
.k-dot-cancelled { background: #a1a1aa; }
.k-dot-skipped, .k-dot-pending { background: #52525b; }
.k-error {
    margin-top: 6px;
    color: var(--error-text-color, #f87171);
    font-size: 0.8rem;
    word-break: break-word;
}
"""


@dataclass
class PageRecord:
    source: str
    name: str
    output: str | None = None
    state: str = "Ready"
    detail: str = ""
    job: dict[str, Any] | None = None


class SessionState:
    """Per-session viewer state, page records, and active server job IDs."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.job_ids: set[str] = set()
        self.cancel_event = threading.Event()
        self.records: list[PageRecord] = []
        self.selected_index = 0
        self.view_mode = "Translated"

    # Gradio clones gr.State(SessionState) once per session via copy.deepcopy;
    # return a clean instance because threading primitives cannot be deep-copied.
    def __deepcopy__(self, _memo: dict[int, Any]) -> SessionState:
        return SessionState()

    def reset_upload(self, records: list[PageRecord]) -> None:
        with self.lock:
            self.records = records
            self.selected_index = 0
            self.view_mode = "Translated"

    def start_run(self, records: list[PageRecord]) -> int:
        with self.lock:
            self.job_ids.clear()
            self.cancel_event.clear()
            self.records = records
            self.selected_index = max(0, min(self.selected_index, len(records) - 1))
            self.view_mode = "Translated"
            return self.selected_index

    def active_index(self, count: int) -> int:
        return max(0, min(self.selected_index, count - 1))

    def request_cancel(self) -> list[str]:
        with self.lock:
            self.cancel_event.set()
            return list(self.job_ids)


def _format_duration(ms: int | None) -> str:
    if ms is None:
        return "—"
    return f"{ms} ms" if ms < 1000 else f"{ms / 1000:.2f} s"


def _engine_label(engine: dict[str, Any]) -> str:
    return f"{engine['name']} ({engine['model']})" if engine.get("model") else str(engine["name"])


def _default_order_info(translators: dict[str, Any] | None) -> str:
    if not translators:
        return "Leave empty to use the server default."
    by_provider = {engine["provider"]: engine for engine in translators.get("engines", [])}
    names = [
        _engine_label(by_provider[p]) if p in by_provider else p
        for p in translators.get("default", [])
    ]
    return f"Default: {' -> '.join(names)}" if names else "Leave empty to use the server default."


def render_message_html(title: str, detail: str | None = None, *, is_error: bool = False) -> str:
    detail_html = ""
    if detail:
        cls = "k-error" if is_error else "k-page-name"
        detail_html = f'<div class="{cls}">{html.escape(detail)}</div>'
    return (
        '<div class="k-panel">'
        f'<div class="k-summary"><span class="k-summary-main">{html.escape(title)}</span></div>'
        f"{detail_html}</div>"
    )


def render_status_html(
    records: list[PageRecord], selected_index: int, *, cancelled: bool = False
) -> str:
    if not records:
        return ""
    idx = max(0, min(selected_index, len(records) - 1))
    item = records[idx]
    job = item.job
    is_batch = len(records) >= 2

    if is_batch:
        done = sum(1 for r in records if r.state == "Completed")
        failed = sum(1 for r in records if r.state == "Failed")
        skipped = sum(1 for r in records if r.state == "Cancelled")
        running = len(records) - done - failed - skipped
        parts = [f"{done}/{len(records)} completed"]
        if running:
            parts.append(f"{running} running")
        if failed:
            parts.append(f"{failed} failed")
        if cancelled or skipped:
            parts.append(f"{skipped} cancelled")
        header_main = " · ".join(parts)
    else:
        header_main = job["status"].capitalize() if job else item.state

    status_label = job["status"].capitalize() if job else item.state
    meta_parts: list[str] = []
    if job:
        if job["status"] in {"queued", "running", "cancelling"}:
            meta_parts.append(f"{job.get('completed', 0)}/{job.get('total', 0)}")
        if job.get("elapsed_ms") is not None:
            meta_parts.append(_format_duration(job["elapsed_ms"]))
        if job.get("queue_ms", 0) > 0:
            meta_parts.append(f"queued {_format_duration(job['queue_ms'])}")

    chunks = [
        '<div class="k-panel">',
        '<div class="k-summary">'
        f'<span class="k-summary-main">{html.escape(header_main)}</span>'
        f'<span class="k-summary-meta">{html.escape(" · ".join(meta_parts))}</span>'
        "</div>",
    ]
    if is_batch:
        page_status = item.detail or status_label if job is None else status_label
        cls = "k-error" if (job is None and item.state == "Failed") else "k-page-name"
        chunks.append(
            f'<div class="{cls}" title="{html.escape(item.name)}">'
            f"{html.escape(item.name)} · {html.escape(page_status)}</div>"
        )
    elif job is None and item.detail:
        cls = "k-error" if item.state == "Failed" else "k-page-name"
        chunks.append(f'<div class="{cls}">{html.escape(item.detail)}</div>')

    stages = (job or {}).get("stages") or []
    if stages:
        chunks.append('<div class="k-stages">')
        for entry in stages:
            stage_key = str(entry["stage"])
            stage = html.escape(STAGE_LABELS.get(stage_key, stage_key.capitalize()))
            status = str(entry["status"])
            if entry.get("elapsed_ms") is not None:
                right_text = _format_duration(entry["elapsed_ms"])
            elif status in {"skipped", "running", "loading", "failed", "cancelled"}:
                right_text = status.capitalize()
            else:
                right_text = "—"
            model = html.escape(entry.get("model") or "")
            chunks.append(
                '<div class="k-stage-row">'
                f'<span class="k-stage-name"><span class="k-dot k-dot-{html.escape(status)}">'
                f"</span>{stage}</span>"
                f'<span class="k-stage-model" title="{model}">{model}</span>'
                f'<span class="k-stage-time">{html.escape(right_text)}</span>'
                "</div>"
            )
        chunks.append("</div>")

    error = (job or {}).get("error")
    if isinstance(error, dict):
        stage_key = error.get("stage")
        stage_suffix = (
            f" in {STAGE_LABELS.get(stage_key, str(stage_key).capitalize())}" if stage_key else ""
        )
        chunks.append(
            f'<div class="k-error">{html.escape(str(error["code"]) + stage_suffix)}</div>'
        )
    chunks.append("</div>")
    return "".join(chunks)


def _output_root() -> Path:
    base = Path(os.environ.get("GRADIO_TEMP_DIR") or (Path(tempfile.gettempdir()) / "gradio"))
    root = base / "koharu-ui"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _output_names(paths: list[Path]) -> list[str]:
    if len(paths) == 1:
        return [f"{paths[0].stem or 'page'}_translated.png"]
    used: set[str] = set()
    names: list[str] = []
    for path in paths:
        stem = path.stem or "page"
        candidate = f"{stem}.png"
        index = 2
        while candidate.lower() in used:
            candidate = f"{stem}_{index}.png"
            index += 1
        used.add(candidate.lower())
        names.append(candidate)
    return names


def _gallery_items(records: list[PageRecord]) -> list[tuple[str, str]]:
    return [
        (item.output or item.source, f"{idx + 1} · {item.name}") for idx, item in enumerate(records)
    ]


def _download_button(item: PageRecord, *, is_batch: bool) -> Any:
    if not item.output:
        return gr.DownloadButton(value=None, visible=False)
    return gr.DownloadButton(
        label=f"Download {item.name}" if is_batch else "Download PNG",
        value=item.output,
        visible=True,
        interactive=True,
    )


def _server_metadata(client: KoharuClient) -> dict[str, Any]:
    try:
        languages, translators, error = client.list_languages(), client.list_translators(), None
    except KoharuError as exc:
        languages, translators, error = DEFAULT_LANGUAGES, None, str(exc)
    return {
        "default_lang": languages["default"],
        "lang_choices": [
            (f"{lang['name']} ({lang['tag']})", lang["tag"]) for lang in languages["languages"]
        ],
        "engine_choices": (
            [(_engine_label(e), e["provider"]) for e in translators.get("engines", [])]
            if translators
            else []
        ),
        "order_info": _default_order_info(translators),
        "alert": f"Server unavailable ({error})" if error else "",
        "note": (
            f"Server `{client.base_url}` unavailable: {error}"
            if error
            else f"Connected to `{client.base_url}`"
        ),
    }


def _run_frame(
    *,
    viewer: Any = None,
    view_mode: Any = None,
    gallery: Any = None,
    download_png: Any = None,
    download_zip: Any = None,
    status: Any = None,
    running: bool = False,
) -> tuple[Any, ...]:
    return (
        gr.update() if viewer is None else viewer,
        gr.update() if view_mode is None else view_mode,
        gr.update() if gallery is None else gallery,
        gr.update() if download_png is None else download_png,
        gr.update() if download_zip is None else download_zip,
        gr.update() if status is None else status,
        gr.Button(visible=not running, interactive=not running),
        gr.Button(visible=running),
    )


def build_app(client: KoharuClient) -> gr.Blocks:
    """Create the Gradio Blocks application bound to `client`."""

    initial = _server_metadata(client)
    last_lang_choices = initial["lang_choices"]

    def refresh_server(current_language: str | None, current_engines: list[str] | None):
        nonlocal last_lang_choices
        meta = _server_metadata(client)
        valid_tags = {tag for _, tag in meta["lang_choices"]}
        selected_lang = current_language if current_language in valid_tags else meta["default_lang"]
        valid_engines = {provider for _, provider in meta["engine_choices"]}
        selected_engines = [p for p in (current_engines or []) if p in valid_engines]
        if meta["lang_choices"] == last_lang_choices and selected_lang == current_language:
            lang_update: Any = gr.update()
        else:
            last_lang_choices = meta["lang_choices"]
            lang_update = gr.Dropdown(choices=meta["lang_choices"], value=selected_lang)
        return (
            gr.Markdown(value=meta["alert"], visible=bool(meta["alert"])),
            lang_update,
            gr.Dropdown(
                choices=meta["engine_choices"],
                value=selected_engines,
                info=meta["order_info"],
            ),
            meta["note"],
        )

    def preview_upload(file_paths: list[str] | None, session: SessionState):
        hidden_dl = gr.DownloadButton(value=None, visible=False)
        if not file_paths:
            session.reset_upload([])
            return (
                None,
                gr.Radio(value="Translated", visible=False),
                gr.Gallery(value=[], visible=False),
                hidden_dl,
                hidden_dl,
                gr.HTML(value="", visible=False),
            )
        records = [PageRecord(source=item, name=Path(item).name) for item in file_paths]
        session.reset_upload(records)
        gallery = (
            gr.Gallery(value=_gallery_items(records), visible=True, selected_index=0)
            if len(records) >= 2
            else gr.Gallery(value=[], visible=False)
        )
        return (
            file_paths[0],
            gr.Radio(value="Translated", visible=False),
            gallery,
            hidden_dl,
            hidden_dl,
            gr.HTML(value="", visible=False),
        )

    def translate_pages(
        file_paths: list[str] | None,
        target_language: str,
        translators: list[str],
        instructions: str,
        session: SessionState,
    ) -> Iterator[tuple[Any, ...]]:
        hidden_dl = gr.DownloadButton(value=None, visible=False)
        if not file_paths:
            yield (
                None,
                gr.Radio(value="Translated", visible=False),
                gr.Gallery(value=[], visible=False),
                hidden_dl,
                hidden_dl,
                gr.HTML(value=render_message_html("Drop one or more pages first"), visible=True),
                gr.Button(visible=True, interactive=True),
                gr.Button(visible=False),
            )
            return

        paths = [Path(item) for item in file_paths]
        names = _output_names(paths)
        is_batch = len(paths) >= 2
        output_dir = Path(tempfile.mkdtemp(prefix="run-", dir=_output_root()))
        records = [
            PageRecord(source=str(p), name=names[i], state="Queued") for i, p in enumerate(paths)
        ]
        sel_idx = session.start_run(records)

        yield _run_frame(
            viewer=records[sel_idx].source,
            view_mode=gr.Radio(value="Translated", visible=False),
            gallery=gr.Gallery(value=_gallery_items(records) if is_batch else [], visible=is_batch),
            download_png=hidden_dl,
            download_zip=hidden_dl,
            status=gr.HTML(value=render_status_html(records, sel_idx), visible=True),
            running=True,
        )

        events: queue.SimpleQueue[tuple[Any, ...]] = queue.SimpleQueue()

        def run_one(index: int) -> None:
            job_id: str | None = None
            try:
                if session.cancel_event.is_set():
                    events.put(("done", index, "Cancelled", "", None, None))
                    return
                src = paths[index]
                job = client.submit(
                    src.read_bytes(),
                    src.name,
                    target_language=target_language,
                    instructions=instructions,
                    translators=translators or None,
                )
                job_id = str(job["id"])
                with session.lock:
                    session.job_ids.add(job_id)
                events.put(("progress", index, job))
                if session.cancel_event.is_set():
                    client.cancel(job_id)

                final_job = job
                for update in client.stream_events(job_id):
                    final_job = update
                    status = final_job.get("status")
                    if session.cancel_event.is_set() and status not in TERMINAL_STATUSES:
                        client.cancel(job_id)
                    if status not in TERMINAL_STATUSES:
                        events.put(("progress", index, final_job))

                status = final_job.get("status")
                if status == "completed":
                    out_path = output_dir / names[index]
                    out_path.write_bytes(client.download_result(job_id))
                    events.put(("done", index, "Completed", "", str(out_path), final_job))
                elif status == "cancelled":
                    events.put(("done", index, "Cancelled", "", None, final_job))
                else:
                    error = final_job.get("error")
                    detail = error["code"] if isinstance(error, dict) else str(status)
                    events.put(("done", index, "Failed", detail, None, final_job))
            except Exception as exc:
                events.put(("done", index, "Failed", str(exc), None, None))
            finally:
                if job_id is not None:
                    with session.lock:
                        session.job_ids.discard(job_id)

        remaining = len(paths)
        with ThreadPoolExecutor(max_workers=min(BATCH_CONCURRENCY, len(paths))) as pool:
            for idx in range(len(paths)):
                pool.submit(run_one, idx)

            while remaining > 0:
                event = events.get()
                if event[0] == "progress":
                    _, index, job = event
                    with session.lock:
                        records[index].job = job
                        sel_idx = session.active_index(len(records))
                        panel_html = (
                            render_status_html(
                                records, sel_idx, cancelled=session.cancel_event.is_set()
                            )
                            if index == sel_idx
                            else None
                        )
                    if panel_html is not None:
                        yield _run_frame(
                            status=gr.HTML(value=panel_html, visible=True), running=True
                        )
                    continue

                remaining -= 1
                _, index, state, detail, out_path, final_job = event
                with session.lock:
                    records[index] = PageRecord(
                        source=str(paths[index]),
                        name=names[index],
                        output=out_path,
                        state=state,
                        detail=detail,
                        job=final_job,
                    )
                    sel_idx = session.active_index(len(records))
                    mode = session.view_mode
                    active = records[sel_idx]
                    gallery_snapshot = _gallery_items(records) if is_batch else None
                    panel_html = render_status_html(
                        records, sel_idx, cancelled=session.cancel_event.is_set()
                    )

                if is_batch:
                    viewer_update = (
                        active.output
                        if (index == sel_idx and out_path is not None and mode != "Original")
                        else None
                    )
                    yield _run_frame(
                        viewer=viewer_update,
                        view_mode=gr.Radio(visible=bool(active.output)),
                        gallery=gr.Gallery(value=gallery_snapshot, visible=True),
                        download_png=_download_button(active, is_batch=True),
                        download_zip=hidden_dl,
                        status=gr.HTML(value=panel_html, visible=True),
                        running=True,
                    )

        with session.lock:
            completed = [item for item in records if item.output is not None]
            sel_idx = session.active_index(len(records))
            mode = session.view_mode
            active = records[sel_idx]
            gallery_snapshot = _gallery_items(records) if is_batch else []
            panel_html = render_status_html(
                records, sel_idx, cancelled=session.cancel_event.is_set()
            )

        zip_btn: Any = hidden_dl
        if len(completed) >= 2:
            zip_path = output_dir / "koharu_translated.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
                for item in completed:
                    assert item.output is not None
                    archive.write(item.output, arcname=item.name)
            zip_btn = gr.DownloadButton(
                label=f"Download ZIP ({len(completed)} pages)",
                value=str(zip_path),
                visible=True,
                interactive=True,
            )

        final_viewer = active.source if (mode == "Original" or not active.output) else active.output
        yield _run_frame(
            viewer=final_viewer,
            view_mode=gr.Radio(value=mode, visible=bool(active.output)),
            gallery=gr.Gallery(value=gallery_snapshot, visible=is_batch),
            download_png=_download_button(active, is_batch=is_batch),
            download_zip=zip_btn,
            status=gr.HTML(value=panel_html, visible=True),
            running=False,
        )

    def toggle_view(mode: str, session: SessionState):
        with session.lock:
            session.view_mode = mode
            if not session.records:
                return gr.update()
            item = session.records[session.active_index(len(session.records))]
        return item.source if (mode == "Original" or not item.output) else item.output

    def select_page(mode: str, session: SessionState, evt: gr.SelectData):
        with session.lock:
            if not session.records or evt.index < 0 or evt.index >= len(session.records):
                return gr.update(), gr.update(), gr.update(), gr.update()
            session.selected_index = evt.index
            records = list(session.records)
            cancelled = session.cancel_event.is_set()
        item = records[evt.index]
        has_output = bool(item.output)
        has_run = any(r.job is not None or r.state != "Ready" for r in records)
        return (
            item.source if (mode == "Original" or not has_output) else item.output,
            gr.Radio(visible=has_output),
            _download_button(item, is_batch=len(records) >= 2),
            gr.HTML(value=render_status_html(records, evt.index, cancelled=cancelled), visible=True)
            if has_run
            else gr.update(),
        )

    def cancel_session(session: SessionState):
        job_ids = session.request_cancel()
        if not job_ids:
            return gr.HTML(value=render_message_html("No active job to cancel"), visible=True)
        cancelled = 0
        for job_id in job_ids:
            try:
                if client.cancel(job_id) is not None:
                    cancelled += 1
            except KoharuError:
                pass
        msg = "Cancelling…" if cancelled else "Active jobs already finished"
        return gr.HTML(value=render_message_html(msg), visible=True)

    with gr.Blocks(title="Koharu", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
        session_state = gr.State(SessionState)

        gr.Markdown("## Koharu", elem_classes=["koharu-title"])
        server_alert = gr.Markdown(
            value=initial["alert"],
            visible=bool(initial["alert"]),
            elem_classes=["koharu-alert"],
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=0, min_width=320, elem_classes=["koharu-rail"]):
                pages_input = gr.File(
                    label="Pages",
                    file_count="multiple",
                    file_types=["image"],
                    type="filepath",
                    allow_reordering=True,
                    height=176,
                    elem_classes=["koharu-pages"],
                )
                target_language = gr.Dropdown(
                    label="Target language",
                    choices=last_lang_choices,
                    value=initial["default_lang"],
                    filterable=True,
                )
                translate_btn = gr.Button("Translate", variant="primary")
                cancel_btn = gr.Button("Cancel", variant="stop", visible=False)

                with gr.Accordion("Settings", open=False):
                    translators = gr.Dropdown(
                        label="Translation engines",
                        info=initial["order_info"],
                        choices=initial["engine_choices"],
                        value=[],
                        multiselect=True,
                        filterable=True,
                    )
                    instructions = gr.Textbox(
                        label="Custom instructions",
                        placeholder="Optional guidance for LLM engines.",
                        lines=2,
                    )
                    server_note = gr.Markdown(initial["note"])
                    refresh_btn = gr.Button("Refresh server", size="sm")

                status_html = gr.HTML(value="", visible=False, container=False, padding=False)

            with gr.Column(scale=1, min_width=480, elem_classes=["koharu-stage"]):
                viewer = gr.Image(
                    label="Preview",
                    show_label=False,
                    type="filepath",
                    format="png",
                    interactive=False,
                    buttons=["fullscreen"],
                    elem_classes=["koharu-viewer"],
                )
                with gr.Row(elem_classes=["koharu-exports"]):
                    view_mode = gr.Radio(
                        choices=["Translated", "Original"],
                        value="Translated",
                        show_label=False,
                        container=False,
                        visible=False,
                        scale=0,
                        elem_classes=["koharu-view-toggle"],
                    )
                    download_zip = gr.DownloadButton(
                        "Download ZIP",
                        visible=False,
                        size="sm",
                        scale=0,
                        elem_classes=["koharu-download"],
                    )
                    download_png = gr.DownloadButton(
                        "Download PNG",
                        visible=False,
                        size="sm",
                        scale=0,
                        elem_classes=["koharu-download"],
                    )
                page_gallery = gr.Gallery(
                    show_label=False,
                    format="png",
                    visible=False,
                    columns=6,
                    rows=1,
                    object_fit="contain",
                    height=108,
                    allow_preview=False,
                    buttons=[],
                    elem_classes=["koharu-strip"],
                )

        refresh_outputs = [server_alert, target_language, translators, server_note]
        refresh_btn.click(
            refresh_server,
            inputs=[target_language, translators],
            outputs=refresh_outputs,
            queue=False,
        )
        demo.load(
            refresh_server,
            inputs=[target_language, translators],
            outputs=refresh_outputs,
            queue=False,
        )
        pages_input.change(
            preview_upload,
            inputs=[pages_input, session_state],
            outputs=[viewer, view_mode, page_gallery, download_png, download_zip, status_html],
            queue=False,
        )
        translate_btn.click(
            translate_pages,
            inputs=[pages_input, target_language, translators, instructions, session_state],
            outputs=[
                viewer,
                view_mode,
                page_gallery,
                download_png,
                download_zip,
                status_html,
                translate_btn,
                cancel_btn,
            ],
        )
        view_mode.change(
            toggle_view, inputs=[view_mode, session_state], outputs=[viewer], queue=False
        )
        page_gallery.select(
            select_page,
            inputs=[view_mode, session_state],
            outputs=[viewer, view_mode, download_png, status_html],
            queue=False,
        )
        cancel_btn.click(cancel_session, inputs=[session_state], outputs=[status_html], queue=False)

    return demo


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="koharu-ui",
        description="Gradio web UI for the Koharu manga translation server.",
    )
    parser.add_argument(
        "--server-url",
        default=os.environ.get("KOHARU_URL", "http://127.0.0.1:8080"),
        help="Base URL of koharu-server (env: KOHARU_URL, default: http://127.0.0.1:8080).",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("KOHARU_UI_HOST", "127.0.0.1"),
        help="Host interface to bind (env: KOHARU_UI_HOST, default: 127.0.0.1).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("KOHARU_UI_PORT", "7860")),
        help="Port to listen on (env: KOHARU_UI_PORT, default: 7860).",
    )
    parser.add_argument(
        "--root-path",
        default=os.environ.get("KOHARU_UI_ROOT_PATH") or None,
        help="Reverse-proxy mount path (env: KOHARU_UI_ROOT_PATH).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    with KoharuClient(args.server_url) as client:
        demo = build_app(client)
        demo.queue(default_concurrency_limit=8).launch(
            server_name=args.host,
            server_port=args.port,
            root_path=args.root_path,
            allowed_paths=[str(_output_root())],
            footer_links=[],
            css=APP_CSS,
        )


if __name__ == "__main__":
    main()
