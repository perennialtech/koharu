"""HTTP and SSE client for the Koharu translation server."""

from __future__ import annotations

import itertools
import json
import mimetypes
from collections.abc import Iterator, Sequence
from typing import Any

import httpx

TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


class KoharuError(RuntimeError):
    """Error returned by or raised while contacting koharu-server."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


def _error_from_response(response: httpx.Response) -> KoharuError:
    detail: str | None = None
    try:
        body = response.json()
        if isinstance(body, dict):
            detail = body.get("detail") or body.get("title")
    except ValueError:
        pass
    detail = detail or response.text.strip() or f"HTTP {response.status_code}"
    return KoharuError(str(detail), status_code=response.status_code)


def _guess_content_type(filename: str) -> str:
    guessed, _ = mimetypes.guess_type(filename)
    if guessed in {"image/jpeg", "image/png", "image/webp"}:
        return guessed
    return "application/octet-stream"


class KoharuClient:
    """Thin synchronous client for koharu-server's HTTP and SSE endpoints."""

    def __init__(
        self,
        base_url: str,
        *,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout),
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> KoharuClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _request(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        try:
            response = self._http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise KoharuError(f"Could not reach Koharu server at {self.base_url}: {exc}") from exc
        if response.is_error:
            raise _error_from_response(response)
        return response

    def list_translators(self) -> dict[str, Any]:
        return self._request("GET", "/translators").json()

    def list_languages(self) -> dict[str, Any]:
        return self._request("GET", "/languages").json()

    def submit(
        self,
        image: bytes,
        filename: str,
        *,
        content_type: str | None = None,
        target_language: str | None = None,
        instructions: str | None = None,
        translators: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        fields: dict[str, Any] = {}
        if target_language:
            fields["target_language"] = target_language
        if instructions and instructions.strip():
            fields["instructions"] = instructions.strip()
        if translators:
            selected = [provider for provider in translators if provider]
            if selected:
                fields["translator"] = selected
        files = [("image", (filename, image, content_type or _guess_content_type(filename)))]
        return self._request("POST", "/translations", data=fields, files=files).json()

    def get_status(self, job_id: str) -> dict[str, Any]:
        return self._request("GET", f"/translations/{job_id}").json()

    def stream_events(self, job_id: str) -> Iterator[dict[str, Any]]:
        stream_timeout = httpx.Timeout(
            connect=min(10.0, self._timeout),
            read=None,
            write=self._timeout,
            pool=self._timeout,
        )
        last_job: dict[str, Any] | None = None
        try:
            with self._http.stream(
                "GET",
                f"/translations/{job_id}/events",
                headers={"Accept": "text/event-stream"},
                timeout=stream_timeout,
            ) as response:
                if response.is_error:
                    response.read()
                    raise _error_from_response(response)
                data_lines: list[str] = []
                for line in itertools.chain(response.iter_lines(), [""]):
                    if line == "":
                        if data_lines:
                            last_job = json.loads("\n".join(data_lines))
                            data_lines.clear()
                            yield last_job
                            if last_job.get("status") in TERMINAL_STATUSES:
                                return
                    elif line.startswith("data:"):
                        data_lines.append(line[5:].lstrip(" "))
        except httpx.HTTPError as exc:
            raise KoharuError(f"Lost connection to Koharu server: {exc}") from exc

        # If the stream ended before a terminal event (for example, proxy timeout),
        # check the job status once so callers see the final state.
        final_job = self.get_status(job_id)
        if last_job is None or final_job != last_job:
            yield final_job

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        try:
            return self._request("POST", f"/translations/{job_id}/cancel").json()
        except KoharuError as exc:
            if exc.status_code in {404, 409}:
                return None
            raise

    def download_result(self, job_id: str) -> bytes:
        return self._request("GET", f"/translations/{job_id}/result").content
