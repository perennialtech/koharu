"""In-memory job state, stage progress tracking, SSE subscriptions, and 1-hour retention."""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from koharu.pipeline.orchestrator import (
    ALL_STAGES,
    FailureCode,
    Stage,
    StageProgress,
    StageStatus,
)
from koharu.pipeline.translator import LanguageInfo, Provider

RESULT_RETENTION_S = 60.0 * 60.0


class Status(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    def terminal_event(self) -> str | None:
        return self.value if self in (Status.COMPLETED, Status.FAILED, Status.CANCELLED) else None


@dataclass(slots=True)
class JobInput:
    source: bytes
    language: LanguageInfo
    instructions: str | None = None
    engines: list[Provider] | None = None


@dataclass(frozen=True, slots=True)
class Failure:
    code: FailureCode
    stage: Stage | None = None

    @classmethod
    def processing(cls, stage: Stage | None = None) -> Failure:
        return cls(code=FailureCode.PROCESSING_FAILED, stage=stage)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "stage": self.stage.value if self.stage is not None else None,
        }


def _millis(seconds: float) -> int:
    return int(max(0.0, seconds) * 1000.0)


@dataclass(slots=True)
class Job:
    id: str
    input: JobInput | None
    status: Status = Status.QUEUED
    stages: list[StageProgress] = field(
        default_factory=lambda: [
            StageProgress(stage=s, status=StageStatus.PENDING) for s in ALL_STAGES
        ]
    )
    error: Failure | None = None
    result_url: str | None = None
    result_bytes: bytes | None = None
    submitted: float = field(default_factory=time.monotonic)
    started: float | None = None
    finished: float | None = None
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    _version: int = 0
    _waiters: list[asyncio.Event] = field(default_factory=list)

    @property
    def version(self) -> int:
        return self._version

    def _notify(self) -> None:
        self._version += 1
        for ev in self._waiters:
            ev.set()

    def snapshot(self) -> dict[str, Any]:
        now = self.finished if self.finished is not None else time.monotonic()
        queue_ms = _millis((self.started if self.started is not None else now) - self.submitted)
        elapsed_ms = _millis(now - self.started) if self.started is not None else None
        completed = sum(
            1 for s in self.stages if s.status in (StageStatus.COMPLETED, StageStatus.SKIPPED)
        )
        return {
            "id": self.id,
            "status": self.status.value,
            "completed": completed,
            "total": len(self.stages),
            "stages": [s.to_dict() for s in self.stages],
            "queue_ms": queue_ms,
            "elapsed_ms": elapsed_ms,
            "error": self.error.to_dict() if self.error is not None else None,
            "result_url": self.result_url,
        }

    def expired(self) -> bool:
        return (
            self.finished is not None and (time.monotonic() - self.finished) >= RESULT_RETENTION_S
        )

    def _mark_finished(self) -> None:
        self.finished = time.monotonic()
        for stage in self.stages:
            if stage.status in (StageStatus.LOADING, StageStatus.RUNNING):
                stage.status = StageStatus.CANCELLED

    def start(self) -> JobInput | None:
        if self.input is None:
            return None
        inp = self.input
        self.input = None
        self.started = time.monotonic()
        self.status = Status.RUNNING
        self._notify()
        return inp

    def cancel(self) -> dict[str, Any] | None:
        if self.status == Status.QUEUED:
            self.input = None
            self.stop.set()
            self.status = Status.CANCELLED
            self._mark_finished()
            self._notify()
            return self.snapshot()
        if self.status == Status.RUNNING:
            self.status = Status.CANCELLING
            self.stop.set()
            self._notify()
            return self.snapshot()
        if self.status in (Status.CANCELLING, Status.CANCELLED):
            return self.snapshot()
        return None

    def progress(self, update: StageProgress) -> None:
        if self.status != Status.RUNNING:
            return
        for idx, existing in enumerate(self.stages):
            if existing.stage == update.stage:
                self.stages[idx] = update
                break
        self._notify()

    def finish(self, *, png: bytes | None = None, failure: Failure | None = None) -> None:
        self._mark_finished()
        if self.status == Status.CANCELLING:
            self.status = Status.CANCELLED
        elif failure is not None:
            if failure.stage is not None:
                for st in self.stages:
                    if st.stage == failure.stage:
                        st.status = StageStatus.FAILED
                        break
            self.error = failure
            self.status = Status.FAILED
        elif png is not None:
            self.result_bytes = png
            self.result_url = f"/translations/{self.id}/result"
            self.status = Status.COMPLETED
        else:
            self.status = Status.CANCELLED
        self._notify()

    async def wait_for_change(self, seen_version: int, shutdown: asyncio.Event) -> int | None:
        if shutdown.is_set():
            return None
        if self._version != seen_version:
            return self._version
        ev = asyncio.Event()
        self._waiters.append(ev)
        try:
            await ev.wait()
            return None if shutdown.is_set() else self._version
        finally:
            if ev in self._waiters:
                self._waiters.remove(ev)


class Jobs:
    """In-memory job registry with 1-hour result retention and shutdown coordination."""

    def __init__(self) -> None:
        self._entries: dict[str, Job] = {}
        self.queue: asyncio.Queue[Job | None] = asyncio.Queue()
        self.shutdown_event = asyncio.Event()
        self._cleanup_task: asyncio.Task[None] | None = None

    def start_cleanup(self) -> None:
        if self._cleanup_task is None:
            self._cleanup_task = asyncio.create_task(self._cleanup_loop())

    async def _cleanup_loop(self) -> None:
        try:
            while not self.shutdown_event.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(self.shutdown_event.wait(), timeout=60.0)
                for jid in [jid for jid, job in self._entries.items() if job.expired()]:
                    self._entries.pop(jid, None)
        except asyncio.CancelledError:
            return

    def shutdown(self) -> None:
        if self.shutdown_event.is_set():
            return
        self.shutdown_event.set()
        for job in list(self._entries.values()):
            job.cancel()
            job._notify()
        self.queue.put_nowait(None)
        if self._cleanup_task is not None:
            self._cleanup_task.cancel()

    def submit(self, inp: JobInput) -> dict[str, Any] | None:
        if self.shutdown_event.is_set():
            return None
        jid = str(uuid.uuid4())
        job = Job(id=jid, input=inp)
        self._entries[jid] = job
        self.queue.put_nowait(job)
        return job.snapshot()

    def get(self, job_id: str) -> Job | None:
        try:
            normalized = str(uuid.UUID(job_id))
        except ValueError:
            return None
        job = self._entries.get(normalized)
        return None if (job is None or job.expired()) else job
