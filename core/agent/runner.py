"""One background worker for agent runs, with the existing JobEvent contract.

Why not the OCR `JobRunner`
    That runner owns three lanes whose holds are tied to AutoPilot and the OCR
    run: pausing auto-pilot must not stall a translation, and closing a folder
    must not have to reason about a provider request in flight. A single
    background worker also matches what the agent is -- one run per draft,
    sequential batches -- without another lane in the detector's pool.

What it reuses
    `core.jobs.runner.JobContext` and `JobEvent`, unchanged. A job therefore
    sees cancellation through `ctx.cancelled()` exactly as the detectors do,
    and the controller's drain sees the same fields it already handles.

Delivery
    `on_event` is called on the worker thread (or on the submitting thread for
    "queued") and must only enqueue. The agent controller does exactly that,
    mirroring `ProjectController`.
"""
from __future__ import annotations

import itertools
import logging
import threading
import traceback
from collections.abc import Callable
from queue import Empty, SimpleQueue

from core.jobs.runner import Job, JobContext, JobEvent

logger = logging.getLogger(__name__)

_TERMINAL = ("finished", "failed", "cancelled")


def _first_line(exc: BaseException) -> str:
    try:
        lines = str(exc).strip().splitlines()
    except Exception:                                   # noqa: BLE001
        lines = []
    return lines[0] if lines else type(exc).__name__


class AgentRunner:
    """A bounded, cancellable, one-at-a-time runner for `AgentJob`s."""

    def __init__(self, on_event: Callable[[JobEvent], None]):
        self._on_event = on_event
        self._queue: SimpleQueue = SimpleQueue()
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._contexts: dict[int, JobContext] = {}
        self._closed = False
        self._thread = threading.Thread(target=self._work, name="agent-worker", daemon=True)
        self._thread.start()

    # --- surface -----------------------------------------------------------

    def submit(self, job: Job) -> int:
        with self._lock:
            if self._closed:
                raise RuntimeError("the agent runner has been shut down")
            job_id = next(self._ids)
            ctx = JobContext(job.key, job.kind, job.file, on_event=self._deliver, job_id=job_id)
            self._contexts[job_id] = ctx
        # A competing run for the same draft is cancelled: a late response must
        # never be applied to a draft a newer run is building.
        self.cancel(job.key, except_id=job_id)
        self._on_event(JobEvent("queued", job.key, job.kind, job.file, job_id=job_id))
        self._queue.put((job_id, job))
        return job_id

    def cancel(self, key: str, *, except_id: int | None = None) -> None:
        with self._lock:
            for job_id, ctx in list(self._contexts.items()):
                if ctx.key == key and job_id != except_id:
                    ctx.cancel_event.set()

    def cancel_all(self) -> None:
        with self._lock:
            for ctx in self._contexts.values():
                ctx.cancel_event.set()

    def shutdown(self, timeout: float = 10.0) -> bool:
        with self._lock:
            if self._closed:
                return not self._thread.is_alive()
            self._closed = True
            for ctx in self._contexts.values():
                ctx.cancel_event.set()
        self._queue.put(None)
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def running(self) -> bool:
        with self._lock:
            return bool(self._contexts)

    # --- worker ------------------------------------------------------------

    def _deliver(self, event: JobEvent) -> None:
        try:
            self._on_event(event)
        except Exception:                               # noqa: BLE001 - a listener must not kill the worker
            logger.exception("agent event listener raised for %s", event.type)

    def _work(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                return
            job_id, job = item
            with self._lock:
                ctx = self._contexts.get(job_id)
                closed = self._closed
            if ctx is None:
                continue
            if closed:
                self._finish(job_id, ctx, "cancelled", result=None)
                continue
            ctx._send(JobEvent("started", ctx.key, ctx.kind, ctx.file, job_id=job_id))
            try:
                result = job.run(ctx)
            except BaseException as exc:                 # noqa: BLE001 - reported as a failed run
                logger.exception("agent job %s failed", ctx.key)
                self._finish(job_id, ctx, "failed", result=None,
                             error="".join(traceback.format_exception(exc)))
                continue
            cancelled = bool(getattr(ctx, "_saw_cancel", lambda: False)())
            self._finish(job_id, ctx, "cancelled" if cancelled else "finished", result=result)

    def _finish(self, job_id: int, ctx: JobContext, event_type: str, *, result,
                error: str = "") -> None:
        with self._lock:
            self._contexts.pop(job_id, None)
        event = JobEvent(event_type, ctx.key, ctx.kind, ctx.file, job_id=job_id,
                         result=result, error=error)
        # The context owns the "no events after the terminal one" rule; using
        # its final send keeps that rule in one place.
        ctx._send(event, final=True)