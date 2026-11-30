"""Bridge the synchronous, slow agent to a streamed NDJSON response.

The agent runs in a worker thread and reports progress through `on_event`; events are
moved onto the event loop with call_soon_threadsafe and written one JSON object per line.
A gate (semaphore + wait list) keeps the GPU to N concurrent questions (default 1): later
requests wait in FIFO order and receive {"type": "queued", "position": n} lines while they
wait; when the wait list is full the endpoint answers 429 instead.

The semaphore is released by the worker thread when the agent actually finishes, not
when the client goes away, so a disconnected client never lets a second run onto the GPU.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import logging
import os
from typing import AsyncIterator, Callable

from paperqa.contracts import AgentConfig, AgentResult
from paperqa.redact import redact

log = logging.getLogger("paperqa.api")

MAX_CONCURRENT = int(os.environ.get("ASK_MAX_CONCURRENT", "1"))
MAX_QUEUE = int(os.environ.get("ASK_MAX_QUEUE", "4"))
QUEUE_PING_S = float(os.environ.get("ASK_QUEUE_PING_S", "10"))

AgentRun = Callable[..., AgentResult]


def load_agent() -> AgentRun:
    """Imported lazily: the agent pulls in retrieval models, and tests substitute a fake."""
    return importlib.import_module("paperqa.agent").run


class Gate:
    def __init__(self, concurrency: int = MAX_CONCURRENT, max_queue: int = MAX_QUEUE):
        self.sem = asyncio.Semaphore(concurrency)
        self.max_queue = max_queue
        self.waiting: list[object] = []
        self.active = 0

    def full(self) -> bool:
        return self.sem.locked() and len(self.waiting) >= self.max_queue

    def position(self, ticket: object) -> int:
        try:
            return self.waiting.index(ticket) + 1
        except ValueError:
            return 0

    def release(self) -> None:
        self.active -= 1
        self.sem.release()


def line(ev: dict) -> bytes:
    return (json.dumps(ev, default=str, ensure_ascii=False) + "\n").encode("utf-8")


_DONE = object()


async def stream(question: str, config: AgentConfig, gate: Gate, run: AgentRun) -> AsyncIterator[bytes]:
    loop = asyncio.get_running_loop()
    ticket = object()
    gate.waiting.append(ticket)
    acquire: asyncio.Future | None = None
    acquired = started = False
    try:
        # --- wait for the GPU, telling the client where it is in line ---
        if gate.sem.locked():
            acquire = asyncio.ensure_future(gate.sem.acquire())
            yield line({"type": "queued", "position": gate.position(ticket)})
            while not acquire.done():
                await asyncio.wait({acquire}, timeout=QUEUE_PING_S)
                if not acquire.done():
                    yield line({"type": "queued", "position": gate.position(ticket)})
        else:
            await gate.sem.acquire()  # free: returns immediately
        acquired = True
        gate.waiting.remove(ticket)

        # --- run the agent in a thread, forwarding its events ---
        q: asyncio.Queue = asyncio.Queue()

        def put(item) -> None:
            try:
                loop.call_soon_threadsafe(q.put_nowait, item)
            except RuntimeError:  # loop closed (server shutting down)
                pass

        def on_event(ev: dict) -> None:
            if isinstance(ev, dict):
                put(ev)

        def work() -> None:
            try:
                put((_DONE, run(question, config=config, on_event=on_event), None))
            except BaseException as e:  # noqa: BLE001 - reported to the client as an error event
                put((_DONE, None, e))
            finally:
                try:
                    loop.call_soon_threadsafe(gate.release)
                except RuntimeError:
                    pass

        gate.active += 1
        started = True
        loop.run_in_executor(None, work)

        result_event = None
        error_sent = False
        while True:
            item = await q.get()
            if isinstance(item, tuple) and item and item[0] is _DONE:
                _, res, exc = item
                break
            if item.get("type") == "result":  # sent last, after the agent has returned
                result_event = item
                continue
            if item.get("type") == "error":
                error_sent = True
            yield line(item)

        if exc is not None:
            log.error("agent failed", exc_info=exc)
            if not error_sent:
                yield line({"type": "error", "message": redact(str(exc)) or type(exc).__name__})
        elif res is not None and hasattr(res, "to_dict"):
            yield line({"type": "result", "result": res.to_dict()})
        elif result_event is not None:
            yield line(result_event)
        elif isinstance(res, dict):
            yield line({"type": "result", "result": res})
        else:
            yield line({"type": "error", "message": "agent returned no result"})
    finally:
        if ticket in gate.waiting:
            gate.waiting.remove(ticket)
        if not started:
            if acquired or (acquire is not None and acquire.done() and not acquire.cancelled()):
                gate.sem.release()  # got the GPU but never used it
            elif acquire is not None:
                acquire.cancel()
