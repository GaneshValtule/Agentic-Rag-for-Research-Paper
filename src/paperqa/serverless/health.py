"""GET /health for the serverless backend.

It doubles as the Lambda Web Adapter readiness probe, so it is fast and side-effect free: it never
loads the bundle and never waits on the LLM server or DynamoDB. Those two are checked in a
background task (at most every HEALTH_REFRESH_S seconds) and the last known result is reported.
It always answers 200 (a 5xx would stall the adapter's readiness check while the LLM is down);
`status` carries the state: "ok" | "starting" | "degraded".

Public output is deliberately minimal (no hosts, latencies or exception text):
    {"status", "bundle_loaded", "index_version", "llm_ok", "storage_ok"}
Details go to the log, redacted.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import httpx

log = logging.getLogger(__name__)

TIMEOUT_S = float(os.environ.get("HEALTH_TIMEOUT_S", "3"))
REFRESH_S = float(os.environ.get("HEALTH_REFRESH_S", "60"))

_state: dict = {"llm_ok": None, "storage_ok": None, "checked_at": None}
_task: asyncio.Task | None = None


def _storage_check() -> bool:
    from paperqa.serverless import storage
    from paperqa.serverless.util import safe_error

    try:
        return storage.ping()
    except Exception as e:  # noqa: BLE001
        log.warning("health: storage not reachable: %s", safe_error(e))
        return False


async def _llm_check() -> bool:
    from paperqa.api import health as shared

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT_S, transport=shared.transport) as client:
            r = await shared.check_ollama(client)
    except Exception as e:  # noqa: BLE001 - e.g. a non-JSON reply
        log.warning("health: llm check failed: %s", type(e).__name__)
        return False
    if not r.get("ok"):
        log.warning("health: llm not reachable")
        return False
    return bool(r.get("models_ready"))


async def refresh() -> dict:
    """Run the dependency checks now and store the result."""
    s_ok, l_ok = await asyncio.gather(asyncio.to_thread(_storage_check), _llm_check())
    _state.update(llm_ok=l_ok, storage_ok=s_ok, checked_at=time.monotonic())
    return dict(_state)


def _kick() -> None:
    global _task
    if _task is not None and not _task.done():
        return
    at = _state["checked_at"]
    if at is None or time.monotonic() - at >= REFRESH_S:
        _task = asyncio.get_running_loop().create_task(refresh())


def reset() -> None:
    global _task
    _state.update(llm_ok=None, storage_ok=None, checked_at=None)
    _task = None


async def run_checks() -> tuple[bool, dict]:
    from paperqa.serverless.bundle import loaded

    _kick()  # background; this request does not wait for it
    b = loaded()
    llm_ok, storage_ok = _state["llm_ok"], _state["storage_ok"]
    if b is not None and llm_ok and storage_ok:
        status = "ok"
    elif llm_ok is False or storage_ok is False:
        status = "degraded"
    else:
        status = "starting"
    version = (b.corpus_version or b.manifest.get("created_at")) if b is not None else (
        os.environ.get("INDEX_VERSION") or None)
    return True, {"status": status, "bundle_loaded": b is not None, "index_version": version,
                  "llm_ok": bool(llm_ok), "storage_ok": bool(storage_ok)}
