"""Dependency checks for GET /health.

Postgres, Qdrant and Ollama are required (overall 503 if any is down); SearxNG is the
optional web fallback and is reported but does not fail the check.
"""

from __future__ import annotations

import asyncio
import os
import time

import httpx
import psycopg

from paperqa.config import get_settings
from paperqa.redact import safe_error

TIMEOUT_S = float(os.environ.get("HEALTH_TIMEOUT_S", "3"))
REQUIRED = ("postgres", "qdrant", "ollama")

# Tests replace this with httpx.MockTransport to exercise the parsing without a network.
transport: httpx.AsyncBaseTransport | None = None


def _err(e: BaseException) -> str:
    return safe_error(e)


def _model_names(tags: dict) -> set[str]:
    names = set()
    for m in tags.get("models", []):
        for key in ("name", "model"):
            if m.get(key):
                names.add(m[key])
    return names


def _pulled(model: str, names: set[str]) -> bool:
    # Ollama implies ":latest" when no tag is given.
    want = model if ":" in model else f"{model}:latest"
    return want in names or model in names


def check_postgres() -> dict:
    s = get_settings()
    t0 = time.perf_counter()
    try:
        with psycopg.connect(s.postgres_dsn, connect_timeout=max(1, int(TIMEOUT_S))) as conn:
            conn.execute("SELECT 1")
            out: dict = {"ok": True}
            try:
                row = conn.execute(
                    "SELECT count(*) FILTER (WHERE status = 'indexed'), count(*) FROM papers"
                ).fetchone()
                out["papers_indexed"], out["papers_total"] = row
            except psycopg.Error:
                out["papers_indexed"] = None  # schema not created yet; DB itself is fine
    except Exception as e:  # noqa: BLE001 - any failure means "not ok"
        out = {"ok": False, "error": _err(e)}
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


async def _get(client: httpx.AsyncClient, url: str) -> tuple[httpx.Response | None, str | None, float]:
    t0 = time.perf_counter()
    try:
        r = await client.get(url)
        return r, None, round((time.perf_counter() - t0) * 1000, 1)
    except Exception as e:  # noqa: BLE001
        return None, _err(e), round((time.perf_counter() - t0) * 1000, 1)


async def check_qdrant(client: httpx.AsyncClient) -> dict:
    s = get_settings()
    r, err, ms = await _get(client, s.qdrant_url.rstrip("/") + "/collections")
    if r is None or r.status_code != 200:
        return {"ok": False, "error": err or f"HTTP {r.status_code}", "latency_ms": ms}
    cols = [c.get("name") for c in r.json().get("result", {}).get("collections", [])]
    return {
        "ok": True, "latency_ms": ms, "collections": cols,
        "collection": s.qdrant_collection, "collection_exists": s.qdrant_collection in cols,
    }


async def check_ollama(client: httpx.AsyncClient) -> dict:
    s = get_settings()
    r, err, ms = await _get(client, s.ollama_url.rstrip("/") + "/api/tags")
    if r is None or r.status_code != 200:
        return {"ok": False, "error": err or f"HTTP {r.status_code}", "latency_ms": ms}
    names = _model_names(r.json())
    small, strong = _pulled(s.small_model, names), _pulled(s.strong_model, names)
    return {
        "ok": True, "latency_ms": ms,
        "small_model": s.small_model, "small_model_pulled": small,
        "strong_model": s.strong_model, "strong_model_pulled": strong,
        "models_ready": small and strong,
    }


async def check_searxng(client: httpx.AsyncClient) -> dict:
    base = get_settings().searxng_url.rstrip("/")
    r, err, ms = await _get(client, base + "/healthz")
    if r is not None and r.status_code == 404:  # older SearxNG builds have no /healthz
        r, err, ms = await _get(client, base + "/")
    if r is None or r.status_code >= 400:
        return {"ok": False, "error": err or f"HTTP {r.status_code}", "latency_ms": ms}
    return {"ok": True, "latency_ms": ms}


async def run_checks() -> tuple[bool, dict]:
    async with httpx.AsyncClient(timeout=TIMEOUT_S, transport=transport) as client:
        pg, qd, ol, sx = await asyncio.gather(
            asyncio.to_thread(check_postgres),
            check_qdrant(client), check_ollama(client), check_searxng(client),
        )
    checks = {"postgres": pg, "qdrant": qd, "ollama": ol, "searxng": sx}
    ok = all(checks[k]["ok"] for k in REQUIRED)
    return ok, {"status": "ok" if ok else "degraded", "checks": checks}
