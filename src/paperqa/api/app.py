"""FastAPI app: uvicorn paperqa.api.app:app --host 0.0.0.0 --port 8000

Endpoints
  POST /ask                 stream the agent's progress + final answer as NDJSON
  GET  /papers              indexed papers with search and filters
  GET  /trace/{trace_id}    stored trace (full AgentResult)
  GET  /metrics             latest evaluation scores from RESULTS_DIR
  GET  /health              Postgres / Qdrant / Ollama / SearxNG status (503 if a required one is down)
  POST /feedback            thumbs up/down on an answer
  GET  /feedback/export     feedback as test-set JSONL
  GET  /dashboard/data      cost and latency per route + totals
  GET  /, /dashboard        static UI (WEB_DIR, default: the package's web/ folder)
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

# Fail fast instead of hanging when Postgres is unreachable (libpq reads this; set before any connect).
os.environ.setdefault("PGCONNECT_TIMEOUT", "5")

import psycopg  # noqa: E402
from fastapi import FastAPI, HTTPException, Query, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field, field_validator  # noqa: E402

from paperqa import tracing  # noqa: E402
from paperqa.api import ask, feedback, health, metrics, store  # noqa: E402
from paperqa.contracts import AgentConfig  # noqa: E402

log = logging.getLogger("paperqa.api")

MAX_QUESTION_CHARS = int(os.environ.get("MAX_QUESTION_CHARS", "1000"))
WEB_DIR = Path(os.environ.get("WEB_DIR", Path(__file__).resolve().parent.parent / "web"))
TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
)


def init_schemas() -> None:
    for name, fn in (("traces", tracing.init_schema), ("feedback", feedback.init_schema)):
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - the API still starts; /health reports the DB
            log.warning("could not create %s schema (database down?): %s", name, e)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.gate = ask.Gate()
    await asyncio.to_thread(init_schemas)
    yield


app = FastAPI(title="paperqa", version="0.1.0", lifespan=lifespan)


class SecurityHeaders:
    """Pure ASGI middleware (BaseHTTPMiddleware would buffer/complicate the NDJSON stream)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                headers = list(message.get("headers", []))
                headers += [(b"x-content-type-options", b"nosniff"), (b"referrer-policy", b"no-referrer")]
                if scope["path"] not in ("/docs", "/redoc"):  # Swagger UI loads its assets from a CDN
                    headers.append((b"content-security-policy", CSP.encode()))
                message = {**message, "headers": headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)


app.add_middleware(SecurityHeaders)


def _db_unavailable(e: Exception) -> HTTPException:
    log.warning("database error: %s", e)
    return HTTPException(503, detail="database unavailable")


# ----------------------------------------------------------------------------- ask

class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    check_answer: bool = True

    @field_validator("question")
    @classmethod
    def _strip(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("question is empty")
        return v


@app.post("/ask")
async def post_ask(body: AskBody, request: Request):
    gate: ask.Gate = getattr(request.app.state, "gate", None) or _fallback_gate(request.app)
    if gate.full():
        return JSONResponse(
            {"detail": "too many questions waiting; try again shortly"}, status_code=429,
            headers={"Retry-After": "30"},
        )
    try:
        run = await asyncio.to_thread(ask.load_agent)
    except Exception as e:  # noqa: BLE001
        log.error("agent unavailable: %s", e)
        raise HTTPException(503, detail="agent unavailable") from e
    config = AgentConfig(check_answer=body.check_answer)
    return StreamingResponse(
        ask.stream(body.question, config, gate, run),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _fallback_gate(app_: FastAPI) -> ask.Gate:
    app_.state.gate = ask.Gate()
    return app_.state.gate


# ----------------------------------------------------------------------------- corpus & traces

@app.get("/papers")
def get_papers(
    q: str | None = Query(None, max_length=200),
    year: int | None = Query(None, ge=1990, le=2100),
    author: str | None = Query(None, max_length=200),
    category: str | None = Query(None, max_length=50),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0, le=100_000),
):
    try:
        return store.search_papers(q=(q or "").strip() or None, year=year, author=(author or "").strip() or None,
                                   category=(category or "").strip() or None, limit=limit, offset=offset)
    except psycopg.Error as e:
        raise _db_unavailable(e) from e


@app.get("/trace/{trace_id}")
def get_trace(trace_id: str):
    if not TRACE_ID_RE.match(trace_id):
        raise HTTPException(404, detail="trace not found")
    try:
        trace = tracing.get(trace_id)
    except psycopg.Error as e:
        raise _db_unavailable(e) from e
    if trace is None:
        raise HTTPException(404, detail="trace not found")
    return trace


# ----------------------------------------------------------------------------- metrics & health

@app.get("/metrics")
def get_metrics():
    return metrics.latest()


@app.get("/health")
async def get_health():
    ok, body = await health.run_checks()
    return JSONResponse(body, status_code=200 if ok else 503)


# ----------------------------------------------------------------------------- feedback

class FeedbackBody(BaseModel):
    trace_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    rating: Literal["up", "down"]
    comment: str | None = Field(None, max_length=feedback.MAX_COMMENT_CHARS)


@app.post("/feedback", status_code=201)
def post_feedback(body: FeedbackBody):
    """One vote per answer: repeating it is a no-op, a comment can be added once to the same
    rating, and a different rating (or second comment) is 409."""
    try:
        return feedback.add(body.trace_id, body.rating, (body.comment or "").strip() or None)
    except feedback.TraceNotFound as e:
        raise HTTPException(404, detail="trace not found") from e
    except feedback.FeedbackConflict as e:
        raise HTTPException(409, detail="feedback for this answer was already recorded") from e
    except psycopg.Error as e:
        raise _db_unavailable(e) from e


@app.get("/feedback/export")
def export_feedback(rating: Literal["up", "down"] | None = None, include_feedback: bool = False):
    try:
        body = feedback.export_jsonl(rating, include_feedback)
    except psycopg.Error as e:
        raise _db_unavailable(e) from e
    return Response(
        body, media_type="application/x-ndjson",
        headers={"Content-Disposition": 'attachment; filename="feedback_testset.jsonl"'},
    )


# ----------------------------------------------------------------------------- dashboard

@app.get("/dashboard/data")
def dashboard_data(days: int = Query(30, ge=1, le=3650)):
    try:
        by_route = tracing.summary_by_route(days)
        totals = store.trace_totals(days)
        recent = store.recent_traces(days)
        fb = feedback.counts()
    except psycopg.Error as e:
        raise _db_unavailable(e) from e
    totals["feedback_up"], totals["feedback_down"] = fb["up"], fb["down"]
    return {"days": days, "totals": totals, "by_route": by_route, "recent": recent}


# ----------------------------------------------------------------------------- static UI

def _page(name: str) -> FileResponse:
    path = WEB_DIR / name
    if not path.is_file():
        raise HTTPException(404, detail=f"UI file missing: {name} (WEB_DIR={WEB_DIR})")
    return FileResponse(path, media_type="text/html")


@app.get("/", include_in_schema=False)
def index():
    return _page("index.html")


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return _page("dashboard.html")


@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)


if WEB_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
else:
    log.warning("WEB_DIR %s not found; UI disabled", WEB_DIR)
