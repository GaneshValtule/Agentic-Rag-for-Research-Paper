"""Lambda entry point: the regular FastAPI app with the serverless backend activated.

    uvicorn paperqa.serverless.lambda_app:app --host 0.0.0.0 --port 8080
    (behind AWS Lambda Web Adapter, AWS_LWA_INVOKE_MODE=response_stream)

Layers, outermost first (pure ASGI, so the NDJSON stream of /ask is never buffered):
  CacheHeaders  Cache-Control for CloudFront: `public, max-age=300` on the HTML shells (/, /dashboard)
                and /static/*, `public, max-age=30` on GET /health, `no-store` on everything else
                (and on any non-200 response).
  OriginVerify  ORIGIN_VERIFY_SECRET set -> every request must carry the matching X-Origin-Verify
                header (added by CloudFront), else 403 before any other work. Unset = local dev.
  AdminGate     /trace/*, /dashboard/data, /feedback/export, /docs, /redoc, /openapi.json need
                `Authorization: Bearer <ADMIN_TOKEN>`; ADMIN_TOKEN unset -> 404. (The /dashboard
                HTML shell is public; its script fetches the admin data with the token.)
  QuotaGate     POST /ask must be `Content-Type: application/json` (else 415, so a cross-site
                text/plain form cannot spend quota); a body that passes AskBody validation consumes
                one unit of the DynamoDB daily quota (DAILY_QUESTION_QUOTA, default 80; 0 or
                negative = paused); over the limit / paused -> 429 with a friendly message.
  AskStream     /ask NDJSON: a {"type": "heartbeat"} line whenever nothing was sent for HEARTBEAT_S
                (default 10 s; CloudFront drops an origin stream after 60 s of silence); model calls
                stop at ASK_SOFT_DEADLINE_S (default 100 s, the agent abstains gracefully) and the
                stream is closed with an error line at ASK_HARD_DEADLINE_S (default 112 s), inside
                the 120 s Lambda timeout.
GET /health is the readiness probe: fast, never loads the bundle (see serverless/health.py).
The index bundle loads lazily on first use (or in the background at startup with PREWARM=1).
"""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
import threading
from datetime import datetime, timedelta, timezone

os.environ.setdefault("SERVING_BACKEND", "serverless")

from paperqa.serverless import activate  # noqa: E402

activate(force=True)

from pydantic import ValidationError  # noqa: E402

from paperqa.api.app import AskBody  # noqa: E402
from paperqa.api.app import app as api_app  # noqa: E402

log = logging.getLogger("paperqa.serverless")

# The /dashboard HTML shell is public (it holds no data; a browser cannot attach a Bearer
# header on navigation). Its data endpoint is admin-only, and the page asks for the token.
ADMIN_PATHS = ("/dashboard/data", "/feedback/export", "/docs", "/redoc", "/openapi.json",
               "/docs/oauth2-redirect")
ADMIN_PREFIXES = ("/trace/",)
MAX_ASK_BODY = 64 * 1024
QUOTA_MESSAGE = ("This free demo has reached today's question limit. "
                 "Please come back tomorrow (the limit resets at 00:00 UTC).")
PAUSED_MESSAGE = "This free demo is paused and is not taking questions right now. Please try again later."
# Cache-Control by path (GET/HEAD, status 200 only); everything else is no-store.
CACHE_PAGES = ("/", "/dashboard", "/favicon.ico")
CACHE_PAGE = b"public, max-age=300"
CACHE_HEALTH = b"public, max-age=30"


async def _send_json(send, status: int, body: dict, headers: list[tuple[bytes, bytes]] | None = None) -> None:
    data = json.dumps(body).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode()),
                            (b"x-content-type-options", b"nosniff"), (b"cache-control", b"no-store")]
                + (headers or [])})
    await send({"type": "http.response.body", "body": data})


def _header(scope, name: bytes) -> str:
    for k, v in scope.get("headers") or []:
        if k.lower() == name:
            return v.decode("latin-1")
    return ""


def _eq(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode("utf-8"), b.encode("utf-8"))


class OriginVerify:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        secret = os.environ.get("ORIGIN_VERIFY_SECRET")
        if scope["type"] == "http" and secret:
            if not _eq(_header(scope, b"x-origin-verify"), secret):
                return await _send_json(send, 403, {"detail": "forbidden"})
        return await self.app(scope, receive, send)


def is_admin_path(path: str) -> bool:
    return path in ADMIN_PATHS or path.rstrip("/") in ADMIN_PATHS or path.startswith(ADMIN_PREFIXES)


class AdminGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "http" and is_admin_path(scope.get("path", "")):
            token = os.environ.get("ADMIN_TOKEN")
            if not token:
                return await _send_json(send, 404, {"detail": "Not Found"})  # fail closed
            auth = _header(scope, b"authorization")
            scheme, _, given = auth.partition(" ")
            if scheme.lower() != "bearer" or not _eq(given.strip(), token):
                return await _send_json(send, 401, {"detail": "unauthorized"},
                                        [(b"www-authenticate", b"Bearer")])
        return await self.app(scope, receive, send)


def cache_control(method: str, path: str, status: int) -> bytes:
    """What CloudFront (and browsers) may cache: only the static, public, data-free responses."""
    if method in ("GET", "HEAD") and status == 200:
        if path in CACHE_PAGES or path.startswith("/static/"):
            return CACHE_PAGE
        if path == "/health":
            return CACHE_HEALTH
    return b"no-store"


class CacheHeaders:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        method, path = scope.get("method", ""), scope.get("path", "")

        async def send_cc(msg):
            if msg["type"] == "http.response.start":
                headers = [(k, v) for k, v in msg.get("headers") or [] if k.lower() != b"cache-control"]
                headers.append((b"cache-control", cache_control(method, path, msg.get("status", 200))))
                msg = {**msg, "headers": headers}
            await send(msg)

        return await self.app(scope, receive, send_cc)


def _seconds_to_utc_midnight() -> int:
    now = datetime.now(timezone.utc)
    nxt = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((nxt - now).total_seconds()))


def _is_json(scope) -> bool:
    ctype = _header(scope, b"content-type").split(";", 1)[0].strip().lower()
    return ctype == "application/json"


def _valid_body(body: bytes) -> bool:
    """The full /ask body passes the endpoint's own model (AskBody: question length/emptiness,
    check_answer a bool). Invalid bodies go on to FastAPI's 422 without using quota."""
    try:
        AskBody.model_validate(json.loads(body))
    except (ValueError, ValidationError):  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        return False
    return True


class QuotaGate:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not (scope["type"] == "http" and scope.get("method") == "POST" and scope.get("path") == "/ask"):
            return await self.app(scope, receive, send)
        if not _is_json(scope):  # before reading the body or touching the quota
            return await _send_json(send, 415, {"detail": "Content-Type must be application/json"})
        # buffer the (small) body so it can be inspected and replayed
        chunks, size, more = [], 0, True
        while more:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                return
            chunks.append(msg.get("body", b""))
            size += len(chunks[-1])
            more = msg.get("more_body", False)
            if size > MAX_ASK_BODY:
                return await _send_json(send, 413, {"detail": "request too large"})
        body = b"".join(chunks)
        if _valid_body(body):
            from paperqa.serverless import storage
            from paperqa.serverless.util import safe_error

            try:
                allowed, used, limit = await asyncio.to_thread(storage.quota_consume)
            except Exception as e:  # noqa: BLE001 - fail closed: the quota protects the LLM server
                log.error("quota check failed: %s", safe_error(e))
                return await _send_json(send, 503, {"detail": "service temporarily unavailable"},
                                        [(b"retry-after", b"30")])
            if not allowed and limit <= 0:
                return await _send_json(send, 429, {"detail": PAUSED_MESSAGE}, [(b"retry-after", b"3600")])
            if not allowed:
                return await _send_json(send, 429, {"detail": QUOTA_MESSAGE},
                                        [(b"retry-after", str(_seconds_to_utc_midnight()).encode())])
        sent = False

        async def replay():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()

        return await self.app(scope, replay, send)


HEARTBEAT = json.dumps({"type": "heartbeat"}).encode() + b"\n"


class AskStream:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if not (scope["type"] == "http" and scope.get("method") == "POST" and scope.get("path") == "/ask"):
            return await self.app(scope, receive, send)
        from paperqa.serverless import deadline

        loop = asyncio.get_running_loop()
        beat_s = float(os.environ.get("HEARTBEAT_S", "10"))
        hard_s = float(os.environ.get("ASK_HARD_DEADLINE_S", "112"))
        t0 = loop.time()
        lock = asyncio.Lock()
        st = {"last": t0, "streaming": False, "done": False, "app_finished": False}

        async def guarded(msg):
            async with lock:
                if st["done"]:
                    return  # stream already closed at the hard deadline
                if msg["type"] == "http.response.start":
                    ctype = dict(msg.get("headers") or []).get(b"content-type", b"")
                    st["streaming"] = ctype.startswith(b"application/x-ndjson")
                await send(msg)
                st["last"] = loop.time()
                if msg["type"] == "http.response.body" and not msg.get("more_body", False):
                    st["done"] = st["app_finished"] = True

        async def ticker():
            while not st["done"]:
                await asyncio.sleep(min(1.0, beat_s / 2))
                now = loop.time()
                if not st["streaming"]:
                    continue
                async with lock:
                    if st["done"]:
                        return
                    if now - t0 >= hard_s:
                        msg = {"type": "error", "message": "This question took too long to answer. Please try "
                                                          "again, or ask a narrower question."}
                        await send({"type": "http.response.body", "body": json.dumps(msg).encode() + b"\n",
                                    "more_body": False})
                        st["done"] = True
                        log.warning("ask stream closed at the hard deadline")
                        return
                    if now - st["last"] >= beat_s:
                        await send({"type": "http.response.body", "body": HEARTBEAT, "more_body": True})
                        st["last"] = now

        token = deadline.start(float(os.environ.get("ASK_SOFT_DEADLINE_S", "100")))
        task = loop.create_task(ticker())
        try:
            await self.app(scope, receive, guarded)
        finally:
            task.cancel()
            if st["app_finished"]:
                deadline.clear(token)
            else:  # cut off (hard deadline / client gone): the agent thread may still be running
                deadline.expire(token)


def _prewarm() -> None:
    from paperqa.serverless.bundle import get_bundle
    from paperqa.serverless.retrieval import default_retriever
    from paperqa.serverless.util import safe_error

    try:
        get_bundle()
        r = default_retriever()
        r.search("warm up", mode="hybrid", k=1, expand=False)  # loads dense + sparse models
    except Exception as e:  # noqa: BLE001
        log.warning("prewarm failed: %s", safe_error(e))


if os.environ.get("PREWARM", "0") == "1":
    threading.Thread(target=_prewarm, name="prewarm", daemon=True).start()

app = CacheHeaders(OriginVerify(AdminGate(QuotaGate(AskStream(api_app)))))
fastapi_app = api_app
