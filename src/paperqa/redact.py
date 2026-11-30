"""Scrub internal endpoints and credentials from any text that can reach users, traces or logs.

Error messages from httpx/psycopg/qdrant include the URL or DSN they failed on (e.g. the
private LLM server). Everything user-facing passes through `redact` first.
"""

from __future__ import annotations

import re

from paperqa.config import get_settings

_URL = re.compile(r"\b(?:https?|postgres(?:ql)?|wss?)://[^\s'\"<>)]+", re.I)
_HOSTPORT = re.compile(r"\b(?:[a-z0-9-]+\.)+[a-z]{2,}(?::\d+)?\b", re.I)


def _configured() -> list[str]:
    s = get_settings()
    vals = [s.ollama_url, s.searxng_url, s.qdrant_url, s.postgres_dsn, s.grobid_url]
    out = []
    for v in vals:
        if not v:
            continue
        out.append(v.rstrip("/"))
        host = re.sub(r"^[a-z]+://(?:[^@/]*@)?", "", v, flags=re.I).split("/")[0]
        if host:
            out.append(host)
            out.append(host.split(":")[0])
    return sorted(set(out), key=len, reverse=True)


def redact(text: str) -> str:
    if not text:
        return text
    for v in _configured():
        if len(v) > 3 and v not in ("localhost",):
            text = text.replace(v, "[internal]")
    text = _URL.sub("[url]", text)
    return text


def safe_error(e: BaseException) -> str:
    """Short, user-safe description of an exception."""
    return redact(f"{type(e).__name__}: {e}")[:300]
