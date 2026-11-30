"""Small helpers shared by the serverless modules (no heavy imports)."""

from __future__ import annotations

import os
import re

_URL = re.compile(r"\b(?:https?|s3|postgres(?:ql)?|wss?)://[^\s'\"<>)]+", re.I)
_PRIVATE_ENV = ("INDEX_URL", "DYNAMODB_ENDPOINT_URL", "OLLAMA_URL", "ADMIN_TOKEN", "ORIGIN_VERIFY_SECRET")


def safe_error(e: BaseException) -> str:
    """User/log-safe exception text: paperqa.redact.safe_error plus the serverless secrets/URLs."""
    try:
        from paperqa.redact import safe_error as _shared

        text = _shared(e)
    except Exception:  # noqa: BLE001 - redact missing or failing: fall back to the type only
        text = type(e).__name__
    for name in _PRIVATE_ENV:
        v = os.environ.get(name)
        if v and len(v) > 3:
            text = text.replace(v, "[internal]")
    return _URL.sub("[url]", text)[:300]
