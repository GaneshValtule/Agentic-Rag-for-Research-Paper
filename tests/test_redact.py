"""Internal endpoints (the private LLM server, DB DSNs) must never reach users, traces or /health."""

import httpx
import pytest

from paperqa import llm
from paperqa.config import get_settings
from paperqa.redact import redact, safe_error

SECRET_URL = "https://llm.internal-example.test"


@pytest.fixture
def private_llm(monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "ollama_url", SECRET_URL)
    monkeypatch.setattr(llm, "_BACKOFF_S", (0.0,))  # retries run, without the waits
    return s


def test_redact_removes_configured_and_generic_urls(private_llm):
    msg = f"Server error '500' for url '{SECRET_URL}/api/chat' via llm.internal-example.test:443"
    out = redact(msg)
    assert "internal-example" not in out and "https://" not in out
    assert redact("postgresql://u:p@db:5432/x failed") == "[url] failed"


@pytest.mark.parametrize("status", [404, 500, 503])
def test_llm_http_errors_hide_server_url(private_llm, monkeypatch, status):
    req = httpx.Request("POST", SECRET_URL + "/api/chat")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: httpx.Response(status, request=req, text="boom"))
    with pytest.raises(llm.LLMError) as ei:
        llm.complete("hi")
    assert "internal-example" not in str(ei.value) and str(status) in str(ei.value)


def test_llm_connection_errors_hide_server_url(private_llm, monkeypatch):
    def fail(*a, **k):
        raise httpx.ConnectError(f"cannot connect to {SECRET_URL}")
    monkeypatch.setattr(httpx, "post", fail)
    with pytest.raises(llm.LLMError) as ei:
        llm.complete("hi")
    assert "internal-example" not in str(ei.value)


def test_safe_error_on_arbitrary_exception(private_llm):
    e = RuntimeError(f"failed talking to {SECRET_URL}/api/tags")
    assert "internal-example" not in safe_error(e) and safe_error(e).startswith("RuntimeError")
