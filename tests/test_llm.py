"""LLM client retries: a stalled or dropped call to a busy server is retried, other errors are not."""

import httpx
import pytest

from paperqa import llm
from paperqa.config import get_settings

OK = {"message": {"content": "ok"}, "prompt_eval_count": 3, "eval_count": 1}


@pytest.fixture
def server(monkeypatch):
    """Replays the given outcomes (Response, or an exception to raise) one per call."""
    monkeypatch.setattr(llm, "_BACKOFF_S", (0.0,))
    monkeypatch.setattr(get_settings(), "ollama_url", "http://llm.test")
    calls = []

    def install(*outcomes, retries=2):
        monkeypatch.setattr(get_settings(), "llm_retries", retries)
        queue = list(outcomes)

        def post(url, **kw):
            calls.append(kw["json"])
            out = queue.pop(0)
            if isinstance(out, Exception):
                raise out
            return out
        monkeypatch.setattr(httpx, "post", post)
        return calls
    return install


def _resp(status, payload=None):
    return httpx.Response(status, json=payload if payload is not None else {"error": "x"},
                          request=httpx.Request("POST", "http://llm.test/api/chat"))


def test_retries_timeout_then_succeeds(server):
    calls = server(httpx.ReadTimeout("slow"), httpx.RemoteProtocolError("dropped"), _resp(200, OK))
    assert llm.complete("hi").text == "ok"
    assert len(calls) == 3


def test_retries_5xx_but_not_4xx(server):
    calls = server(_resp(503), _resp(200, OK))
    assert llm.complete("hi").text == "ok" and len(calls) == 2

    calls = server(_resp(404), _resp(200, OK))
    with pytest.raises(llm.LLMError, match="HTTP 404"):
        llm.complete("hi")
    assert len(calls) == 3  # 2 from the first case + 1: no retry on 404


def test_gives_up_after_retries(server):
    calls = server(*[httpx.ReadTimeout("slow")] * 3)
    with pytest.raises(llm.LLMError, match="timed out"):
        llm.complete("hi")
    assert len(calls) == 3


def test_no_retry_when_disabled(server):
    calls = server(httpx.ConnectError("down"), _resp(200, OK), retries=0)
    with pytest.raises(llm.LLMError, match="unreachable"):
        llm.complete("hi")
    assert len(calls) == 1
