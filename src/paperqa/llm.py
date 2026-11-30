"""Open-model calls through Ollama, with tokens, latency and compute cost recorded per call.

Two tiers: `small` (routing, grading, checking) and `strong` (writing answers, judging).
Cost for self-hosted models is the machine time a call used:
latency x COMPUTE_COST_PER_HOUR (set it to your instance's hourly price).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Literal

import httpx

from paperqa.config import get_settings

Tier = Literal["small", "strong"]
_THINK = re.compile(r"<think>.*?</think>", re.S)  # reasoning models (e.g. qwen3, deepseek-r1)
# A busy shared server stalls or drops connections now and then; a retry usually succeeds.
_RETRY_STATUS = {429, 500, 502, 503, 504}
_BACKOFF_S = (5.0, 15.0)


class LLMError(RuntimeError):
    """LLM call failed. The message is safe to show: it never contains the server address."""


@dataclass
class LLMResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_s: float
    cost_usd: float


def complete(
    prompt: str,
    *,
    system: str = "",
    tier: Tier = "small",
    max_tokens: int = 1024,
    json_mode: bool = False,
) -> LLMResult:
    s = get_settings()
    model = s.small_model if tier == "small" else s.strong_model
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}
    ]
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        # Ollama's default context is small and truncates silently; passages need room.
        "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": s.ollama_num_ctx},
    }
    if json_mode:
        body["format"] = "json"
    # Reasoning models (qwen3.5, gemma4, gpt-oss) think before answering unless told not to;
    # these steps are short classification/extraction tasks, so thinking only adds latency.
    if not s.ollama_think:
        body["think"] = False
    url = s.ollama_url.rstrip("/") + "/api/chat"
    t0 = time.perf_counter()
    attempts = 1 + max(0, s.llm_retries)
    for attempt in range(attempts):
        if attempt:
            time.sleep(_BACKOFF_S[min(attempt - 1, len(_BACKOFF_S) - 1)])
        try:
            resp = httpx.post(url, json=body, timeout=s.llm_timeout_s)
            if resp.status_code == 400 and "think" in body and "think" in resp.text.lower():
                body.pop("think")  # older Ollama or a model that rejects the flag
                resp = httpx.post(url, json=body, timeout=s.llm_timeout_s)
        except httpx.TimeoutException:
            err = LLMError(f"LLM call timed out after {s.llm_timeout_s:.0f}s")
        except httpx.HTTPError as e:
            err = LLMError(f"LLM server unreachable ({type(e).__name__})")
        else:
            if resp.status_code < 400:
                break
            # Never surface the server URL: httpx's message includes it, and errors reach users/traces.
            err = LLMError(f"LLM server returned HTTP {resp.status_code}")
            if resp.status_code not in _RETRY_STATUS:
                raise err
        if attempt == attempts - 1:
            raise err from None
    latency = time.perf_counter() - t0
    out = resp.json()
    text = _THINK.sub("", out["message"]["content"]).strip()
    return LLMResult(
        text=text,
        model=model,
        input_tokens=out.get("prompt_eval_count", 0),
        output_tokens=out.get("eval_count", 0),
        latency_s=latency,
        cost_usd=latency * s.compute_cost_per_hour / 3600,
    )


_JSON = re.compile(r"\{.*\}|\[.*\]", re.S)


def parse_json(text: str):
    """Pull the first JSON object/array out of a model reply (models sometimes wrap it in prose)."""
    m = _JSON.search(text)
    if not m:
        raise ValueError(f"no JSON in model output: {text[:200]!r}")
    return json.loads(m.group(0))
