"""The research-paper agent: route -> retrieve -> grade -> (rewrite | web) -> write -> check -> return.

    from paperqa.agent import run
    result = run("Which learning rate does LoRA use?", on_event=print)

See docs/agent.md for the graph, its decision points and its limits.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import logging
import time
import uuid
from dataclasses import asdict

from paperqa.agent import graph as G
from paperqa.agent import nodes as N
from paperqa.agent.state import initial_state
from paperqa.contracts import AgentConfig, AgentResult, Citation, EventSink, StepRecord
from paperqa.redact import safe_error

__all__ = ["run", "config_key"]

log = logging.getLogger(__name__)


def _safe_sink(on_event: EventSink | None) -> EventSink:
    def emit(ev: dict) -> None:
        if on_event is None:
            return
        try:
            on_event(ev)
        except Exception as e:  # a broken client stream must never kill the run
            log.warning("on_event raised %s: %s", type(e).__name__, e)

    return emit


def config_key(config: AgentConfig) -> str:
    """Cache key: answers are only reused for the same agent settings and models."""
    d = {k: v for k, v in asdict(config).items() if k != "use_cache"}
    # Bumped when answers for the same settings change shape, so stale cached answers are not served
    # (2: which/how-many/list metadata answers are built from the rows; passages are fenced;
    #  3: the writer sees the top passages, not only the graded ones; date filters and date counts).
    d["answer_format"] = 3
    try:
        s = N._settings()
        d["models"] = [s.small_model, s.strong_model]
    except Exception:
        pass
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


def _cache():
    return importlib.import_module("paperqa.tools.cache")


def from_dict(d: dict) -> AgentResult:
    d = dict(d)
    d["citations"] = [Citation(**c) for c in d.get("citations") or []]
    d["closest_passages"] = [Citation(**c) for c in d.get("closest_passages") or []]
    d["steps"] = [StepRecord(**s) for s in d.get("steps") or []]
    return AgentResult(**d)


def _cached(question: str, key: str) -> AgentResult | None:
    try:
        hit = _cache().get_answer(question, key)
    except Exception as e:
        log.warning("answer cache lookup failed: %s", e)
        return None
    if not hit:
        return None
    try:
        res = from_dict(hit)
    except Exception as e:
        log.warning("cached answer unreadable: %s", e)
        return None
    res.cached = True
    res.trace_id = uuid.uuid4().hex
    res.created_at = time.time()
    res.cost_usd = 0.0
    res.n_llm_calls = 0
    res.steps = []  # the original trace already holds the steps; tokens are not spent twice
    res.path = ["cache:hit"] + [p for p in res.path if p != "cache:hit"]
    return res


def _save_trace(result: AgentResult) -> None:
    try:
        from paperqa import tracing

        tracing.save(result)
    except Exception as e:  # tracing is best effort; the user still gets the answer
        log.warning("could not save trace %s: %s", result.trace_id, e)


def run(question: str, config: AgentConfig | None = None, on_event: EventSink | None = None) -> AgentResult:
    config = config or AgentConfig()
    emit = _safe_sink(on_event)
    t0 = time.perf_counter()
    question = question.strip()
    key = config_key(config)

    if config.use_cache:
        hit = _cached(question, key)
        if hit is not None:
            hit.latency_s = time.perf_counter() - t0
            _save_trace(hit)
            emit({"type": "result", "result": hit.to_dict()})
            return hit

    ctx = N.Ctx(config=config, emit=emit)
    state = initial_state(question)
    try:
        state = G.build(ctx).invoke(state, {"recursion_limit": 40})
    except Exception as e:  # nodes already absorb their own failures; this is the last guard.
        # We recover with an abstention, so no {"type": "error"} event: that is reserved for a
        # run() that raises. The error is kept in the trace instead.
        log.exception("agent graph failed")
        err = safe_error(e)
        state = {**state, "abstained": True, "answer": f"{N.P.ABSTAIN} (internal error: {type(e).__name__})",
                 "path": state.get("path", []) + ["error"],
                 "steps": state.get("steps", []) + [StepRecord(name="error", started_at=time.time(),
                                                               duration_s=0.0, error=err)]}

    steps = state.get("steps") or []
    result = AgentResult(
        question=question,
        answer=state.get("answer") or "",
        citations=state.get("citations") or [],
        abstained=bool(state.get("abstained")),
        route=state.get("route") or "papers",
        path=state.get("path") or [],
        sub_questions=state.get("sub_questions") or [],
        used_web=bool(state.get("used_web")),
        latency_s=time.perf_counter() - t0,
        cost_usd=sum(s.cost_usd for s in steps),
        n_llm_calls=state.get("llm_calls", 0),
        steps=steps,
        closest_passages=state.get("closest") or [],
    )
    _save_trace(result)
    if config.use_cache and not result.abstained:
        try:
            _cache().put_answer(question, key, result.to_dict())
        except Exception as e:
            log.warning("answer cache store failed: %s", e)
    emit({"type": "result", "result": result.to_dict()})
    return result
