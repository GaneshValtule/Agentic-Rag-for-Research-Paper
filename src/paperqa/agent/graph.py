"""The agent graph: 9 steps, 3 decision points, hard limits on retries, web searches and model calls.

    route ──papers/multi_part──> retrieve ─> grade ──pass──> write ─> check ──ok──> return
      │                            ^           │                │        └─nothing left─> abstain
      │                            └─ rewrite <┤ fail (once)    └─ check_answer=False ─> return
      ├─metadata──> metadata (SQL) ─> write    └─ fail again ─> web_search ─> write | abstain
      └─out_of_scope──────────────────────────────────────────> web_search

Every node is wrapped so it records a StepRecord, streams start/end events and charges its
model calls to the per-question budget kept in state.
"""

from __future__ import annotations

import time
from typing import Callable

from langgraph.graph import END, START, StateGraph

from paperqa.agent import nodes as N
from paperqa.agent.state import AgentState
from paperqa.contracts import StepRecord
from paperqa.redact import safe_error

NodeFn = Callable[[AgentState, "N.Ctx", "N.Calls"], dict]


def _wrap(name: str, fn: NodeFn, ctx: N.Ctx):
    def node(state: AgentState) -> dict:
        ctx.emit({"type": "step", "name": name, "status": "start", "detail": {}})
        started, t0 = time.time(), time.perf_counter()
        calls = N.Calls(used_before=state["llm_calls"], limit=ctx.config.max_llm_calls)
        error = None
        try:
            upd = fn(state, ctx, calls)
        except N.BudgetExceeded as e:  # belt and braces: nodes check the budget before calling
            error, upd = safe_error(e), {"abstain_reason": "model-call budget exhausted", "_path": [f"{name}:budget"]}
        except Exception as e:  # unexpected failure: record it and abstain rather than crash
            error, upd = safe_error(e), {"abstain_reason": f"internal error in {name}",
                                                       "_path": [f"{name}:error"]}
        io = upd.pop("_io", {}) or {}
        path = upd.pop("_path", [name])
        res = calls.results
        rec = StepRecord(
            name=name, started_at=started, duration_s=time.perf_counter() - t0,
            input=io.get("input", {}), output=io.get("output", {}),
            model=res[-1].model if res else None,
            input_tokens=sum(r.input_tokens for r in res), output_tokens=sum(r.output_tokens for r in res),
            cost_usd=sum(r.cost_usd for r in res),
            error=error or (io.get("output") or {}).get("error"),
        )
        upd["llm_calls"] = state["llm_calls"] + calls.n
        upd["path"] = state["path"] + path
        upd["steps"] = state["steps"] + [rec]
        ctx.emit({"type": "step", "name": name, "status": "end",
                  "detail": {"duration_s": round(rec.duration_s, 3), "path": path, "model": rec.model,
                             "llm_calls": upd["llm_calls"], **_brief(rec.output), "error": rec.error}})
        return upd

    return node


def _brief(out: dict) -> dict:
    """Small, JSON-safe summary of a step's output for the progress stream."""
    keep = {}
    for k, v in out.items():
        if isinstance(v, (str, int, float, bool)) or v is None:
            keep[k] = v if not isinstance(v, str) else v[:300]
        elif isinstance(v, list) and len(v) <= 20 and all(isinstance(x, (str, int, float)) for x in v):
            keep[k] = v
    return keep


# ---------------------------------------------------------------- decision points


def after_route(ctx: N.Ctx) -> Callable[[AgentState], str]:
    def decide(s: AgentState) -> str:
        if s.get("abstain_reason"):
            return "abstain"
        if s["route"] == "metadata":
            return "metadata"
        if s["route"] == "out_of_scope":
            return "web_search" if s["web_searches"] < ctx.config.max_web_searches else "abstain"
        return "retrieve"

    return decide


def after_grade(ctx: N.Ctx) -> Callable[[AgentState], str]:
    """Decision 2: are the retrieved passages good enough?"""

    def decide(s: AgentState) -> str:
        if s.get("abstain_reason"):
            return "abstain"
        if s.get("graded_ok"):
            return "write"
        left = ctx.config.max_llm_calls - s["llm_calls"]
        # A retry costs rewrite + grade, and must still leave room to write (+ check).
        if s["retries"] < ctx.config.max_retries and left >= 2 + ctx.reserve():
            return "rewrite"
        if s["web_searches"] < ctx.config.max_web_searches and left >= ctx.reserve():
            return "web_search"
        return "abstain"

    return decide


def _ok_or_abstain(nxt: str) -> Callable[[AgentState], str]:
    def decide(s: AgentState) -> str:
        return "abstain" if s.get("abstain_reason") else nxt

    return decide


def after_write(ctx: N.Ctx) -> Callable[[AgentState], str]:
    def decide(s: AgentState) -> str:
        if s.get("abstain_reason"):
            return "abstain"
        return "check" if ctx.config.check_answer else "return"

    return decide


def build(ctx: N.Ctx):
    g = StateGraph(AgentState)
    for name, fn in [
        ("route", N.route), ("retrieve", N.retrieve), ("grade", N.grade), ("rewrite", N.rewrite),
        ("web_search", N.web_search), ("metadata", N.metadata), ("write", N.write), ("check", N.check),
        ("return", N.finish), ("abstain", N.abstain),
    ]:
        g.add_node(name, _wrap(name, fn, ctx))
    g.add_edge(START, "route")
    # Decision 1: where to send the question.
    g.add_conditional_edges("route", after_route(ctx), ["retrieve", "metadata", "web_search", "abstain"])
    g.add_conditional_edges("retrieve", _ok_or_abstain("grade"), ["grade", "abstain"])
    g.add_conditional_edges("grade", after_grade(ctx), ["write", "rewrite", "web_search", "abstain"])
    g.add_conditional_edges("rewrite", _ok_or_abstain("retrieve"), ["retrieve", "abstain"])
    g.add_conditional_edges("web_search", _ok_or_abstain("write"), ["write", "abstain"])
    g.add_conditional_edges("metadata", _ok_or_abstain("write"), ["write", "abstain"])
    g.add_conditional_edges("write", after_write(ctx), ["check", "return", "abstain"])
    # Decision 3: is the finished answer supported? (check removes what is not; nothing left -> abstain)
    g.add_conditional_edges("check", _ok_or_abstain("return"), ["return", "abstain"])
    g.add_edge("return", END)
    g.add_edge("abstain", END)
    return g.compile()
