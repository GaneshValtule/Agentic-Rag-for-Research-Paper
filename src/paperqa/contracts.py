"""Shared types passed between the agent, tools, API, tracing and evaluation.

Every component imports these instead of defining its own shapes, so the pieces fit
without adapters. Change them only with care: the eval harness, API and chat page all
depend on the field names.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Literal

Route = Literal["papers", "metadata", "multi_part", "out_of_scope"]
Source = Literal["paper", "web", "metadata"]

# Agent progress events streamed to the client while a question is being answered.
# {"type": "step", "name": "<step>", "status": "start" | "end", "detail": {...}}
# {"type": "result", "result": <AgentResult.to_dict()>}      # always the last event
# {"type": "error", "message": "..."}
# {"type": "queued", "position": n}                          # API only: waiting for the GPU slot
EventSink = Callable[[dict], None]


@dataclass
class Citation:
    n: int  # the [n] marker used in the answer text
    source: Source
    text: str  # passage text shown beside the answer
    chunk_id: str | None = None  # paper passages
    arxiv_id: str | None = None
    title: str | None = None
    section_path: list[str] = field(default_factory=list)
    url: str | None = None  # web results, or the arXiv abs page for papers
    before: str | None = None  # context expansion (papers only)
    after: str | None = None


@dataclass
class StepRecord:
    """One node of the agent graph, as recorded in the trace."""

    name: str  # route | retrieve | grade | rewrite | web_search | write | check | return | abstain | metadata
    started_at: float  # unix seconds
    duration_s: float
    input: dict[str, Any] = field(default_factory=dict)
    output: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    error: str | None = None


@dataclass
class AgentResult:
    question: str
    answer: str
    citations: list[Citation]
    abstained: bool
    route: Route
    path: list[str]  # e.g. ["route:papers", "retrieve", "grade:fail", "rewrite", "retrieve", "grade:pass", "write", "check"]
    sub_questions: list[str] = field(default_factory=list)
    used_web: bool = False
    latency_s: float = 0.0
    cost_usd: float = 0.0
    n_llm_calls: int = 0
    steps: list[StepRecord] = field(default_factory=list)
    closest_passages: list[Citation] = field(default_factory=list)  # shown when abstaining
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    created_at: float = field(default_factory=time.time)
    cached: bool = False

    def to_dict(self) -> dict:
        """JSON-safe dict. The eval harness reads: answer, citations[].source, abstained,
        path, route, latency_s, cost_usd."""
        return asdict(self)


@dataclass
class AgentConfig:
    """Hard limits so the agent can never loop (spec: one retry, one web search, <= 8 model calls)."""

    max_retries: int = 1
    max_web_searches: int = 1
    max_llm_calls: int = 8
    # One passage that answers the question is enough: single facts and table rows live in one chunk.
    min_relevant_passages: int = 1
    k: int = 5
    retrieval_mode: str = "hybrid_rerank"
    check_answer: bool = True  # False = "agent without the answer check" eval variant
    use_cache: bool = True
