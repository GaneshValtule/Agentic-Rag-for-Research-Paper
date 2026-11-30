"""The one shared state object every node of the agent graph reads and updates."""

from __future__ import annotations

from typing import TypedDict

from paperqa.contracts import Citation, Route, StepRecord


class AgentState(TypedDict, total=False):
    question: str
    sub_questions: list[str]
    route: Route
    filters: dict  # year_from, year_to, authors, categories (+ keywords for the metadata route)
    query: str  # current search query (the question, or the rewritten query on retry)
    missing: str  # what the grader said the passages lack (drives the rewrite)
    # Evidence is kept as Citation objects (n=0 until the writer numbers them):
    # source paper | web | metadata, text, title, url, before/after context, ...
    candidates: list[Citation]  # everything retrieved so far, best first (closest passages on abstain)
    passages: list[Citation]  # evidence the writer will see
    parts: dict  # chunk_id -> index of the sub-question that retrieved it (multi-part only)
    grades: list[bool]  # last grade, aligned with the passages that were graded
    graded_ok: bool  # last grade reached config.min_relevant_passages
    closest: list[Citation]  # shown when abstaining
    retries: int
    web_searches: int
    llm_calls: int
    used_web: bool
    answer: str
    meta_answer: str  # metadata route, which/how-many/list question: the paper list built from the rows
    citations: list[Citation]
    abstained: bool
    abstain_reason: str
    path: list[str]
    steps: list[StepRecord]


def initial_state(question: str) -> AgentState:
    return AgentState(
        question=question,
        sub_questions=[],
        route="papers",
        filters={},
        query=question,
        missing="",
        candidates=[],
        passages=[],
        parts={},
        grades=[],
        graded_ok=False,
        closest=[],
        retries=0,
        web_searches=0,
        llm_calls=0,
        used_web=False,
        answer="",
        meta_answer="",
        citations=[],
        abstained=False,
        abstain_reason="",
        path=[],
        steps=[],
    )
