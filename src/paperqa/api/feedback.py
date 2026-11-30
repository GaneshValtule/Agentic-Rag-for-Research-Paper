"""User feedback on answers, stored next to the traces so it can grow the test set.

One vote per answer (trace): the first rating wins, and a comment can be added once to it.
Each row copies the question and answer from the trace at the time of voting, so the
feedback stays readable even if traces are pruned later. (The serverless backend stores only
the vote and joins the trace at export time; see serverless/storage.py.)
"""

from __future__ import annotations

import json
import re

from psycopg.types.json import Jsonb

from paperqa import db, tracing

SCHEMA = """
CREATE TABLE IF NOT EXISTS feedback (
    id          BIGSERIAL PRIMARY KEY,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    trace_id    TEXT NOT NULL,
    rating      TEXT NOT NULL CHECK (rating IN ('up', 'down')),
    comment     TEXT,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    route       TEXT,
    abstained   BOOLEAN,
    citations   JSONB
);
CREATE INDEX IF NOT EXISTS feedback_trace_idx ON feedback (trace_id, created_at DESC);
"""

_ready = False

# Route -> test-set question type (a reviewer should confirm it; see testset.QUESTION_TYPES).
ROUTE_TO_TYPE = {
    "papers": "single_fact",
    "multi_part": "comparison",
    "metadata": "metadata",
    "out_of_scope": "uncovered",
}


def init_schema() -> None:
    global _ready
    with db.connect() as conn:
        conn.execute(SCHEMA)
    _ready = True


def _ensure() -> None:
    if not _ready:
        init_schema()


MAX_COMMENT_CHARS = 500
TRACE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class TraceNotFound(LookupError):
    pass


class FeedbackConflict(ValueError):
    """The answer already has a different rating (or a different comment)."""


def _out(row: dict, trace_id: str) -> dict:
    return {"id": row["id"], "created_at": row["created_at"].isoformat(), "trace_id": trace_id,
            "rating": row["rating"]}


def _existing(conn, trace_id: str) -> dict | None:
    return conn.execute(
        "SELECT id, created_at, rating, comment FROM feedback WHERE trace_id = %s "
        "ORDER BY created_at DESC, id DESC LIMIT 1", (trace_id,),
    ).fetchone()


def _amend(conn, row: dict, trace_id: str, rating: str, comment: str | None) -> dict:
    """One vote per answer: the same rating again is a no-op (a comment may be added once);
    a different rating or a second, different comment is a conflict."""
    if row["rating"] != rating:
        raise FeedbackConflict("this answer already has a different rating")
    if comment and not row["comment"]:
        conn.execute("UPDATE feedback SET comment = %s WHERE id = %s AND comment IS NULL", (comment, row["id"]))
    elif comment and comment != row["comment"]:
        raise FeedbackConflict("this answer already has a comment")
    return _out(row, trace_id)


def add(trace_id: str, rating: str, comment: str | None) -> dict:
    """Store the vote on one answer. Raises TraceNotFound if the trace does not exist and
    FeedbackConflict if the answer already has a different rating or comment."""
    if not isinstance(trace_id, str) or not TRACE_ID_RE.match(trace_id):
        raise TraceNotFound("malformed trace id")
    comment = (comment or "").strip()[:MAX_COMMENT_CHARS] or None
    _ensure()
    with db.connect() as conn:
        row = _existing(conn, trace_id)
        if row:  # a repeat never reads the trace
            return _amend(conn, row, trace_id, rating, comment)
    trace = tracing.get(trace_id)
    if trace is None:
        raise TraceNotFound(trace_id)
    with db.connect() as conn:
        # serialize concurrent first votes on the same trace (released at commit)
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("paperqa-feedback:" + trace_id,))
        row = _existing(conn, trace_id)
        if row:
            return _amend(conn, row, trace_id, rating, comment)
        row = conn.execute(
            """
            INSERT INTO feedback (trace_id, rating, comment, question, answer, route, abstained, citations)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id, created_at, rating
            """,
            (
                trace_id, rating, comment, trace.get("question", ""), trace.get("answer", ""),
                trace.get("route"), trace.get("abstained"), Jsonb(trace.get("citations") or []),
            ),
        ).fetchone()
    return _out(row, trace_id)


def counts() -> dict:
    _ensure()
    with db.connect() as conn:
        rows = conn.execute("SELECT rating, count(*) AS n FROM feedback GROUP BY rating").fetchall()
    out = {"up": 0, "down": 0}
    out.update({r["rating"]: r["n"] for r in rows})
    return out


def latest_per_trace(rating: str | None = None) -> list[dict]:
    """One item per trace: the latest vote, with the latest non-empty comment."""
    _ensure()
    with db.connect() as conn:
        rows = conn.execute(
            "SELECT * FROM feedback ORDER BY trace_id, created_at DESC, id DESC"
        ).fetchall()
    items: dict[str, dict] = {}
    for r in rows:  # newest first within each trace
        cur = items.get(r["trace_id"])
        if cur is None:
            items[r["trace_id"]] = dict(r)
        elif not cur.get("comment") and r.get("comment"):
            cur["comment"] = r["comment"]
    out = sorted(items.values(), key=lambda r: r["id"])
    return [r for r in out if rating is None or r["rating"] == rating]


_WS = re.compile(r"\s+")


def _quote(text: str, max_chars: int = 60) -> str:
    """A short prefix of the passage; testset.is_gold matches it as a substring."""
    t = _WS.sub(" ", text or "").strip()
    if len(t) <= max_chars:
        return t
    cut = t[:max_chars]
    return cut.rsplit(" ", 1)[0] if " " in cut else cut


def to_testset_item(r: dict, include_feedback: bool = False) -> dict:
    """A line in data/testset/questions.jsonl format (loadable by paperqa.eval.testset.load).

    Up-votes: the system answer becomes the expected answer and cited papers become gold.
    Down-votes: expected_answer/gold are left empty for a reviewer to fill in.
    """
    up = r["rating"] == "up"
    gold: list[dict] = []
    if up:
        seen = set()
        for c in r.get("citations") or []:
            if c.get("source") == "paper" and c.get("arxiv_id") and c["arxiv_id"] not in seen:
                seen.add(c["arxiv_id"])
                gold.append({"arxiv_id": c["arxiv_id"], "quote": _quote(c.get("text", ""))})
    item = {
        "id": f"fb{r['id']:05d}-{r['rating']}",
        "type": ROUTE_TO_TYPE.get(r.get("route") or "", "single_fact"),
        "question": r["question"],
        "expected_answer": r["answer"] if up else "",
        "expected_route": r.get("route") or "",
        "gold": gold,
    }
    if include_feedback:
        item["feedback"] = {
            "trace_id": r["trace_id"], "rating": r["rating"], "comment": r.get("comment"),
            "system_answer": r["answer"], "abstained": r.get("abstained"),
            "created_at": r["created_at"].isoformat() if hasattr(r["created_at"], "isoformat") else r["created_at"],
        }
    return item


def export_jsonl(rating: str | None = None, include_feedback: bool = False) -> str:
    lines = [json.dumps(to_testset_item(r, include_feedback), ensure_ascii=False) for r in latest_per_trace(rating)]
    return "\n".join(lines) + ("\n" if lines else "")
