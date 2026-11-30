"""Trace storage: every answer's steps with time, tokens and cost, kept in Postgres.

Self-hosted on purpose (no extra service on the single EC2 box). Each trace stores the
full AgentResult as JSON plus a few columns for the dashboard's group-by queries.
"""

from __future__ import annotations

from psycopg.types.json import Jsonb

from paperqa import db
from paperqa.contracts import AgentResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id     TEXT PRIMARY KEY,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    question     TEXT NOT NULL,
    route        TEXT NOT NULL,
    abstained    BOOLEAN NOT NULL,
    used_web     BOOLEAN NOT NULL,
    cached       BOOLEAN NOT NULL DEFAULT false,
    latency_s    DOUBLE PRECISION NOT NULL,
    cost_usd     DOUBLE PRECISION NOT NULL,
    n_llm_calls  INT NOT NULL,
    tokens_in    INT NOT NULL,
    tokens_out   INT NOT NULL,
    result       JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS traces_created_idx ON traces (created_at DESC);
"""


def init_schema() -> None:
    with db.connect() as conn:
        conn.execute(SCHEMA)


def save(result: AgentResult) -> None:
    d = result.to_dict()
    with db.connect() as conn:
        conn.execute(
            """
            INSERT INTO traces (trace_id, question, route, abstained, used_web, cached, latency_s,
                                cost_usd, n_llm_calls, tokens_in, tokens_out, result)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (trace_id) DO NOTHING
            """,
            (
                result.trace_id, result.question, result.route, result.abstained, result.used_web,
                result.cached, result.latency_s, result.cost_usd, result.n_llm_calls,
                sum(s.input_tokens for s in result.steps), sum(s.output_tokens for s in result.steps),
                Jsonb(d),
            ),
        )


def get(trace_id: str) -> dict | None:
    with db.connect() as conn:
        row = conn.execute("SELECT result FROM traces WHERE trace_id = %s", (trace_id,)).fetchone()
    return row["result"] if row else None


def summary_by_route(days: int = 30) -> list[dict]:
    """Cost and latency per question type (route) for the dashboard."""
    with db.connect() as conn:
        return conn.execute(
            """
            SELECT route,
                   count(*)                                                   AS n,
                   percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_s)    AS latency_p50_s,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_s)    AS latency_p95_s,
                   avg(cost_usd)::float                                       AS cost_avg_usd,
                   avg(n_llm_calls)::float                                    AS llm_calls_avg,
                   avg(abstained::int)::float                                 AS abstain_rate,
                   avg(used_web::int)::float                                  AS web_rate
            FROM traces
            WHERE created_at > now() - make_interval(days => %s) AND NOT cached
            GROUP BY route ORDER BY route
            """,
            (days,),
        ).fetchall()
