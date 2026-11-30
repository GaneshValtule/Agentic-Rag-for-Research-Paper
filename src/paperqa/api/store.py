"""Read-only SQL for the API: corpus browsing and dashboard totals. All queries are parameterized."""

from __future__ import annotations

from paperqa import db


def _like(s: str) -> str:
    """ILIKE pattern that matches `s` literally (user input cannot inject wildcards)."""
    return "%" + s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def search_papers(q: str | None = None, year: int | None = None, author: str | None = None,
                  category: str | None = None, limit: int = 20, offset: int = 0) -> dict:
    where, params = ["status = 'indexed'"], []
    if q:
        where.append("(title ILIKE %s OR abstract ILIKE %s OR arxiv_id = %s)")
        params += [_like(q), _like(q), q]
    if year:
        where.append("published >= make_date(%s, 1, 1) AND published < make_date(%s, 1, 1)")
        params += [year, year + 1]
    if author:
        where.append("EXISTS (SELECT 1 FROM unnest(authors) AS a WHERE a ILIKE %s)")
        params.append(_like(author))
    if category:
        where.append("(%s = ANY(categories) OR primary_category = %s)")
        params += [category, category]
    clause = " AND ".join(where)
    with db.connect() as conn:
        total = conn.execute(f"SELECT count(*) AS n FROM papers WHERE {clause}", params).fetchone()["n"]
        rows = conn.execute(
            f"""
            SELECT arxiv_id, version, title, authors, abstract, primary_category, categories,
                   published, updated, pdf_url
            FROM papers WHERE {clause}
            ORDER BY published DESC, arxiv_id
            LIMIT %s OFFSET %s
            """,
            params + [limit, offset],
        ).fetchall()
    items = []
    for r in rows:
        r = dict(r)
        r["published"] = r["published"].isoformat()
        r["updated"] = r["updated"].isoformat()
        r["abs_url"] = f"https://arxiv.org/abs/{r['arxiv_id']}"
        items.append(r)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


def trace_totals(days: int) -> dict:
    with db.connect() as conn:
        row = conn.execute(
            """
            SELECT count(*)                                                       AS questions,
                   count(*) FILTER (WHERE NOT cached)                             AS answered,
                   avg(cost_usd) FILTER (WHERE NOT cached)::float                 AS cost_avg_usd,
                   coalesce(sum(cost_usd), 0)::float                              AS cost_total_usd,
                   percentile_cont(0.5)  WITHIN GROUP (ORDER BY latency_s) FILTER (WHERE NOT cached) AS latency_p50_s,
                   percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_s) FILTER (WHERE NOT cached) AS latency_p95_s,
                   avg(cached::int)::float                                        AS cache_hit_rate,
                   avg(abstained::int)::float                                     AS abstain_rate,
                   avg(used_web::int)::float                                      AS web_rate
            FROM traces
            WHERE created_at > now() - make_interval(days => %s)
            """,
            (days,),
        ).fetchone()
    return dict(row)


def recent_traces(days: int, limit: int = 20) -> list[dict]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT trace_id, created_at, question, route, abstained, used_web, cached,
                   latency_s, cost_usd, n_llm_calls
            FROM traces
            WHERE created_at > now() - make_interval(days => %s)
            ORDER BY created_at DESC LIMIT %s
            """,
            (days, limit),
        ).fetchall()
    return [{**r, "created_at": r["created_at"].isoformat()} for r in rows]
