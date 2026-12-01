"""SQLite (bundle meta.sqlite) versions of the paper-metadata queries.

`query_papers` / `count_papers` mirror paperqa.tools.metadata (same MetadataQuery, same filters,
ordering and output); `search_papers` mirrors paperqa.api.store.search_papers for GET /papers.
Every user value is a bind parameter; ILIKE is the registered `ilike()` function with Postgres
semantics, and LIKE wildcards in user values are escaped exactly as the Postgres versions do.
The bundle only holds indexed papers, so no status filter is needed.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date

from paperqa.serverless.bundle import get_bundle

# Same limits as paperqa.tools.metadata (kept local so this module never imports psycopg).
MAX_LIMIT = 100
MAX_TERMS = 10
MAX_TERM_LEN = 200


def _metadata_query_cls():
    try:
        from paperqa.tools.metadata import MetadataQuery
    except Exception:  # noqa: BLE001 - psycopg missing in a slim package
        from dataclasses import dataclass, field

        @dataclass
        class MetadataQuery:  # type: ignore[no-redef]
            year_from: int | None = None
            year_to: int | None = None
            authors: list[str] = field(default_factory=list)
            categories: list[str] = field(default_factory=list)
            keywords: list[str] = field(default_factory=list)
            title_keywords: list[str] = field(default_factory=list)
            date_from: str | None = None
            date_to: str | None = None
            limit: int = 20
    return MetadataQuery


def _like(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _terms(values) -> list[str]:
    out = []
    for v in values or []:
        v = str(v).strip()[:MAX_TERM_LEN]
        if v and v not in out:
            out.append(v)
    return out[:MAX_TERMS]


def _year(y) -> int | None:
    if y is None or y == "":
        return None
    y = int(y)
    return min(max(y, 1), 9998)


def _date(y: int) -> str:
    return f"{y:04d}-01-01"


def _iso(d) -> str | None:
    try:
        return date.fromisoformat(str(d)[:10]).isoformat() if d else None
    except ValueError:
        return None


def _where(q) -> tuple[str, list]:
    clauses = ["1 = 1"]
    params: list = []
    year_from, year_to = _year(q.year_from), _year(q.year_to)
    if year_from is not None:
        clauses.append("published >= ?")
        params.append(_date(year_from))
    if year_to is not None:
        clauses.append("published < ?")
        params.append(_date(year_to + 1))
    d_from, d_to = _iso(getattr(q, "date_from", None)), _iso(getattr(q, "date_to", None))
    if d_from is not None:
        clauses.append("substr(published, 1, 10) >= ?")
        params.append(d_from)
    if d_to is not None:
        clauses.append("substr(published, 1, 10) <= ?")
        params.append(d_to)
    authors = _terms(q.authors)
    if authors:
        clauses.append(
            "EXISTS (SELECT 1 FROM json_each(papers.authors) a WHERE "
            + " OR ".join("ilike(a.value, ?)" for _ in authors) + ")"
        )
        params.extend(_like(a) for a in authors)
    categories = _terms(q.categories)
    if categories:
        clauses.append(
            "EXISTS (SELECT 1 FROM json_each(papers.categories) c WHERE c.value IN ("
            + ",".join("?" * len(categories)) + "))"
        )
        params.extend(categories)
    for kw in _terms(q.keywords):
        clauses.append("(ilike(title, ?) OR ilike(abstract, ?))")
        params.extend([_like(kw), _like(kw)])
    for kw in _terms(getattr(q, "title_keywords", [])):
        clauses.append("ilike(title, ?)")
        params.append(_like(kw))
    return " AND ".join(clauses), params


def _limit(n) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 20
    return min(max(n, 1), MAX_LIMIT)


def _conn(conn: sqlite3.Connection | None) -> sqlite3.Connection:
    return conn if conn is not None else get_bundle().db()


def query_papers(q, conn: sqlite3.Connection | None = None) -> list[dict]:
    """Matching papers, newest first: arxiv_id, title, authors, published (ISO date), categories, abstract."""
    where, params = _where(q)
    sql = (
        "SELECT arxiv_id, title, authors, published, categories, abstract FROM papers "
        f"WHERE {where} ORDER BY published DESC, arxiv_id DESC LIMIT ?"
    )
    rows = _conn(conn).execute(sql, [*params, _limit(q.limit)]).fetchall()
    return [
        {
            "arxiv_id": r["arxiv_id"],
            "title": r["title"],
            "authors": list(json.loads(r["authors"] or "[]")),
            "published": r["published"],
            "categories": list(json.loads(r["categories"] or "[]")),
            "abstract": r["abstract"],
        }
        for r in rows
    ]


def count_papers(q, conn: sqlite3.Connection | None = None) -> int:
    where, params = _where(q)
    return int(_conn(conn).execute(f"SELECT count(*) AS n FROM papers WHERE {where}", params).fetchone()["n"])


def date_counts(q, top: int = 10, fewest: bool = False, conn: sqlite3.Connection | None = None) -> list[dict]:
    """Publication dates with the most (or fewest) matching papers (as paperqa.tools.metadata)."""
    where, params = _where(q)
    rows = _conn(conn).execute(
        f"SELECT substr(published, 1, 10) AS d, count(*) AS n FROM papers WHERE {where} "
        "GROUP BY d ORDER BY n " + ("ASC" if fewest else "DESC") + ", d DESC LIMIT ?", [*params, _limit(top)]).fetchall()
    return [{"date": r["d"], "n": int(r["n"])} for r in rows]


def search_papers(q: str | None = None, year: int | None = None, author: str | None = None,
                  category: str | None = None, limit: int = 20, offset: int = 0,
                  conn: sqlite3.Connection | None = None) -> dict:
    """GET /papers, same output as paperqa.api.store.search_papers."""
    where, params = ["1 = 1"], []
    if q:
        where.append("(ilike(title, ?) OR ilike(abstract, ?) OR arxiv_id = ?)")
        params += [_like(q), _like(q), q]
    if year:
        where.append("published >= ? AND published < ?")
        params += [_date(int(year)), _date(int(year) + 1)]
    if author:
        where.append("EXISTS (SELECT 1 FROM json_each(papers.authors) a WHERE ilike(a.value, ?))")
        params.append(_like(author))
    if category:
        where.append("(EXISTS (SELECT 1 FROM json_each(papers.categories) c WHERE c.value = ?) "
                     "OR primary_category = ?)")
        params += [category, category]
    clause = " AND ".join(where)
    c = _conn(conn)
    total = c.execute(f"SELECT count(*) AS n FROM papers WHERE {clause}", params).fetchone()["n"]
    rows = c.execute(
        f"""
        SELECT arxiv_id, version, title, authors, abstract, primary_category, categories,
               published, updated, pdf_url
        FROM papers WHERE {clause}
        ORDER BY published DESC, arxiv_id
        LIMIT ? OFFSET ?
        """,
        params + [limit, offset],
    ).fetchall()
    items = []
    for r in rows:
        d = dict(r)
        d["authors"] = json.loads(d["authors"] or "[]")
        d["categories"] = json.loads(d["categories"] or "[]")
        d["abs_url"] = f"https://arxiv.org/abs/{d['arxiv_id']}"
        items.append(d)
    return {"total": total, "limit": limit, "offset": offset, "items": items}


MetadataQuery = _metadata_query_cls()
