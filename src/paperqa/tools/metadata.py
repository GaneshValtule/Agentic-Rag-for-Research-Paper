"""Structured queries over the papers table (no text-to-SQL).

The agent fills a `MetadataQuery` from the question; this module turns it into a fixed,
fully parameterized SQL statement. User-supplied values only ever travel as bind
parameters, and LIKE wildcards in them are escaped, so a value can never change the query.

Only papers with status = 'indexed' are visible, so metadata answers agree with what
retrieval can cite.

Database errors propagate (psycopg.Error): an empty list always means "no matching papers",
never "the query failed".
"""

from __future__ import annotations

from dataclasses import dataclass, field

from paperqa import db

MAX_LIMIT = 100
MAX_TERMS = 10  # per list, to bound query size
MAX_TERM_LEN = 200


@dataclass
class MetadataQuery:
    year_from: int | None = None
    year_to: int | None = None
    authors: list[str] = field(default_factory=list)     # any of them, case-insensitive substring
    categories: list[str] = field(default_factory=list)  # any of them, exact arXiv category (e.g. cs.CL)
    keywords: list[str] = field(default_factory=list)    # all of them, in title or abstract
    title_keywords: list[str] = field(default_factory=list)  # all of them, in the title only
    limit: int = 20


def _like(term: str) -> str:
    """ILIKE pattern matching `term` as a literal substring."""
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def _terms(values: list[str] | None) -> list[str]:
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


def _where(q: MetadataQuery) -> tuple[str, list]:
    clauses = ["status = 'indexed'"]
    params: list = []
    year_from, year_to = _year(q.year_from), _year(q.year_to)
    if year_from is not None:
        clauses.append("published >= make_date(%s::int, 1, 1)")
        params.append(year_from)
    if year_to is not None:
        clauses.append("published < make_date(%s::int + 1, 1, 1)")
        params.append(year_to)
    authors = _terms(q.authors)
    if authors:
        clauses.append("EXISTS (SELECT 1 FROM unnest(authors) AS a WHERE a ILIKE ANY(%s))")
        params.append([_like(a) for a in authors])
    categories = _terms(q.categories)
    if categories:
        clauses.append("categories && %s::text[]")
        params.append(categories)
    for kw in _terms(q.keywords):
        clauses.append("(title ILIKE %s OR abstract ILIKE %s)")
        params.extend([_like(kw), _like(kw)])
    for kw in _terms(getattr(q, "title_keywords", [])):
        clauses.append("title ILIKE %s")
        params.append(_like(kw))
    return " AND ".join(clauses), params


def _limit(n) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        n = 20
    return min(max(n, 1), MAX_LIMIT)


def query_papers(q: MetadataQuery) -> list[dict]:
    """Matching indexed papers, newest first: arxiv_id, title, authors, published (ISO date),
    categories, abstract."""
    where, params = _where(q)
    sql = (
        "SELECT arxiv_id, title, authors, published, categories, abstract FROM papers "
        f"WHERE {where} ORDER BY published DESC, arxiv_id DESC LIMIT %s"
    )
    with db.connect() as conn:
        rows = conn.execute(sql, [*params, _limit(q.limit)]).fetchall()
    return [
        {
            "arxiv_id": r["arxiv_id"],
            "title": r["title"],
            "authors": list(r["authors"] or []),
            "published": r["published"].isoformat(),
            "categories": list(r["categories"] or []),
            "abstract": r["abstract"],
        }
        for r in rows
    ]


def count_papers(q: MetadataQuery) -> int:
    """Number of indexed papers matching `q` (ignores `limit`)."""
    where, params = _where(q)
    with db.connect() as conn:
        row = conn.execute(f"SELECT count(*) AS n FROM papers WHERE {where}", params).fetchone()
    return int(row["n"])
