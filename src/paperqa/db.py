"""Postgres: paper metadata (some questions are answered from metadata alone) and chunk records.

Chunk rows mirror what is in Qdrant. They give us hash-based change detection and
neighbour lookup for context expansion without scanning the vector store.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from paperqa.config import get_settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    arxiv_id          TEXT PRIMARY KEY,
    version           INT NOT NULL,
    title             TEXT NOT NULL,
    authors           TEXT[] NOT NULL,
    abstract          TEXT NOT NULL,
    primary_category  TEXT,
    categories        TEXT[] NOT NULL,
    published         DATE NOT NULL,
    updated           DATE NOT NULL,
    pdf_url           TEXT NOT NULL,
    refs              JSONB,          -- bibliography, stripped from the searchable text
    parse_stats       JSONB,          -- counts of sections/tables/equations/figures found
    status            TEXT NOT NULL DEFAULT 'new',   -- new | downloaded | parsed | indexed | failed
    error             TEXT,
    indexed_version   INT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS papers_published_idx ON papers (published);
CREATE INDEX IF NOT EXISTS papers_authors_idx ON papers USING GIN (authors);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id      UUID PRIMARY KEY,
    arxiv_id      TEXT NOT NULL REFERENCES papers(arxiv_id) ON DELETE CASCADE,
    ord           INT NOT NULL,          -- position within the paper
    section_idx   INT NOT NULL,          -- which section the chunk belongs to (for neighbour lookup)
    section_path  TEXT[] NOT NULL,
    kind          TEXT NOT NULL,         -- text | table | figure
    text          TEXT NOT NULL,
    text_hash     TEXT NOT NULL,
    n_tokens      INT NOT NULL,
    has_equation  BOOLEAN NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS chunks_paper_idx ON chunks (arxiv_id, ord);
"""


@contextmanager
def connect() -> Iterator[psycopg.Connection]:
    with psycopg.connect(get_settings().postgres_dsn, row_factory=dict_row) as conn:
        yield conn


def init_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


def upsert_paper(conn: psycopg.Connection, p: dict) -> None:
    """Insert or refresh metadata. A new arXiv version resets status so the paper is re-processed."""
    conn.execute(
        """
        INSERT INTO papers (arxiv_id, version, title, authors, abstract, primary_category,
                            categories, published, updated, pdf_url)
        VALUES (%(arxiv_id)s, %(version)s, %(title)s, %(authors)s, %(abstract)s,
                %(primary_category)s, %(categories)s, %(published)s, %(updated)s, %(pdf_url)s)
        ON CONFLICT (arxiv_id) DO UPDATE SET
            version = EXCLUDED.version, title = EXCLUDED.title, authors = EXCLUDED.authors,
            abstract = EXCLUDED.abstract, primary_category = EXCLUDED.primary_category,
            categories = EXCLUDED.categories, updated = EXCLUDED.updated, pdf_url = EXCLUDED.pdf_url,
            status = CASE WHEN papers.version <> EXCLUDED.version THEN 'new' ELSE papers.status END
        """,
        p,
    )


def known_ids(conn: psycopg.Connection) -> set[str]:
    return {r["arxiv_id"] for r in conn.execute("SELECT arxiv_id FROM papers")}


def papers_with_status(conn: psycopg.Connection, *statuses: str) -> list[dict]:
    return conn.execute(
        "SELECT * FROM papers WHERE status = ANY(%s) ORDER BY published DESC", (list(statuses),)
    ).fetchall()


def set_status(conn: psycopg.Connection, arxiv_id: str, status: str, error: str | None = None) -> None:
    conn.execute(
        "UPDATE papers SET status = %s, error = %s WHERE arxiv_id = %s", (status, error, arxiv_id)
    )


def save_parse(conn: psycopg.Connection, arxiv_id: str, refs: list[dict], stats: dict) -> None:
    conn.execute(
        "UPDATE papers SET refs = %s, parse_stats = %s WHERE arxiv_id = %s",
        (Jsonb(refs), Jsonb(stats), arxiv_id),
    )


def chunk_hashes(conn: psycopg.Connection, arxiv_id: str) -> dict[str, str]:
    rows = conn.execute(
        "SELECT chunk_id::text AS id, text_hash FROM chunks WHERE arxiv_id = %s", (arxiv_id,)
    )
    return {r["id"]: r["text_hash"] for r in rows}


def replace_chunks(conn: psycopg.Connection, arxiv_id: str, chunks: list[dict]) -> None:
    conn.execute("DELETE FROM chunks WHERE arxiv_id = %s", (arxiv_id,))
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (chunk_id, arxiv_id, ord, section_idx, section_path, kind, text,
                                text_hash, n_tokens, has_equation)
            VALUES (%(chunk_id)s, %(arxiv_id)s, %(ord)s, %(section_idx)s, %(section_path)s,
                    %(kind)s, %(text)s, %(text_hash)s, %(n_tokens)s, %(has_equation)s)
            """,
            chunks,
        )


def neighbours(conn: psycopg.Connection, arxiv_id: str, ord_: int, section_idx: int) -> dict:
    """The text chunks just before and after a chunk, within the same section."""
    rows = conn.execute(
        """
        SELECT ord, text FROM chunks
        WHERE arxiv_id = %s AND section_idx = %s AND kind = 'text' AND ord IN (%s, %s)
        """,
        (arxiv_id, section_idx, ord_ - 1, ord_ + 1),
    ).fetchall()
    by_ord = {r["ord"]: r["text"] for r in rows}
    return {"before": by_ord.get(ord_ - 1), "after": by_ord.get(ord_ + 1)}
