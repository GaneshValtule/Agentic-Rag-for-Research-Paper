"""Answer cache in Postgres: the same question, under the same agent config and the same
corpus, reuses the stored answer for `answer_cache_ttl_hours`.

Key = sha256(normalized question | config_key | corpus version). The corpus version is
derived from the indexed papers (count, newest id, sum of indexed versions), so indexing a
new paper or a new paper version invalidates every cached answer.

The cache is an optimisation only: every database error is logged and treated as a miss
(get) or a no-op (put). A TTL <= 0 disables the cache.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re

from psycopg.types.json import Jsonb

from paperqa import db
from paperqa.config import get_settings

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS answer_cache (
    cache_key       TEXT PRIMARY KEY,
    question        TEXT NOT NULL,
    config_key      TEXT NOT NULL,
    corpus_version  TEXT NOT NULL,
    result          JSONB NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    hits            INT NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS answer_cache_created_idx ON answer_cache (created_at);
"""

_ready = False
_WS = re.compile(r"\s+")
_TRAILING = re.compile(r"[\s?.!,;:]+$")


def normalize_question(question: str) -> str:
    """Lowercase, collapse whitespace, strip trailing punctuation."""
    q = _WS.sub(" ", (question or "").lower()).strip()
    return _TRAILING.sub("", q)


def _ensure_table(conn) -> None:
    global _ready
    if _ready:
        return
    try:
        conn.execute(_SCHEMA)
        conn.commit()
    except Exception:  # noqa: BLE001 - concurrent CREATE ... IF NOT EXISTS can race
        conn.rollback()
        conn.execute("SELECT 1 FROM answer_cache LIMIT 0")  # raises if it really does not exist
    _ready = True


def corpus_version(conn) -> str:
    row = conn.execute(
        """
        SELECT count(*) AS n, coalesce(max(arxiv_id), '') AS newest,
               coalesce(sum(coalesce(indexed_version, version)), 0) AS versions
        FROM papers WHERE status = 'indexed'
        """
    ).fetchone()
    return f"{row['n']}:{row['newest']}:{row['versions']}"


def cache_key(question: str, config_key: str, corpus: str) -> str:
    raw = "\x1f".join((normalize_question(question), config_key or "", corpus))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _dumps(obj) -> str:
    return json.dumps(obj, default=str)


def _ttl_hours() -> float:
    return float(get_settings().answer_cache_ttl_hours)


def get_answer(question: str, config_key: str) -> dict | None:
    """The cached result dict for this question/config/corpus, or None (miss, expired, error)."""
    ttl = _ttl_hours()
    if ttl <= 0 or not normalize_question(question):
        return None
    try:
        with db.connect() as conn:
            _ensure_table(conn)
            key = cache_key(question, config_key, corpus_version(conn))
            row = conn.execute(
                """
                UPDATE answer_cache SET hits = hits + 1
                WHERE cache_key = %s AND created_at > now() - make_interval(secs => %s)
                RETURNING result
                """,
                (key, ttl * 3600.0),
            ).fetchone()
        return dict(row["result"]) if row else None
    except Exception as e:  # noqa: BLE001
        log.warning("answer cache read failed: %s: %s", type(e).__name__, e)
        return None


def put_answer(question: str, config_key: str, result: dict) -> None:
    """Store `result` (must be JSON-serialisable) for this question/config/corpus."""
    ttl = _ttl_hours()
    if ttl <= 0 or not normalize_question(question):
        return
    try:
        with db.connect() as conn:
            _ensure_table(conn)
            corpus = corpus_version(conn)
            key = cache_key(question, config_key, corpus)
            conn.execute(
                """
                INSERT INTO answer_cache (cache_key, question, config_key, corpus_version, result)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (cache_key) DO UPDATE SET
                    result = EXCLUDED.result, created_at = now(), hits = 0
                """,
                (key, question, config_key or "", corpus, Jsonb(result, dumps=_dumps)),
            )
            # Opportunistic cleanup of expired rows.
            conn.execute(
                "DELETE FROM answer_cache WHERE created_at < now() - make_interval(secs => %s)",
                (ttl * 3600.0,),
            )
    except Exception as e:  # noqa: BLE001
        log.warning("answer cache write failed: %s: %s", type(e).__name__, e)
