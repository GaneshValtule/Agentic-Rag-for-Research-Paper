"""Bounded in-process LRU cache of query embeddings, so repeated (or retried) queries skip
the embedding models. Values are immutable tuples; callers build fresh lists/vectors."""

from __future__ import annotations

from functools import lru_cache

from paperqa.models import dense, sparse

MAXSIZE = 2048


@lru_cache(maxsize=MAXSIZE)
def dense_query(text: str) -> tuple[float, ...]:
    """Dense embedding of `text` (already including any query prefix)."""
    return tuple(float(x) for x in next(iter(dense().query_embed(text))))


@lru_cache(maxsize=MAXSIZE)
def sparse_query(text: str) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """(indices, values) of the sparse BM25 query embedding of `text`."""
    s = next(iter(sparse().query_embed(text)))
    return tuple(int(i) for i in s.indices), tuple(float(v) for v in s.values)


def clear() -> None:
    dense_query.cache_clear()
    sparse_query.cache_clear()
