"""Three-stage retrieval: wide hybrid search -> metadata filter -> cross-encoder rerank.

Modes exist so each stage can be measured on its own:
    dense          embedding search only (plain RAG baseline)
    hybrid         BM25 + embeddings fused with reciprocal rank fusion
    hybrid_rerank  hybrid, then a cross-encoder re-scores the candidates and keeps the top k
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from qdrant_client import models as qm

from paperqa import db
from paperqa.config import get_settings
from paperqa.ingest.indexer import DENSE, SPARSE, client
from paperqa.models import reranker

Mode = Literal["dense", "hybrid", "hybrid_rerank"]


@dataclass
class Filters:
    year_from: int | None = None
    year_to: int | None = None
    authors: list[str] = field(default_factory=list)  # matched loosely against the paper table
    categories: list[str] = field(default_factory=list)
    arxiv_ids: list[str] = field(default_factory=list)

    def empty(self) -> bool:
        return not (self.year_from or self.year_to or self.authors or self.categories or self.arxiv_ids)


@dataclass
class Passage:
    chunk_id: str
    arxiv_id: str
    title: str
    section_path: list[str]
    kind: str
    text: str
    year: int
    score: float
    ord: int = 0
    section_idx: int = 0
    before: str | None = None
    after: str | None = None
    source: str = "paper"  # paper | web

    @property
    def location(self) -> str:
        return f"{self.title} (arXiv:{self.arxiv_id}) - {' > '.join(self.section_path)}"

    def context(self) -> str:
        """Text given to the model: the chunk plus its neighbours from the same section."""
        parts = [p for p in (self.before, self.text, self.after) if p]
        return "\n".join(parts)


def _author_ids(names: list[str]) -> list[str]:
    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT arxiv_id FROM papers
            WHERE EXISTS (SELECT 1 FROM unnest(authors) a WHERE a ILIKE ANY(%s))
            """,
            ([f"%{n}%" for n in names],),
        ).fetchall()
    return [r["arxiv_id"] for r in rows]


def build_filter(f: Filters | None) -> qm.Filter | None:
    if f is None or f.empty():
        return None
    must: list = []
    if f.year_from or f.year_to:
        must.append(qm.FieldCondition(key="year", range=qm.Range(gte=f.year_from, lte=f.year_to)))
    if f.categories:
        must.append(qm.FieldCondition(key="categories", match=qm.MatchAny(any=f.categories)))
    ids = list(f.arxiv_ids)
    if f.authors:
        author_ids = _author_ids(f.authors)
        ids = [i for i in ids if i in author_ids] if ids else author_ids
        ids = ids or ["__none__"]  # named author not in corpus -> no results, not unfiltered results
    if ids:
        must.append(qm.FieldCondition(key="arxiv_id", match=qm.MatchAny(any=ids)))
    return qm.Filter(must=must)


def _to_passage(point) -> Passage:
    p = point.payload
    return Passage(
        chunk_id=p["chunk_id"],
        arxiv_id=p["arxiv_id"],
        title=p["title"],
        section_path=p["section_path"],
        kind=p["kind"],
        text=p["text"],
        year=p["year"],
        score=point.score,
        ord=p["ord"],
        section_idx=p["section_idx"],
    )


class Retriever:
    def __init__(self) -> None:
        self.qc = client()
        self.collection = get_settings().qdrant_collection

    def _dense_vec(self, query: str) -> list[float]:
        from paperqa.tools.embed_cache import dense_query  # bounded LRU: repeated queries skip the model

        prefix = get_settings().dense_query_prefix
        return list(dense_query(prefix + query))

    def _sparse_vec(self, query: str) -> qm.SparseVector:
        from paperqa.tools.embed_cache import sparse_query  # bounded LRU: repeated queries skip the model

        indices, values = sparse_query(query)
        return qm.SparseVector(indices=list(indices), values=list(values))

    def candidates(self, query: str, mode: Mode, flt: qm.Filter | None, limit: int) -> list[Passage]:
        if mode == "dense":
            res = self.qc.query_points(
                self.collection, query=self._dense_vec(query), using=DENSE,
                query_filter=flt, limit=limit, with_payload=True,
            )
        else:
            res = self.qc.query_points(
                self.collection,
                prefetch=[
                    qm.Prefetch(query=self._dense_vec(query), using=DENSE, filter=flt, limit=limit),
                    qm.Prefetch(query=self._sparse_vec(query), using=SPARSE, filter=flt, limit=limit),
                ],
                query=qm.FusionQuery(fusion=qm.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        return [_to_passage(p) for p in res.points]

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        if not passages:
            return passages
        docs = [f"{p.title}\n{' > '.join(p.section_path)}\n{p.text}" for p in passages]
        scores = list(reranker().rerank(query, docs))
        for p, s in zip(passages, scores):
            p.score = float(s)
        return sorted(passages, key=lambda p: p.score, reverse=True)

    def expand(self, passages: list[Passage]) -> list[Passage]:
        with db.connect() as conn:
            for p in passages:
                if p.kind == "text":
                    n = db.neighbours(conn, p.arxiv_id, p.ord, p.section_idx)
                    p.before, p.after = n["before"], n["after"]
        return passages

    def search(
        self,
        query: str,
        mode: Mode = "hybrid_rerank",
        filters: Filters | None = None,
        k: int = 5,
        n_candidates: int = 30,
        expand: bool = True,
    ) -> list[Passage]:
        flt = build_filter(filters)
        wide = n_candidates if mode == "hybrid_rerank" else k
        found = self.candidates(query, mode, flt, wide)
        if mode == "hybrid_rerank":
            found = self.rerank(query, found)
        found = found[:k]
        return self.expand(found) if expand else found
