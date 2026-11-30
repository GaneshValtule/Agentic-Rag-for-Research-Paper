"""In-process retrieval over the bundle: same interface and output as `paperqa.retrieval.search`.

    dense          cosine over the (float16/int8) matrix with numpy == Qdrant exact search
    hybrid         dense + BM25 (Qdrant IDF modifier replicated) fused with Qdrant's RRF
                   (score = sum 1 / (position0 + 2), lib/segment/src/common/reciprocal_rank_fusion.rs)
    hybrid_rerank  hybrid, then the fastembed cross-encoder re-scores the candidates

Filters are applied as a row mask *before* ranking, like Qdrant's filtered prefetch. IDF stats are
collection-wide (not filtered), as in Qdrant. Context expansion reads meta.sqlite.

`Filters` and `Passage` are defined here (identical fields to paperqa.retrieval.search) so this
module never imports qdrant_client; in serverless mode it is installed as
`paperqa.retrieval.search` (see paperqa.serverless.activate).
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Literal

import numpy as np

from paperqa.serverless.bundle import Bundle, get_bundle

Mode = Literal["dense", "hybrid", "hybrid_rerank"]
RRF_K = np.float32(2.0)  # Qdrant RFF_RANKING_K
_BLOCK = 16384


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


# ----------------------------------------------------------------------------- models


def _cache_dir() -> str:
    from paperqa.config import get_settings

    return os.environ.get("FASTEMBED_CACHE_PATH") or str(get_settings().model_cache_dir)


def _model_kwargs(bundle: Bundle | None, name: str, kind: str = "dense") -> dict:
    kw: dict = {"cache_dir": _cache_dir()}
    if kind in ("dense", "rerank") and os.environ.get("ONNX_MEM_ARENA", "0") != "1":
        # onnxruntime's CPU arena keeps the peak activation memory reserved forever; without it
        # RSS falls back after each call (needed to fit 1536 MB). ~5% slower inference.
        kw["enable_cpu_mem_arena"] = False
    d = bundle.model_dir(name) if bundle is not None else None
    if d is not None:
        kw["specific_model_path"] = str(d)  # shipped in the bundle: no Hugging Face at cold start
    threads = os.environ.get("ONNX_THREADS")
    if threads:
        kw["threads"] = int(threads)
    return kw


_model_lock = threading.Lock()
_models: dict[tuple, object] = {}


def _model(kind: str, name: str, bundle: Bundle | None):
    key = (kind, name, str(bundle.path) if bundle else None)
    m = _models.get(key)
    if m is not None:
        return m
    with _model_lock:
        m = _models.get(key)
        if m is None:
            if kind == "dense":
                from fastembed import TextEmbedding as cls
            elif kind == "sparse":
                from fastembed import SparseTextEmbedding as cls
            else:
                from fastembed.rerank.cross_encoder import TextCrossEncoder as cls
            m = _models[key] = cls(name, **_model_kwargs(bundle, name, kind))
    return m


class _LRU:
    def __init__(self, size: int = 2048):
        self.size, self.d, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, k):
        with self.lock:
            if k in self.d:
                self.d.move_to_end(k)
                return self.d[k]
        return None

    def put(self, k, v):
        with self.lock:
            self.d[k] = v
            self.d.move_to_end(k)
            while len(self.d) > self.size:
                self.d.popitem(last=False)


# ----------------------------------------------------------------------------- retriever


def _rerank_model_name(bundle: Bundle) -> str:
    """RERANK_MODEL (env / settings); falls back to the model shipped in the bundle."""
    from paperqa.config import get_settings

    return os.environ.get("RERANK_MODEL") or get_settings().rerank_model or bundle.manifest["models"]["rerank"]


class EmbeddedRetriever:
    def __init__(self, bundle: Bundle | None = None) -> None:
        self.b = bundle or get_bundle()
        m = self.b.manifest["models"]
        self.dense_model = m["dense"]
        self.sparse_model = m["sparse"]
        self.query_prefix = m.get("dense_query_prefix", "")
        self.rerank_model = _rerank_model_name(self.b)
        self._dcache, self._scache = _LRU(), _LRU()
        self.last_timings: dict[str, float] = {}

    # --- query encoding
    def _dense_vec(self, query: str) -> np.ndarray:
        text = self.query_prefix + query
        v = self._dcache.get(text)
        if v is None:
            v = np.asarray(next(iter(_model("dense", self.dense_model, self.b).query_embed(text))), dtype=np.float32)
            self._dcache.put(text, v)
        return v

    def _sparse_vec(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        v = self._scache.get(query)
        if v is None:
            s = next(iter(_model("sparse", self.sparse_model, self.b).query_embed(query)))
            v = (np.asarray(s.indices, dtype=np.int64), np.asarray(s.values, dtype=np.float32))
            self._scache.put(query, v)
        return v

    # --- filters
    def _author_ids(self, names: list[str]) -> list[str]:
        pats = [f"%{n}%" for n in names]
        rows = self.b.db().execute(
            f"""
            SELECT arxiv_id FROM papers
            WHERE EXISTS (SELECT 1 FROM json_each(papers.authors) a
                          WHERE {' OR '.join('ilike(a.value, ?)' for _ in pats)})
            """,
            pats,
        ).fetchall()
        return [r["arxiv_id"] for r in rows]

    def mask(self, f: Filters | None) -> np.ndarray | None:
        """Boolean row mask equivalent to search.build_filter, or None for no filter."""
        if f is None or f.empty():
            return None
        b = self.b
        m = np.ones(b.n_chunks, dtype=bool)
        if f.year_from or f.year_to:
            if f.year_from is not None:
                m &= b.chunk_year >= int(f.year_from)
            if f.year_to is not None:
                m &= b.chunk_year <= int(f.year_to)
        if f.categories:
            want = set(f.categories)
            ok = np.array([bool(c & want) for c in b.paper_categories], dtype=bool)
            m &= ok[b.chunk_paper] if len(ok) else False
        ids = list(f.arxiv_ids)
        if f.authors:
            author_ids = self._author_ids(f.authors)
            ids = [i for i in ids if i in author_ids] if ids else author_ids
            ids = ids or ["__none__"]
        if ids:
            want_ids = set(ids)
            ok = np.array([pid in want_ids for pid in b.paper_ids], dtype=bool)
            m &= ok[b.chunk_paper] if len(ok) else False
        return m

    # --- ranking
    @staticmethod
    def _top(scores: np.ndarray, valid: np.ndarray | None, limit: int) -> np.ndarray:
        """Row ids of the `limit` best scores (desc; ties by row id) among valid rows."""
        if valid is not None:
            rows = np.flatnonzero(valid)
            sc = scores[rows]
        else:
            rows, sc = None, scores
        if limit <= 0 or sc.size == 0:
            return np.zeros(0, dtype=np.int64)
        if sc.size > limit:
            part = np.argpartition(-sc, limit - 1)[:limit]
        else:
            part = np.arange(sc.size)
        idx = part[np.lexsort((part, -sc[part]))]
        return (rows[idx] if rows is not None else idx).astype(np.int64)

    def dense_scores(self, qv: np.ndarray) -> np.ndarray:
        mat, out = self.b.dense, np.empty(self.b.n_chunks, dtype=np.float32)
        scale = self.b.dense_scale
        for i in range(0, mat.shape[0], _BLOCK):
            blk = np.asarray(mat[i:i + _BLOCK], dtype=np.float32)
            out[i:i + _BLOCK] = blk @ qv
        if scale:
            out *= np.float32(scale)
        return out

    def dense_search(self, query: str, mask: np.ndarray | None, limit: int) -> tuple[np.ndarray, np.ndarray]:
        qv = self._dense_vec(query)
        nrm = float(np.linalg.norm(qv))
        qv = qv / nrm if nrm else qv  # Qdrant normalises cosine queries
        sc = self.dense_scores(qv.astype(np.float32))
        rows = self._top(sc, mask, limit)
        return rows, sc[rows]

    def sparse_scores(self, query: str) -> tuple[np.ndarray, np.ndarray]:
        """(scores over all rows, bool rows touched) for the BM25 query, Qdrant-IDF weighted."""
        b = self.b
        qi, qv = self._sparse_vec(query)
        scores = np.zeros(b.n_chunks, dtype=np.float32)
        touched = np.zeros(b.n_chunks, dtype=bool)
        if qi.size == 0 or b.sp_tokens.size == 0:
            return scores, touched
        pos = np.searchsorted(b.sp_tokens, qi)
        for t, w, p in zip(qi, qv, pos):
            if p >= b.sp_tokens.size or b.sp_tokens[p] != t:
                continue
            a, e = int(b.sp_ptr[p]), int(b.sp_ptr[p + 1])
            docs = b.sp_docs[a:e]
            scores[docs] += np.float32(w) * b.sp_idf[p] * b.sp_vals[a:e]
            touched[docs] = True
        return scores, touched

    def sparse_search(self, query: str, mask: np.ndarray | None, limit: int) -> tuple[np.ndarray, np.ndarray]:
        sc, touched = self.sparse_scores(query)
        valid = touched if mask is None else (touched & mask)
        rows = self._top(sc, valid, limit)
        return rows, sc[rows]

    @staticmethod
    def rrf(*ranked: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Qdrant RRF; ties (Qdrant leaves them unordered) broken by best position, then list order."""
        score: dict[int, np.float32] = {}
        best: dict[int, tuple[int, int]] = {}
        for li, rows in enumerate(ranked):
            for pos, r in enumerate(rows.tolist()):
                s = np.float32(1.0) / (np.float32(pos) + RRF_K)
                score[r] = np.float32(score.get(r, np.float32(0.0)) + s)
                if r not in best or (pos, li) < best[r]:
                    best[r] = (pos, li)
        order = sorted(score, key=lambda r: (-float(score[r]), best[r]))
        return np.array(order, dtype=np.int64), np.array([score[r] for r in order], dtype=np.float32)

    def _passages(self, rows: np.ndarray, scores: np.ndarray) -> list[Passage]:
        if rows.size == 0:
            return []
        ids = [int(r) for r in rows]
        q = ",".join("?" * len(ids))
        found = {
            r["row"]: r for r in self.b.db().execute(
                f"SELECT row, chunk_id, arxiv_id, title, section_path, kind, text, year, ord, section_idx "
                f"FROM chunks WHERE row IN ({q})", ids,
            )
        }
        out = []
        for r, s in zip(ids, scores.tolist()):
            c = found[r]
            out.append(Passage(
                chunk_id=c["chunk_id"], arxiv_id=c["arxiv_id"], title=c["title"],
                section_path=json.loads(c["section_path"]), kind=c["kind"], text=c["text"], year=c["year"],
                score=float(s), ord=c["ord"], section_idx=c["section_idx"],
            ))
        return out

    def candidates(self, query: str, mode: Mode, filters: Filters | None, limit: int) -> list[Passage]:
        t = self.last_timings
        t0 = time.perf_counter()
        mask = self.mask(filters)
        t["filter_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        self._dense_vec(query)
        t["embed_dense_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        drows, dsc = self.dense_search(query, mask, limit)
        t["dense_s"] = time.perf_counter() - t0
        if mode == "dense":
            return self._passages(drows, dsc)
        t0 = time.perf_counter()
        self._sparse_vec(query)
        t["embed_sparse_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        srows, _ = self.sparse_search(query, mask, limit)
        t["sparse_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        rows, sc = self.rrf(drows, srows)
        rows, sc = rows[:limit], sc[:limit]
        t["fuse_s"] = time.perf_counter() - t0
        return self._passages(rows, sc)

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        if not passages:
            return passages
        # Cross-encoder cost grows with passage length; RERANK_MAX_CHARS (0 = off) caps the text scored.
        cap = int(os.environ.get("RERANK_MAX_CHARS", "0"))
        docs = [f"{p.title}\n{' > '.join(p.section_path)}\n{p.text[:cap] if cap > 0 else p.text}"
                for p in passages]
        batch = int(os.environ.get("RERANK_BATCH", "8"))  # small batches bound peak memory
        scores = list(_model("rerank", self.rerank_model, self.b).rerank(query, docs, batch_size=batch))
        for p, s in zip(passages, scores):
            p.score = float(s)
        return sorted(passages, key=lambda p: p.score, reverse=True)

    def expand(self, passages: list[Passage]) -> list[Passage]:
        conn = self.b.db()
        for p in passages:
            if p.kind == "text":
                rows = conn.execute(
                    "SELECT ord, text FROM chunks WHERE arxiv_id = ? AND section_idx = ? AND kind = 'text' "
                    "AND ord IN (?, ?)", (p.arxiv_id, p.section_idx, p.ord - 1, p.ord + 1),
                ).fetchall()
                by_ord = {r["ord"]: r["text"] for r in rows}
                p.before, p.after = by_ord.get(p.ord - 1), by_ord.get(p.ord + 1)
        return passages

    def search(
        self,
        query: str,
        mode: Mode = "hybrid_rerank",
        filters: Filters | None = None,
        k: int = 5,
        n_candidates: int | None = None,
        expand: bool = True,
    ) -> list[Passage]:
        if n_candidates is None:
            n_candidates = int(os.environ.get("RERANK_CANDIDATES", "30"))
        self.last_timings = {}
        t_all = time.perf_counter()
        wide = n_candidates if mode == "hybrid_rerank" else k
        found = self.candidates(query, mode, filters, wide)
        if mode == "hybrid_rerank":
            t0 = time.perf_counter()
            if os.environ.get("RERANK_DISABLED", "0") == "1":
                pass  # keep fused order
            else:
                found = self.rerank(query, found)
            self.last_timings["rerank_s"] = time.perf_counter() - t0
        found = found[:k]
        if expand:
            t0 = time.perf_counter()
            found = self.expand(found)
            self.last_timings["expand_s"] = time.perf_counter() - t0
        self.last_timings["total_s"] = time.perf_counter() - t_all
        return found


# Drop-in name used when this module stands in for paperqa.retrieval.search.
Retriever = EmbeddedRetriever


@lru_cache(maxsize=1)
def default_retriever() -> EmbeddedRetriever:
    return EmbeddedRetriever()
