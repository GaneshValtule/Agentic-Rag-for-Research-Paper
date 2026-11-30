"""Lazily loaded fastembed models (ONNX on CPU): dense embedder, BM25 sparse encoder, cross-encoder."""

from __future__ import annotations

from functools import lru_cache

from paperqa.config import get_settings


@lru_cache
def dense():
    from fastembed import TextEmbedding

    s = get_settings()
    return TextEmbedding(s.dense_model, cache_dir=str(s.model_cache_dir))


@lru_cache
def sparse():
    from fastembed import SparseTextEmbedding

    s = get_settings()
    return SparseTextEmbedding(s.sparse_model, cache_dir=str(s.model_cache_dir))


@lru_cache
def reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    s = get_settings()
    return TextCrossEncoder(s.rerank_model, cache_dir=str(s.model_cache_dir))


def dense_dim() -> int:
    return len(next(iter(dense().embed(["dim probe"]))))
