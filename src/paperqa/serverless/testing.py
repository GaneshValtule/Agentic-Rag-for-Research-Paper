"""Test helpers: a tiny synthetic bundle and deterministic fake embedding/rerank models."""

from __future__ import annotations

import re
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DIM = 32
_WORD = re.compile(r"[a-z0-9]+")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def tok(w: str) -> int:
    return zlib.crc32(w.encode()) & 0x7FFFFFFF


def dense_vec(text: str) -> np.ndarray:
    v = np.zeros(DIM, np.float32)
    for w in words(text):
        v[zlib.crc32(w.encode()) % DIM] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def sparse_doc(text: str) -> tuple[list[int], list[float]]:
    ws = words(text)
    counts: dict[int, float] = {}
    for w in ws:
        counts[tok(w)] = counts.get(tok(w), 0.0) + 1.0
    idx = sorted(counts)
    # BM25-ish tf part (k=1.2, b=0.75, avg_len=10), like fastembed's document weights
    dl = len(ws)
    vals = [counts[i] * 2.2 / (counts[i] + 1.2 * (0.25 + 0.75 * dl / 10)) for i in idx]
    return idx, vals


@dataclass
class _Sparse:
    indices: np.ndarray
    values: np.ndarray


class FakeDense:
    def query_embed(self, text):
        yield dense_vec(text)


class FakeSparse:
    def query_embed(self, text):
        idx = sorted({tok(w) for w in words(text)})
        yield _Sparse(np.array(idx, dtype=np.int64), np.ones(len(idx), np.float32))


class FakeReranker:
    def rerank(self, query, docs, batch_size=64, **kw):
        q = set(words(query))
        for d in docs:
            dw = words(d)
            yield float(sum(w in q for w in dw)) / (1 + len(dw) ** 0.5)


def fake_model(kind, name, bundle):
    return {"dense": FakeDense(), "sparse": FakeSparse(), "rerank": FakeReranker()}[kind]


PAPERS = [
    {"arxiv_id": "2401.00001", "version": 1, "title": "LoRA Low Rank Adaptation", "authors": ["Edward Hu", "Yelong Shen"],
     "abstract": "We propose low rank adaptation for 100% of large language models.", "primary_category": "cs.CL",
     "categories": ["cs.CL", "cs.LG"], "published": "2024-01-05", "updated": "2024-02-01",
     "pdf_url": "https://arxiv.org/pdf/2401.00001", "indexed_version": 1},
    {"arxiv_id": "2305.14314", "version": 2, "title": "QLoRA Efficient Finetuning", "authors": ["Tim Dettmers"],
     "abstract": "Quantized 4-bit NormalFloat finetuning_of models.", "primary_category": "cs.LG",
     "categories": ["cs.LG"], "published": "2023-05-23", "updated": "2023-05-30",
     "pdf_url": "https://arxiv.org/pdf/2305.14314", "indexed_version": 2},
    {"arxiv_id": "2501.00003", "version": 1, "title": "Instruction Tuning Survey", "authors": ["Ana Müller"],
     "abstract": "A survey of instruction tuning datasets.", "primary_category": "cs.CL",
     "categories": ["cs.CL"], "published": "2025-01-10", "updated": "2025-01-10",
     "pdf_url": "https://arxiv.org/pdf/2501.00003", "indexed_version": 1},
]

CHUNKS = [
    # arxiv_id, ord, section_idx, kind, text
    ("2401.00001", 0, 0, "text", "low rank adaptation freezes the pretrained weights"),
    ("2401.00001", 1, 0, "text", "matrix B is initialized to zero and A is random gaussian"),
    ("2401.00001", 2, 0, "text", "the learning rate is 2e-4 for lora training"),
    ("2401.00001", 3, 1, "table", "table rank r learning rate results"),
    ("2305.14314", 0, 0, "text", "qlora uses 4-bit normalfloat quantization of frozen weights"),
    ("2305.14314", 1, 0, "text", "paged optimizers handle memory spikes"),
    ("2501.00003", 0, 0, "text", "instruction tuning datasets vary in quality and quantity"),
    ("2501.00003", 1, 1, "text", "data quality matters more than quantity for instruction tuning"),
]


def chunk_records() -> list[dict]:
    by_id = {p["arxiv_id"]: p for p in PAPERS}
    out = []
    for i, (aid, ord_, sec, kind, text) in enumerate(CHUNKS):
        p = by_id[aid]
        idx, vals = sparse_doc(text)
        out.append({
            "chunk_id": f"00000000-0000-0000-0000-{i:012d}", "arxiv_id": aid, "ord": ord_, "section_idx": sec,
            "section_path": ["Method", f"S{sec}"], "kind": kind, "text": text, "n_tokens": len(words(text)),
            "has_equation": False,
            "payload": {"title": p["title"], "year": int(p["published"][:4]), "authors": p["authors"],
                        "categories": p["categories"]},
            "dense": dense_vec(text), "sparse_indices": idx, "sparse_values": vals,
        })
    return out


def make_bundle(out: Path, dense_dtype: str = "float32") -> Path:
    from paperqa.serverless.export import write_bundle

    write_bundle(out, [dict(p) for p in PAPERS], chunk_records(), "3:2501.00003:4",
                 {"dense": "fake/dense", "dense_query_prefix": "", "sparse": "fake/sparse", "rerank": "fake/rerank",
                  "shipped": []}, dense_dtype=dense_dtype)
    return out
