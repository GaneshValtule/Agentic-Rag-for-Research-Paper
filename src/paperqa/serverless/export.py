"""Export the live index (Postgres + Qdrant) to a serverless bundle (see bundle.py for the format).

    python -m paperqa.serverless.export --out DIR [--archive gz|zst] [--dense-dtype float16|float32|int8]
                                        [--models] [--rerank-model NAME] [--with-refs]

Read-only on both stores. Only papers with status='indexed' are exported; chunks without a Qdrant
point (or Qdrant points of papers still being ingested) are skipped and counted in the manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sqlite3
import tarfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from paperqa.serverless.bundle import MANIFEST, SCHEMA_VERSION, model_slug, sha256_file

log = logging.getLogger(__name__)

META_SCHEMA = """
CREATE TABLE papers (
    idx               INTEGER PRIMARY KEY,
    arxiv_id          TEXT NOT NULL UNIQUE,
    version           INTEGER NOT NULL,
    title             TEXT NOT NULL,
    authors           TEXT NOT NULL,      -- JSON array
    abstract          TEXT NOT NULL,
    primary_category  TEXT,
    categories        TEXT NOT NULL,      -- JSON array
    published         TEXT NOT NULL,      -- ISO date
    updated           TEXT NOT NULL,
    pdf_url           TEXT NOT NULL,
    indexed_version   INTEGER,
    refs              TEXT                -- JSON (only with --with-refs)
);
CREATE TABLE chunks (
    row           INTEGER PRIMARY KEY,    -- row in dense.npy / doc id in the sparse postings
    chunk_id      TEXT NOT NULL UNIQUE,
    arxiv_id      TEXT NOT NULL,
    paper_idx     INTEGER NOT NULL,
    ord           INTEGER NOT NULL,
    section_idx   INTEGER NOT NULL,
    section_path  TEXT NOT NULL,          -- JSON array
    kind          TEXT NOT NULL,
    text          TEXT NOT NULL,
    has_equation  INTEGER NOT NULL,
    n_tokens      INTEGER NOT NULL,
    title         TEXT NOT NULL,          -- Qdrant payload (what retrieval returns / filters on)
    year          INTEGER NOT NULL,
    authors       TEXT NOT NULL,
    categories    TEXT NOT NULL
);
CREATE INDEX chunks_nb_idx ON chunks (arxiv_id, section_idx, ord);
"""


def _scroll_points(qc, collection: str, batch: int = 256):
    offset = None
    while True:
        points, offset = qc.scroll(collection, limit=batch, offset=offset, with_payload=True, with_vectors=True)
        yield from points
        if offset is None:
            break


def _quantize(mat: np.ndarray, dtype: str) -> tuple[np.ndarray, dict]:
    if dtype == "float32":
        return mat.astype(np.float32), {"dtype": "float32"}
    if dtype == "float16":
        return mat.astype(np.float16), {"dtype": "float16"}
    if dtype == "int8":
        # Symmetric global scale: unit vectors have |x| <= 1; scale to the max magnitude seen.
        scale = float(np.abs(mat).max()) / 127.0 or 1.0
        q = np.clip(np.rint(mat / scale), -127, 127).astype(np.int8)
        return q, {"dtype": "int8", "scale": scale}
    raise ValueError(dtype)


def _ship_models(out: Path, names: list[str], cache_dir: str) -> list[str]:
    """Copy each fastembed model's files to out/models/<slug>/ (loaded via specific_model_path)."""
    from fastembed import SparseTextEmbedding, TextEmbedding
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    shipped = []
    for kind, name in names:
        cls = {"dense": TextEmbedding, "sparse": SparseTextEmbedding, "rerank": TextCrossEncoder}[kind]
        m = cls(name, cache_dir=cache_dir)
        src = Path(m.model._model_dir)
        dst = out / "models" / model_slug(name)
        shutil.rmtree(dst, ignore_errors=True)
        dst.mkdir(parents=True)
        for f in src.rglob("*"):
            if f.is_file() and not f.name.startswith("."):
                target = dst / f.relative_to(src)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, target)  # follows HF cache symlinks
        shipped.append(name)
        del m
    return shipped


ALLOWED_FILES = {"manifest.json", "meta.sqlite", "dense.npy", "sparse_tokens.npy", "sparse_ptr.npy",
                 "sparse_docs.npy", "sparse_vals.npy"}  # + models/<slug>/... (ONNX models only)
ALLOWED_TABLES = {"papers", "chunks"}


def write_bundle(out: Path, papers: list[dict], chunks: list[dict], corpus_version: str, models_info: dict,
                 dense_dtype: str = "float16", with_refs: bool = False, extra_counts: dict | None = None) -> dict:
    """Write a bundle from plain records.

    papers: dicts with the Postgres papers columns (published/updated as date or ISO str).
    chunks: dicts with chunk_id, arxiv_id, ord, section_idx, section_path, kind, text, n_tokens,
            has_equation, payload (Qdrant payload: title, year, authors, categories), dense (vector),
            sparse_indices, sparse_values. Row order = list order.
    Only paper/chunk data, vectors and (optionally) models are written - never traces, feedback,
    cache entries, settings or environment.
    """
    out.mkdir(parents=True, exist_ok=True)
    for name in ALLOWED_FILES:
        (out / name).unlink(missing_ok=True)
    paper_idx = {p["arxiv_id"]: i for i, p in enumerate(papers)}

    # --- dense matrix (Qdrant stores cosine vectors normalised; normalise again to be safe)
    dense_rows = []
    for c in chunks:
        v = np.asarray(c["dense"], dtype=np.float32)
        nrm = float(np.linalg.norm(v))
        dense_rows.append(v / nrm if nrm else v)
    dim = int(dense_rows[0].shape[0]) if dense_rows else 384
    mat = np.vstack(dense_rows) if dense_rows else np.zeros((0, dim), np.float32)
    qmat, dense_info = _quantize(mat, dense_dtype)
    np.save(out / "dense.npy", qmat)

    # --- sparse postings (CSC): token -> (rows, values)
    tok_l, doc_l, val_l = [], [], []
    for r, c in enumerate(chunks):
        idx = c.get("sparse_indices") or []
        if not len(idx):
            continue
        tok_l.append(np.asarray(idx, dtype=np.int64))
        doc_l.append(np.full(len(idx), r, dtype=np.int32))
        val_l.append(np.asarray(c["sparse_values"], dtype=np.float32))
    toks = np.concatenate(tok_l) if tok_l else np.zeros(0, np.int64)
    docs = np.concatenate(doc_l) if doc_l else np.zeros(0, np.int32)
    vals = np.concatenate(val_l) if val_l else np.zeros(0, np.float32)
    order = np.lexsort((docs, toks))
    toks, docs, vals = toks[order], docs[order], vals[order]
    uniq, starts = np.unique(toks, return_index=True)
    ptr = np.append(starts, len(toks)).astype(np.int64)
    np.save(out / "sparse_tokens.npy", uniq.astype(np.int64))
    np.save(out / "sparse_ptr.npy", ptr)
    np.save(out / "sparse_docs.npy", docs.astype(np.int32))
    np.save(out / "sparse_vals.npy", vals.astype(np.float32))

    # --- meta.sqlite
    def iso(d):
        return d.isoformat() if hasattr(d, "isoformat") else str(d)

    def pl(c):
        return c.get("payload") or {}

    conn = sqlite3.connect(out / "meta.sqlite")
    conn.executescript(META_SCHEMA)
    conn.executemany(
        "INSERT INTO papers VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (i, p["arxiv_id"], p["version"], p["title"], json.dumps(list(p["authors"] or [])), p["abstract"],
             p.get("primary_category"), json.dumps(list(p["categories"] or [])), iso(p["published"]),
             iso(p["updated"]), p["pdf_url"], p.get("indexed_version"),
             json.dumps(p["refs"]) if with_refs and p.get("refs") is not None else None)
            for i, p in enumerate(papers)
        ],
    )
    conn.executemany(
        "INSERT INTO chunks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            (r, c["chunk_id"], c["arxiv_id"], paper_idx[c["arxiv_id"]], c["ord"], c["section_idx"],
             json.dumps(list(c["section_path"] or [])), c["kind"], c["text"], int(bool(c["has_equation"])),
             int(c.get("n_tokens") or 0), pl(c).get("title", ""), int(pl(c).get("year") or 0),
             json.dumps(pl(c).get("authors") or []), json.dumps(pl(c).get("categories") or []))
            for r, c in enumerate(chunks)
        ],
    )
    conn.commit()
    conn.execute("VACUUM")
    conn.close()

    files = {}
    for f in sorted(out.rglob("*")):
        rel = f.relative_to(out).as_posix()
        if f.is_file() and rel != MANIFEST and not f.name.startswith("."):
            if rel not in ALLOWED_FILES and not rel.startswith("models/"):
                raise ValueError(f"unexpected file in bundle dir: {rel}")
            files[rel] = {"sha256": sha256_file(f), "bytes": f.stat().st_size}
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "corpus_version": corpus_version,
        "counts": {"papers": len(papers), "chunks": len(chunks), **(extra_counts or {})},
        "models": models_info,
        "dense": {**dense_info, "dim": dim, "normalized": True, "distance": "cosine"},
        "sparse": {
            "modifier": "idf", "idf": "ln((N - df + 0.5) / (df + 0.5) + 1)", "n_points": len(chunks),
            "n_tokens": int(len(uniq)), "nnz": int(len(toks)),
        },
        "fusion": {"method": "rrf", "score": "sum 1 / (position0 + 2)"},
        "files": files,
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=2), "utf-8")
    return manifest


def export(out: Path, dense_dtype: str = "float16", models: bool = False, rerank_model: str | None = None,
           with_refs: bool = False) -> dict:
    """Read the live index (read-only) and write a bundle to `out`."""
    from paperqa import db
    from paperqa.config import get_settings
    from paperqa.ingest.indexer import DENSE, SPARSE, client

    s = get_settings()
    t0 = time.perf_counter()
    shutil.rmtree(out / "models", ignore_errors=True)

    # --- Postgres: indexed papers and their chunks
    with db.connect() as conn:
        papers = conn.execute(
            "SELECT arxiv_id, version, title, authors, abstract, primary_category, categories, published, "
            "updated, pdf_url, indexed_version, refs FROM papers WHERE status = 'indexed' "
            "ORDER BY published, arxiv_id"
        ).fetchall()
        chunks = conn.execute(
            """
            SELECT c.chunk_id::text AS chunk_id, c.arxiv_id, c.ord, c.section_idx, c.section_path, c.kind,
                   c.text, c.n_tokens, c.has_equation
            FROM chunks c JOIN papers p USING (arxiv_id)
            WHERE p.status = 'indexed'
            ORDER BY c.arxiv_id, c.ord
            """
        ).fetchall()
        cv = conn.execute(
            """
            SELECT count(*) AS n, coalesce(max(arxiv_id), '') AS newest,
                   coalesce(sum(coalesce(indexed_version, version)), 0) AS versions
            FROM papers WHERE status = 'indexed'
            """
        ).fetchone()
    corpus_version = f"{cv['n']}:{cv['newest']}:{cv['versions']}"  # same formula as tools.cache
    wanted = {c["chunk_id"] for c in chunks}

    # --- Qdrant: vectors + payload for those chunks
    qc = client()
    points: dict[str, object] = {}
    n_points_total = 0
    for p in _scroll_points(qc, s.qdrant_collection):
        n_points_total += 1
        cid = str(uuid.UUID(str(p.id)))
        if cid in wanted:
            points[cid] = p
    t_read = time.perf_counter() - t0

    rows = []
    for c in chunks:
        pt = points.get(c["chunk_id"])
        if pt is None:
            continue
        sv = pt.vector.get(SPARSE)
        rows.append({**c, "payload": pt.payload or {}, "dense": pt.vector[DENSE],
                     "sparse_indices": list(sv.indices) if sv else [],
                     "sparse_values": list(sv.values) if sv else []})

    shipped: list[str] = []
    rerank_model = rerank_model or s.rerank_model
    if models:
        shipped = _ship_models(
            out, [("dense", s.dense_model), ("sparse", s.sparse_model), ("rerank", rerank_model)],
            os.environ.get("FASTEMBED_CACHE_PATH") or str(s.model_cache_dir),
        )
    manifest = write_bundle(
        out, [dict(p) for p in papers], rows, corpus_version,
        {"dense": s.dense_model, "dense_query_prefix": s.dense_query_prefix, "sparse": s.sparse_model,
         "rerank": rerank_model, "shipped": shipped},
        dense_dtype=dense_dtype, with_refs=with_refs,
        extra_counts={"chunks_without_vectors": len(chunks) - len(rows), "qdrant_points_total": n_points_total,
                      "qdrant_points_skipped": n_points_total - len(rows)},
    )
    manifest["export_s"] = round(time.perf_counter() - t0, 1)
    manifest["read_s"] = round(t_read, 1)
    return manifest


def archive(src: Path, dest: Path, kind: str = "gz") -> Path:
    """Pack the bundle directory into a tar.gz / tar.zst with entries at the archive root."""
    names = sorted(p for p in src.rglob("*") if p.is_file() and not p.name.startswith("."))
    if kind == "zst":
        import zstandard

        with open(dest, "wb") as fh:
            with zstandard.ZstdCompressor(level=19, threads=-1).stream_writer(fh) as zw:
                with tarfile.open(fileobj=zw, mode="w|") as tar:
                    for p in names:
                        tar.add(p, arcname=p.relative_to(src).as_posix())
    else:
        with tarfile.open(dest, "w:gz", compresslevel=9) as tar:
            for p in names:
                tar.add(p, arcname=p.relative_to(src).as_posix())
    return dest


def _size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--archive", nargs="?", const="gz", choices=["gz", "zst"], default=None,
                    help="also write index-bundle.tar.gz (or .tar.zst) next to --out")
    ap.add_argument("--dense-dtype", default=os.environ.get("BUNDLE_DENSE_DTYPE", "float16"),
                    choices=["float16", "float32", "int8"])
    ap.add_argument("--models", action="store_true", help="ship the ONNX models inside the bundle")
    ap.add_argument("--rerank-model", default=None, help="reranker to ship (default RERANK_MODEL)")
    ap.add_argument("--with-refs", action="store_true", help="include paper bibliographies")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    m = export(a.out, a.dense_dtype, a.models, a.rerank_model, a.with_refs)
    print(json.dumps({k: m[k] for k in ("counts", "corpus_version", "dense", "sparse", "models", "export_s")},
                     indent=2))
    print(f"bundle dir: {a.out} ({_size(a.out) / 1e6:.1f} MB)")
    if a.archive:
        dest = a.out.parent / f"index-bundle.tar.{a.archive}"
        archive(a.out, dest, a.archive)
        print(f"archive: {dest} ({dest.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
