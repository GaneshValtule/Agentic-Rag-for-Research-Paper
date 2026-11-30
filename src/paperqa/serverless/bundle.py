"""The serverless index bundle: format, download, verification and loading.

A bundle is a directory (shipped as one `index-bundle.tar.gz` / `.tar.zst` archive):

    manifest.json        schema version, counts, model names, dense scheme, sha256 per file
    dense.npy            [n_chunks, dim] float16 (or float32 / int8 + scale), L2-normalised rows,
                         row i = chunks.row i in meta.sqlite
    sparse_tokens.npy    int64 [n_tokens]   sorted BM25 token ids (fastembed Qdrant/bm25 hashes)
    sparse_ptr.npy       int64 [n_tokens+1] posting-list offsets (CSC of the doc x token matrix)
    sparse_docs.npy      int32 [nnz]        chunk rows of each posting
    sparse_vals.npy      float32 [nnz]      stored BM25 document weights (tf part; IDF applied at query time)
    meta.sqlite          papers + chunks tables (text, section_path JSON, kind, ord, ...)
    models/<slug>/...    optional ONNX models (fastembed layout) so a cold start needs no Hugging Face

Loading: INDEX_DIR (a local, already extracted bundle) wins; otherwise INDEX_URL is streamed
straight into tar extraction under BUNDLE_CACHE_DIR (default <tmp>/paperqa-bundle) once per cold
start - the archive itself never touches disk, so /tmp only holds the extracted files. Every file
is checked against the manifest's sha256 before the bundle is used. Arrays are memory-mapped.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import shutil
import sqlite3
import tarfile
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
MANIFEST = "manifest.json"
ARRAY_FILES = ("dense.npy", "sparse_tokens.npy", "sparse_ptr.npy", "sparse_docs.npy", "sparse_vals.npy")
COMPLETE_MARKER = ".complete"
USER_AGENT = "paperqa-research-assistant/0.1"


def model_slug(name: str) -> str:
    return name.replace("/", "--")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def bm25_idf(n_points: int, df: np.ndarray) -> np.ndarray:
    """Qdrant's IDF modifier (lib/segment/src/data_types/query_context.rs, `fancy_idf`):
    ln((N - df + 0.5) / (df + 0.5) + 1), N = points in the collection, in f32 like Qdrant."""
    n = np.float32(n_points)
    df = df.astype(np.float32)
    return np.log((n - df + np.float32(0.5)) / (df + np.float32(0.5)) + np.float32(1.0)).astype(np.float32)


# ----------------------------------------------------------------------------- locating the bundle


def _cache_root() -> Path:
    return Path(os.environ.get("BUNDLE_CACHE_DIR") or Path(tempfile.gettempdir()) / "paperqa-bundle")


class _StreamReader(io.RawIOBase):
    """File-like view over an httpx byte iterator that also hashes what passes through."""

    def __init__(self, it):
        self._it = it
        self._buf = b""
        self.sha = hashlib.sha256()
        self.n = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b) -> int:
        while not self._buf:
            try:
                self._buf = next(self._it)
            except StopIteration:
                return 0
            self.sha.update(self._buf)
            self.n += len(self._buf)
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        return n


def _extract_stream(raw, url: str, dest: Path) -> None:
    if url.split("?")[0].endswith((".zst", ".zstd")):
        import zstandard

        stream = zstandard.ZstdDecompressor().stream_reader(raw)
        mode = "r|"
    else:
        stream, mode = raw, "r|gz"
    with tarfile.open(fileobj=stream, mode=mode) as tar:
        for member in tar:
            # `data` filter: no absolute paths, no "..", no links outside, no devices.
            tar.extract(member, dest, filter="data")


def verify(path: Path, manifest: dict | None = None) -> None:
    manifest = manifest or json.loads((path / MANIFEST).read_text("utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"bundle schema {manifest.get('schema_version')} != {SCHEMA_VERSION}")
    for name, info in manifest["files"].items():
        p = path / name
        if not p.is_file():
            raise ValueError(f"bundle file missing: {name}")
        if p.stat().st_size != info["bytes"] or sha256_file(p) != info["sha256"]:
            raise ValueError(f"bundle file corrupt: {name}")


def download(url: str, dest: Path, expected_sha256: str | None = None, timeout_s: float = 60.0) -> Path:
    """Stream `url` (a .tar.gz or .tar.zst archive) into `dest`, verifying every file."""
    import httpx

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + f".partial-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    t0 = time.perf_counter()
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout_s,
                          headers={"User-Agent": USER_AGENT}) as r:
            r.raise_for_status()
            raw = _StreamReader(r.iter_bytes(1 << 20))
            _extract_stream(io.BufferedReader(raw, 1 << 20), url, tmp)
            # drain anything after the tar end-of-archive so the hash covers the whole file
            while raw.readinto(bytearray(1 << 16)):
                pass
        if expected_sha256 and raw.sha.hexdigest() != expected_sha256.lower():
            raise ValueError("bundle archive sha256 mismatch")
        root = tmp
        if not (root / MANIFEST).is_file():  # archive with a single top-level folder
            subs = [p for p in tmp.iterdir() if p.is_dir() and (p / MANIFEST).is_file()]
            if len(subs) != 1:
                raise ValueError("bundle archive has no manifest.json")
            root = subs[0]
        verify(root)
        (root / COMPLETE_MARKER).write_text(url, "utf-8")
        shutil.rmtree(dest, ignore_errors=True)
        root.rename(dest)
        log.info("bundle downloaded: %.1f MB in %.1fs", raw.n / 1e6, time.perf_counter() - t0)
        return dest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def locate() -> Path:
    """The bundle directory for this process (INDEX_DIR, or INDEX_URL downloaded once)."""
    local = os.environ.get("INDEX_DIR")
    if local:
        return Path(local)
    url = os.environ.get("INDEX_URL")
    if not url:
        raise RuntimeError("set INDEX_DIR (local bundle) or INDEX_URL (bundle archive) for SERVING_BACKEND=serverless")
    key = f"{url}|{os.environ.get('INDEX_VERSION', '')}|{os.environ.get('INDEX_SHA256', '')}"
    dest = _cache_root() / hashlib.sha256(key.encode()).hexdigest()[:16]
    marker = dest / COMPLETE_MARKER
    if marker.is_file() and marker.read_text("utf-8") == url:  # warm /tmp from an earlier start
        return dest
    return download(url, dest, os.environ.get("INDEX_SHA256"))


# ----------------------------------------------------------------------------- loaded bundle


@dataclass
class Bundle:
    path: Path
    manifest: dict
    dense: np.ndarray  # memory-mapped [n, dim]
    dense_scale: float | None  # int8 scheme: value * scale
    sp_tokens: np.ndarray
    sp_ptr: np.ndarray
    sp_docs: np.ndarray
    sp_vals: np.ndarray
    sp_idf: np.ndarray  # per token, Qdrant formula
    chunk_year: np.ndarray  # [n] int32
    chunk_paper: np.ndarray  # [n] int32 paper idx
    chunk_ids: list[str]
    paper_ids: list[str]  # idx -> arxiv_id
    paper_categories: list[frozenset]  # idx -> categories (from the Qdrant payload at export)
    load_s: float = 0.0
    _local: threading.local = field(default_factory=threading.local, repr=False)

    @property
    def n_chunks(self) -> int:
        return int(self.dense.shape[0])

    @property
    def corpus_version(self) -> str:
        return self.manifest.get("corpus_version", "")

    def db(self) -> sqlite3.Connection:
        """Read-only SQLite connection, one per thread."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = open_meta(self.path / "meta.sqlite")
            self._local.conn = conn
        return conn

    def model_dir(self, name: str) -> Path | None:
        if name in (self.manifest.get("models", {}).get("shipped") or []):
            d = self.path / "models" / model_slug(name)
            if d.is_dir():
                return d
        return None


def _like_regex(pattern: str):
    """Postgres LIKE pattern -> compiled regex (% any, _ one char, backslash escapes)."""
    import re

    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if c == "\\" and i + 1 < len(pattern):
            out.append(re.escape(pattern[i + 1]))
            i += 2
            continue
        out.append(".*" if c == "%" else "." if c == "_" else re.escape(c))
        i += 1
    return re.compile("".join(out), re.IGNORECASE | re.DOTALL)


_LIKE_CACHE: dict[str, object] = {}


def ilike(value, pattern) -> int:
    """SQL function: Postgres `value ILIKE pattern` semantics."""
    if value is None or pattern is None:
        return 0
    rx = _LIKE_CACHE.get(pattern)
    if rx is None:
        if len(_LIKE_CACHE) > 1000:
            _LIKE_CACHE.clear()
        rx = _LIKE_CACHE[pattern] = _like_regex(pattern)
    return 1 if rx.fullmatch(str(value)) else 0


def open_meta(path: Path, readonly: bool = True) -> sqlite3.Connection:
    if readonly:
        uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
    else:
        conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.create_function("ilike", 2, ilike, deterministic=True)
    return conn


def load(path: Path, verify_files: bool | None = None) -> Bundle:
    t0 = time.perf_counter()
    manifest = json.loads((path / MANIFEST).read_text("utf-8"))
    if verify_files is None:
        verify_files = os.environ.get("BUNDLE_VERIFY", "1") != "0" and not (path / COMPLETE_MARKER).is_file()
    if verify_files:
        verify(path, manifest)
    elif manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"bundle schema {manifest.get('schema_version')} != {SCHEMA_VERSION}")

    def arr(name):
        return np.load(path / name, mmap_mode="r")

    tokens, ptr = np.asarray(arr("sparse_tokens.npy")), np.asarray(arr("sparse_ptr.npy"))
    n_points = int(manifest["sparse"]["n_points"])
    idf = bm25_idf(n_points, np.diff(ptr))
    conn = open_meta(path / "meta.sqlite")
    try:
        papers = conn.execute("SELECT idx, arxiv_id FROM papers ORDER BY idx").fetchall()
        paper_ids = [r["arxiv_id"] for r in papers]
        chunk_rows = conn.execute(
            "SELECT row, chunk_id, paper_idx, year, categories FROM chunks ORDER BY row"
        ).fetchall()
    finally:
        conn.close()
    n = len(chunk_rows)
    year = np.fromiter((r["year"] for r in chunk_rows), dtype=np.int32, count=n)
    pidx = np.fromiter((r["paper_idx"] for r in chunk_rows), dtype=np.int32, count=n)
    cats: list[frozenset] = [frozenset()] * len(paper_ids)
    for r in chunk_rows:  # payload categories are per paper; first chunk wins
        if not cats[r["paper_idx"]]:
            cats[r["paper_idx"]] = frozenset(json.loads(r["categories"] or "[]"))
    dense = arr("dense.npy")
    if dense.shape[0] != n:
        raise ValueError(f"dense rows {dense.shape[0]} != chunks {n}")
    b = Bundle(
        path=path, manifest=manifest, dense=dense,
        dense_scale=manifest["dense"].get("scale"),
        sp_tokens=tokens, sp_ptr=ptr, sp_docs=arr("sparse_docs.npy"), sp_vals=arr("sparse_vals.npy"),
        sp_idf=idf, chunk_year=year, chunk_paper=pidx,
        chunk_ids=[r["chunk_id"] for r in chunk_rows], paper_ids=paper_ids, paper_categories=cats,
    )
    b.load_s = time.perf_counter() - t0
    log.info("bundle loaded: %d papers, %d chunks in %.2fs", len(paper_ids), n, b.load_s)
    return b


_lock = threading.Lock()
_bundle: Bundle | None = None
_timings: dict = {}


def get_bundle() -> Bundle:
    """The process-wide bundle, downloaded/loaded on first use (thread-safe)."""
    global _bundle
    if _bundle is not None:
        return _bundle
    with _lock:
        if _bundle is None:
            t0 = time.perf_counter()
            try:
                path = locate()
                _timings["locate_s"] = time.perf_counter() - t0
                _bundle = load(path)
            except Exception as e:  # noqa: BLE001 - httpx errors carry the (private) URL
                from paperqa.serverless.util import safe_error

                log.error("bundle unavailable: %s", safe_error(e))
                raise BundleError(f"index bundle unavailable ({type(e).__name__})") from None
            _timings["load_s"] = _bundle.load_s
    return _bundle


def loaded() -> Bundle | None:
    return _bundle


def timings() -> dict:
    return dict(_timings)


def reset() -> None:
    """Forget the loaded bundle (tests)."""
    global _bundle
    with _lock:
        _bundle = None
        _timings.clear()


class BundleError(RuntimeError):
    """Bundle unavailable; the message never contains INDEX_URL or other internal locations."""
