"""Write chunks to Qdrant (dense + BM25 sparse vectors) and Postgres.

Chunk ids are derived from a hash of the embedded text, so an unchanged chunk keeps
its id and is never re-embedded; only new ids are embedded and stale ids deleted.
"""

from __future__ import annotations

from qdrant_client import QdrantClient, models as qm

from paperqa import db
from paperqa.config import get_settings
from paperqa.ingest.chunker import Chunk
from paperqa.models import dense, dense_dim, sparse

DENSE, SPARSE = "dense", "bm25"


def client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url, timeout=60)


def ensure_collection(qc: QdrantClient) -> None:
    name = get_settings().qdrant_collection
    if qc.collection_exists(name):
        return
    qc.create_collection(
        name,
        vectors_config={DENSE: qm.VectorParams(size=dense_dim(), distance=qm.Distance.COSINE)},
        sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
    )
    for field, schema in [
        ("arxiv_id", qm.PayloadSchemaType.KEYWORD),
        ("authors", qm.PayloadSchemaType.KEYWORD),
        ("categories", qm.PayloadSchemaType.KEYWORD),
        ("kind", qm.PayloadSchemaType.KEYWORD),
        ("year", qm.PayloadSchemaType.INTEGER),
    ]:
        qc.create_payload_index(name, field, schema)


def _payload(c: Chunk, paper: dict) -> dict:
    return {
        "chunk_id": c.chunk_id,
        "arxiv_id": c.arxiv_id,
        "title": paper["title"],
        "authors": paper["authors"],
        "categories": paper["categories"],
        "year": paper["published"].year,
        "published": paper["published"].isoformat(),
        "ord": c.ord,
        "section_idx": c.section_idx,
        "section_path": c.section_path,
        "kind": c.kind,
        "has_equation": c.has_equation,
        "text": c.text,
    }


def index_paper(qc: QdrantClient, conn, paper: dict, chunks: list[Chunk], batch: int = 32) -> dict:
    name = get_settings().qdrant_collection
    existing = set(db.chunk_hashes(conn, paper["arxiv_id"]))
    new = [c for c in chunks if c.chunk_id not in existing]
    kept = [c for c in chunks if c.chunk_id in existing]
    stale = existing - {c.chunk_id for c in chunks}

    for i in range(0, len(new), batch):
        part = new[i : i + batch]
        texts = [c.embed_text for c in part]
        dvecs = list(dense().embed(texts))
        svecs = list(sparse().embed(texts))
        qc.upsert(
            name,
            points=[
                qm.PointStruct(
                    id=c.chunk_id,
                    vector={
                        DENSE: d.tolist(),
                        SPARSE: qm.SparseVector(indices=s.indices.tolist(), values=s.values.tolist()),
                    },
                    payload=_payload(c, paper),
                )
                for c, d, s in zip(part, dvecs, svecs)
            ],
        )
    # Unchanged chunks may have moved position; refresh payload only (no re-embedding).
    for c in kept:
        qc.set_payload(name, payload=_payload(c, paper), points=[c.chunk_id])
    if stale:
        qc.delete(name, points_selector=qm.PointIdsList(points=list(stale)))

    db.replace_chunks(conn, paper["arxiv_id"], [c.row() for c in chunks])
    return {"embedded": len(new), "kept": len(kept), "deleted": len(stale)}
