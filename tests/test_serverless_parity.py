"""Parity of the serverless backend with the live stack (skipped when Postgres/Qdrant are down).

Exports the live index (read-only; an ingest may be running), then compares EmbeddedRetriever with
the Qdrant Retriever for the parity queries, and the SQLite metadata queries with the Postgres ones.

    RUN_LIVE_TESTS=1 .venv/Scripts/python -m pytest -q tests/test_serverless_parity.py -s
    PARITY_RERANK_QUERIES=30 ...   # rerank parity over all queries (slow on CPU; default 8)
"""

from __future__ import annotations

import json
import os
import sqlite3

import pytest

from paperqa.config import get_settings


def _live() -> bool:
    try:
        import httpx
        import psycopg

        with psycopg.connect(get_settings().postgres_dsn, connect_timeout=2) as c:
            n = c.execute("SELECT count(*) FROM papers WHERE status = 'indexed'").fetchone()[0]
        r = httpx.get(get_settings().qdrant_url.rstrip("/") + f"/collections/{get_settings().qdrant_collection}",
                      timeout=2)
        return n > 0 and r.status_code == 200
    except Exception:  # noqa: BLE001
        return False


pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(os.environ.get("RUN_LIVE_TESTS") != "1" or not _live(),
                       reason="live Postgres/Qdrant not reachable (or RUN_LIVE_TESTS != 1)"),
]


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    from paperqa.serverless.export import export

    out = tmp_path_factory.mktemp("bundle")
    manifest = export(out, dense_dtype=os.environ.get("BUNDLE_DENSE_DTYPE", "float16"))
    return out, manifest


def test_export_contains_only_allowed_data(exported):
    from paperqa.serverless.export import ALLOWED_FILES, ALLOWED_TABLES

    out, m = exported
    assert m["counts"]["chunks"] > 0 and m["counts"]["chunks_without_vectors"] == 0
    assert set(m["files"]) <= ALLOWED_FILES
    conn = sqlite3.connect(out / "meta.sqlite")
    assert {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type IN ('table','view')")} \
        == ALLOWED_TABLES
    assert conn.execute("SELECT count(*) FROM papers WHERE refs IS NOT NULL").fetchone()[0] == 0
    text = (out / "manifest.json").read_text().lower()
    s = get_settings()
    for secret in (s.postgres_dsn, s.ollama_url, s.qdrant_url, s.searxng_url):
        assert secret.lower() not in text


def test_retrieval_parity(exported):
    from paperqa.serverless.parity import QUERIES, compare

    out, _ = exported
    res = compare(out, ("dense", "hybrid"), k=10, queries=QUERIES)
    n_rr = int(os.environ.get("PARITY_RERANK_QUERIES", "8"))
    res.update(compare(out, ("hybrid_rerank",), k=10, queries=QUERIES[:n_rr]))
    summary = {m: {k: v for k, v in r.items() if k != "per_query"} for m, r in res.items()}
    print(json.dumps(summary, indent=2))
    # dense: same vectors, exact search -> identical sets (float16 can only swap near-ties)
    assert res["dense"]["overlap@k_adj"] >= 0.98 and res["dense"]["top1"] >= 0.95
    assert res["dense"]["rank_agree"] >= 0.97
    # hybrid: Qdrant leaves RRF ties unordered and the live IDF drifts while an ingest runs
    assert res["hybrid"]["overlap@k_adj"] >= 0.9 and res["hybrid"]["exact_or_tie_only"] >= 0.7
    assert res["hybrid_rerank"]["overlap@k_adj"] >= 0.85


def test_metadata_parity(exported):
    from paperqa.serverless import bundle as B
    from paperqa.serverless import metadata as SM
    from paperqa.tools import metadata as PM

    out, _ = exported
    conn = B.open_meta(out / "meta.sqlite")
    in_bundle = {r["arxiv_id"] for r in conn.execute("SELECT arxiv_id FROM papers")}
    years = [r[0] for r in conn.execute("SELECT DISTINCT substr(published, 1, 4) FROM papers")]
    some_author = json.loads(conn.execute("SELECT authors FROM papers LIMIT 1").fetchone()[0])[0]
    Q = PM.MetadataQuery
    queries = [
        Q(limit=100), Q(year_from=int(min(years)), year_to=int(min(years)), limit=100),
        Q(authors=[some_author.split()[-1].lower()], limit=100), Q(categories=["cs.CL"], limit=100),
        Q(categories=["cs.LG", "cs.AI"], limit=100), Q(keywords=["fine-tuning"], limit=100),
        Q(keywords=["LoRA", "language"], limit=100), Q(keywords=["100%"], limit=100),
    ]
    for q in queries:
        live = [r for r in PM.query_papers(q) if r["arxiv_id"] in in_bundle]
        emb = SM.query_papers(q, conn)
        n = min(len(live), len(emb))
        assert emb[:n] == live[:n] and (n > 0 or not live), q
    s_live = __import__("paperqa.api.store", fromlist=["x"]).search_papers(q="model", limit=100)
    s_emb = SM.search_papers(q="model", limit=100, conn=conn)
    live_items = [i for i in s_live["items"] if i["arxiv_id"] in in_bundle]
    n = min(len(live_items), len(s_emb["items"]))
    assert n > 0 and [i["arxiv_id"] for i in s_emb["items"][:n]] == [i["arxiv_id"] for i in live_items[:n]]
    assert s_emb["items"][0] == live_items[0]
