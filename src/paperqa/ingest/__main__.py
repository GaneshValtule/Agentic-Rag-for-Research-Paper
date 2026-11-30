"""Ingestion CLI.

    python -m paperqa.ingest                    # full run up to MAX_PAPERS
    python -m paperqa.ingest --max-papers 5     # small smoke run
    python -m paperqa.ingest --new-only         # daily job: only papers not seen before

Each stage is resumable: paper status in Postgres records how far each paper got,
PDFs and TEI files are cached on disk, and chunk hashes prevent re-embedding.
"""

from __future__ import annotations

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

from paperqa import db
from paperqa.config import get_settings
from paperqa.ingest import arxiv_client, grobid, indexer
from paperqa.ingest.chunker import chunk_paper
from paperqa.ingest.tei import parse_tei
from paperqa.redact import safe_error

log = logging.getLogger("ingest")


def collect(max_papers: int, new_only: bool) -> int:
    s = get_settings()
    added, consecutive_known = 0, 0
    with db.connect() as conn:
        known = db.known_ids(conn)
        for p in arxiv_client.search(s.arxiv_query, max_papers):
            if p["arxiv_id"] in known:
                consecutive_known += 1
                if new_only and consecutive_known >= 20:  # results are newest-first
                    break
            else:
                consecutive_known = 0
                added += 1
            db.upsert_paper(conn, p)
            conn.commit()
    return added


def download() -> None:
    s = get_settings()
    with db.connect() as conn:
        for p in db.papers_with_status(conn, "new"):
            try:
                arxiv_client.download_pdf(p, s.pdf_dir)
                db.set_status(conn, p["arxiv_id"], "downloaded")
            except Exception as e:  # keep going; failures are recorded per paper
                log.warning("download failed %s: %s", p["arxiv_id"], e)
                db.set_status(conn, p["arxiv_id"], "failed", f"download: {safe_error(e)}")
            conn.commit()


def _pdf_path(p: dict):
    return get_settings().pdf_dir / f"{p['arxiv_id'].replace('/', '_')}v{p['version']}.pdf"


def parse_and_index(workers: int = 4) -> None:
    s = get_settings()
    with db.connect() as conn:
        todo = db.papers_with_status(conn, "downloaded", "parsed")
        if todo:
            grobid.wait_until_ready()
        # GROBID is the slow part and is safe to call concurrently.
        tei_paths = {}
        with ThreadPoolExecutor(workers) as pool:
            futs = {pool.submit(grobid.pdf_to_tei, _pdf_path(p), s.tei_dir): p for p in todo}
            for f in as_completed(futs):
                p = futs[f]
                try:
                    tei_paths[p["arxiv_id"]] = f.result()
                except Exception as e:
                    log.warning("grobid failed %s: %s", p["arxiv_id"], e)
                    db.set_status(conn, p["arxiv_id"], "failed", f"grobid: {safe_error(e)}")
                    conn.commit()

        qc = indexer.client()
        indexer.ensure_collection(qc)
        for i, p in enumerate(todo, 1):
            if p["arxiv_id"] not in tei_paths:
                continue
            try:
                parsed = parse_tei(tei_paths[p["arxiv_id"]].read_bytes())
                db.save_parse(conn, p["arxiv_id"], parsed.references, parsed.stats)
                chunks = chunk_paper(p["arxiv_id"], parsed, p["title"], p["abstract"], s.chunk_max_tokens)
                res = indexer.index_paper(qc, conn, p, chunks)
                conn.execute(
                    "UPDATE papers SET status='indexed', error=NULL, indexed_version=version WHERE arxiv_id=%s",
                    (p["arxiv_id"],),
                )
                conn.commit()
                log.info("[%d/%d] %s %s chunks=%d %s", i, len(todo), p["arxiv_id"], parsed.stats, len(chunks), res)
            except Exception as e:
                conn.rollback()
                log.exception("index failed %s", p["arxiv_id"])
                db.set_status(conn, p["arxiv_id"], "failed", f"index: {safe_error(e)}")
                conn.commit()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-papers", type=int, default=None)
    ap.add_argument("--new-only", action="store_true", help="daily mode: stop at already-known papers")
    ap.add_argument("--skip-collect", action="store_true")
    ap.add_argument("--retry-failed", action="store_true", help="reset failed papers to 'new'")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    db.init_schema()
    if args.retry_failed:
        with db.connect() as conn:
            conn.execute("UPDATE papers SET status='new' WHERE status='failed'")
    if not args.skip_collect:
        n = args.max_papers or (200 if args.new_only else get_settings().max_papers)
        log.info("collected %d new papers", collect(n, args.new_only))
    download()
    parse_and_index()
    with db.connect() as conn:
        counts = conn.execute("SELECT status, count(*) AS n FROM papers GROUP BY status").fetchall()
    log.info("status: %s", {r["status"]: r["n"] for r in counts})


if __name__ == "__main__":
    main()
