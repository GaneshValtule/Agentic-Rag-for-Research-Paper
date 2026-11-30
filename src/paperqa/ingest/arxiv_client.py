"""arXiv API client: search metadata and download PDFs.

The API asks clients to wait 3 seconds between calls; we honour that for both
metadata pages and PDF downloads.
"""

from __future__ import annotations

import re
import time
from datetime import date
from pathlib import Path
from typing import Iterator

import httpx
from lxml import etree

API_URL = "https://export.arxiv.org/api/query"
NS = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
DELAY_S = 3.0
_ID_RE = re.compile(r"arxiv\.org/abs/(?P<id>.+?)(?:v(?P<v>\d+))?$")

_last_call = 0.0


def _throttle() -> None:
    global _last_call
    wait = DELAY_S - (time.monotonic() - _last_call)
    if wait > 0:
        time.sleep(wait)
    _last_call = time.monotonic()


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=60, follow_redirects=True, headers={"User-Agent": "paperqa-research-assistant/0.1"}
    )


def parse_entry(entry: etree._Element) -> dict:
    def text(path: str) -> str:
        el = entry.find(path, NS)
        return " ".join(el.text.split()) if el is not None and el.text else ""

    m = _ID_RE.search(text("a:id"))
    if not m:
        raise ValueError(f"unexpected arXiv id: {text('a:id')}")
    arxiv_id, version = m["id"], int(m["v"] or 1)
    prim = entry.find("arxiv:primary_category", NS)
    return {
        "arxiv_id": arxiv_id,
        "version": version,
        "title": text("a:title"),
        "authors": [" ".join(a.text.split()) for a in entry.findall("a:author/a:name", NS)],
        "abstract": text("a:summary"),
        "primary_category": prim.get("term") if prim is not None else None,
        "categories": [c.get("term") for c in entry.findall("a:category", NS)],
        "published": date.fromisoformat(text("a:published")[:10]),
        "updated": date.fromisoformat(text("a:updated")[:10]),
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}v{version}",
    }


def search(query: str, max_results: int, page_size: int = 100) -> Iterator[dict]:
    """Yield papers matching the query, newest first."""
    fetched = 0
    with _client() as client:
        while fetched < max_results:
            n = min(page_size, max_results - fetched)
            for attempt in range(4):
                _throttle()
                resp = client.get(
                    API_URL,
                    params={
                        "search_query": query,
                        "start": fetched,
                        "max_results": n,
                        "sortBy": "submittedDate",
                        "sortOrder": "descending",
                    },
                )
                if resp.status_code == 200:
                    break
                time.sleep(5 * (attempt + 1))
            resp.raise_for_status()
            entries = etree.fromstring(resp.content).findall("a:entry", NS)
            if not entries:  # the API occasionally returns an empty page; treat as end
                return
            for e in entries:
                yield parse_entry(e)
            fetched += len(entries)


def download_pdf(paper: dict, pdf_dir: Path) -> Path:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f"{paper['arxiv_id'].replace('/', '_')}v{paper['version']}.pdf"
    if path.exists() and path.stat().st_size > 0:
        return path
    _throttle()
    with _client() as client:
        resp = client.get(paper["pdf_url"])
        resp.raise_for_status()
        if not resp.content.startswith(b"%PDF"):
            raise ValueError(f"not a PDF: {paper['pdf_url']}")
        path.write_bytes(resp.content)
    return path
