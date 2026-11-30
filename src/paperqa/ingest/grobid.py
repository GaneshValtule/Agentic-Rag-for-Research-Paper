from __future__ import annotations

import time
from pathlib import Path

import httpx

from paperqa.config import get_settings


def wait_until_ready(timeout_s: float = 180) -> None:
    """GROBID loads its models for ~30-60 s after the container starts."""
    url = get_settings().grobid_url.rstrip("/") + "/api/isalive"
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if httpx.get(url, timeout=5).text.strip().lower() == "true":
                return
        except httpx.HTTPError:
            pass
        if time.monotonic() > deadline:
            raise RuntimeError(f"GROBID not ready at {url} after {timeout_s:.0f}s")
        time.sleep(3)


def pdf_to_tei(pdf: Path, out_dir: Path) -> Path:
    """Run GROBID full-text extraction; the TEI is cached on disk so re-parsing is free."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (pdf.stem + ".tei.xml")
    if out.exists() and out.stat().st_size > 0:
        return out
    url = get_settings().grobid_url.rstrip("/") + "/api/processFulltextDocument"
    data = {"consolidateHeader": "0", "consolidateCitations": "0", "includeRawCitations": "1"}
    for attempt in range(5):
        with pdf.open("rb") as fh:
            resp = httpx.post(url, files={"input": (pdf.name, fh, "application/pdf")}, data=data, timeout=300)
        if resp.status_code == 503:  # GROBID is saturated; back off
            time.sleep(2 * (attempt + 1))
            continue
        resp.raise_for_status()
        out.write_bytes(resp.content)
        return out
    raise RuntimeError(f"GROBID busy for {pdf.name}")
