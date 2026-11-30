"""Web fallback through a self-hosted SearxNG instance (JSON API, no API keys).

Results are untrusted: titles and snippets go through `sanitize.strip_injections` before
anything else sees them. This function never raises; any failure is logged and yields [].
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import httpx

from paperqa.config import get_settings
from paperqa.tools.sanitize import strip_injections

log = logging.getLogger(__name__)

TIMEOUT_S = 10.0
MAX_SNIPPET_CHARS = 1500
MAX_TITLE_CHARS = 300
# "general" holds the web engines, "science" holds arxiv / semantic scholar / crossref.
CATEGORIES = "general,science"


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str


def _http_client() -> httpx.Client:
    """Separate so tests can swap in an httpx.MockTransport."""
    return httpx.Client(timeout=TIMEOUT_S, follow_redirects=True, headers={"User-Agent": "paperqa"})


def _url_key(url: str) -> str:
    """Normalise a URL for de-duplication: scheme-insensitive, no fragment or trailing slash."""
    try:
        p = urlsplit(url.strip())
    except ValueError:
        return url.strip()
    host = p.netloc.lower().removeprefix("www.")
    return urlunsplit(("", host, p.path.rstrip("/"), p.query, ""))


def _valid_url(url: str) -> bool:
    try:
        p = urlsplit(url)
    except ValueError:
        return False
    return p.scheme in ("http", "https") and bool(p.netloc)


def _raw_items(data: dict) -> list[tuple[str, str, str]]:
    """(title, url, content) in reading order.

    SearxNG groups results by category, so science engines (many loosely related papers)
    can push every general-web result out of the top few. We instead take infoboxes (e.g. a
    Wikipedia summary) first, then round-robin across engines, general-web engines first,
    keeping each engine's own ranking.
    """
    items = []
    for ib in data.get("infoboxes") or []:
        if not isinstance(ib, dict):
            continue
        url = ib.get("id") or next((u.get("url") for u in ib.get("urls") or [] if isinstance(u, dict)), "")
        items.append((ib.get("infobox") or "", url or "", ib.get("content") or ""))

    by_engine: dict[str, list[tuple[str, str, str]]] = {}
    general: set[str] = set()
    for r in data.get("results") or []:
        if not isinstance(r, dict):
            continue
        engine = str(r.get("engine") or "")
        by_engine.setdefault(engine, []).append((r.get("title") or "", r.get("url") or "", r.get("content") or ""))
        if r.get("category") == "general":
            general.add(engine)
    engines = sorted(by_engine, key=lambda e: e not in general)  # stable: keeps first-seen order
    for i in range(max((len(v) for v in by_engine.values()), default=0)):
        items.extend(by_engine[e][i] for e in engines if i < len(by_engine[e]))
    return items


def search(query: str, max_results: int = 5) -> list[WebResult]:
    """Search the web via SearxNG. Returns at most `max_results` sanitized, de-duplicated
    results with non-empty snippets; [] on any failure."""
    try:
        query = (query or "").strip()
        if not query or max_results <= 0:
            return []
        base = get_settings().searxng_url.rstrip("/")
        params = {"q": query, "format": "json", "categories": CATEGORIES, "language": "en", "safesearch": 0}
        with _http_client() as client:
            resp = client.get(f"{base}/search", params=params)
            resp.raise_for_status()
            data = resp.json()
        if not isinstance(data, dict):
            raise ValueError(f"unexpected SearxNG payload type {type(data).__name__}")

        out: list[WebResult] = []
        seen: set[str] = set()
        for title, url, content in _raw_items(data):
            if not isinstance(url, str) or not _valid_url(url):
                continue
            key = _url_key(url)
            if key in seen:
                continue
            snippet = strip_injections(str(content), max_len=MAX_SNIPPET_CHARS)
            if not snippet:
                continue
            seen.add(key)
            out.append(WebResult(
                title=strip_injections(str(title), max_len=MAX_TITLE_CHARS) or url,
                url=url.strip(),
                snippet=snippet,
            ))
            if len(out) >= max_results:
                break
        if data.get("unresponsive_engines"):
            log.debug("searxng unresponsive engines: %s", data["unresponsive_engines"])
        return out
    except Exception as e:  # noqa: BLE001 - the web fallback must never break the agent
        log.warning("web search failed for %r: %s: %s", query, type(e).__name__, e)
        return []
