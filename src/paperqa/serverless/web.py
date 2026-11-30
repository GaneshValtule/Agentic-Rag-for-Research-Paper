"""Web fallback without SearxNG: Wikipedia, arXiv and Semantic Scholar public APIs (no keys).

Same contract as paperqa.tools.web.search: at most `max_results` sanitized, de-duplicated
`WebResult`s with non-empty snippets, and it never raises (any failure -> fewer results / []).
The three sources are queried in parallel with short timeouts and interleaved: Wikipedia first
(general background, like SearxNG's infobox), then arXiv and Semantic Scholar.
"""

from __future__ import annotations

import logging
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, wait

import httpx

from paperqa.tools.sanitize import strip_injections

log = logging.getLogger(__name__)

USER_AGENT = "paperqa-research-assistant/0.1"
TIMEOUT_S = float(os.environ.get("WEB_TIMEOUT_S", "6"))
PER_SOURCE = 3
MAX_SNIPPET_CHARS = 1500
MAX_TITLE_CHARS = 300

WIKI_SEARCH = "https://en.wikipedia.org/w/rest.php/v1/search/page"
WIKI_SUMMARY = "https://en.wikipedia.org/api/rest_v1/page/summary/"
ARXIV_API = "https://export.arxiv.org/api/query"
S2_SEARCH = "https://api.semanticscholar.org/graph/v1/paper/search"
_ATOM = "{http://www.w3.org/2005/Atom}"


def _web_types():
    from paperqa.tools.web import WebResult, _url_key, _valid_url

    return WebResult, _url_key, _valid_url


def _http_client() -> httpx.Client:
    """Separate so tests can swap in an httpx.MockTransport."""
    return httpx.Client(timeout=TIMEOUT_S, follow_redirects=True, headers={"User-Agent": USER_AGENT})


def wikipedia(client: httpx.Client, query: str, n: int = PER_SOURCE) -> list[tuple[str, str, str]]:
    r = client.get(WIKI_SEARCH, params={"q": query, "limit": n})
    r.raise_for_status()
    out = []
    pages = r.json().get("pages") or []
    for i, p in enumerate(pages[:n]):
        if not isinstance(p, dict) or not p.get("key"):
            continue
        title = p.get("title") or p["key"]
        url = f"https://en.wikipedia.org/wiki/{p['key']}"
        text = " ".join(x for x in (p.get("description") or "", p.get("excerpt") or "") if x)
        if i == 0:  # a real summary paragraph for the best hit
            try:
                s = client.get(WIKI_SUMMARY + p["key"])
                if s.status_code == 200:
                    d = s.json()
                    text = d.get("extract") or text
                    url = ((d.get("content_urls") or {}).get("desktop") or {}).get("page") or url
            except Exception as e:  # noqa: BLE001
                log.debug("wikipedia summary failed: %s", type(e).__name__)
        out.append((title, url, text))
    return out


def arxiv(client: httpx.Client, query: str, n: int = PER_SOURCE) -> list[tuple[str, str, str]]:
    r = client.get(ARXIV_API, params={"search_query": f"all:{query}", "start": 0, "max_results": n,
                                      "sortBy": "relevance"})
    r.raise_for_status()
    root = ET.fromstring(r.content)
    out = []
    for e in root.findall(f"{_ATOM}entry")[:n]:
        title = " ".join((e.findtext(f"{_ATOM}title") or "").split())
        summary = " ".join((e.findtext(f"{_ATOM}summary") or "").split())
        url = (e.findtext(f"{_ATOM}id") or "").strip()
        for link in e.findall(f"{_ATOM}link"):
            if link.get("rel") == "alternate" and link.get("href"):
                url = link.get("href")
        if url.startswith("http://arxiv.org"):
            url = "https://" + url[len("http://"):]
        out.append((title, url, summary))
    return out


def semantic_scholar(client: httpx.Client, query: str, n: int = PER_SOURCE) -> list[tuple[str, str, str]]:
    r = client.get(S2_SEARCH, params={"query": query, "limit": n, "fields": "title,url,abstract,year,externalIds"})
    r.raise_for_status()
    out = []
    for p in (r.json().get("data") or [])[:n]:
        if not isinstance(p, dict):
            continue
        ext = p.get("externalIds") or {}
        url = f"https://arxiv.org/abs/{ext['ArXiv']}" if ext.get("ArXiv") else (p.get("url") or "")
        text = p.get("abstract") or ""
        if p.get("year") and text:
            text = f"({p['year']}) {text}"
        out.append((p.get("title") or "", url, text))
    return out


SOURCES = (("wikipedia", wikipedia), ("arxiv", arxiv), ("semantic_scholar", semantic_scholar))


def search(query: str, max_results: int = 5) -> list:
    """Search Wikipedia + arXiv + Semantic Scholar. Never raises; [] on total failure."""
    try:
        query = (query or "").strip()
        if not query or max_results <= 0:
            return []
        WebResult, _url_key, _valid_url = _web_types()
        per = {name: [] for name, _ in SOURCES}
        with _http_client() as client, ThreadPoolExecutor(len(SOURCES)) as pool:
            futs = {pool.submit(fn, client, query): name for name, fn in SOURCES}
            done, _ = wait(futs, timeout=TIMEOUT_S * 2.5)
            for f in done:
                try:
                    per[futs[f]] = f.result() or []
                except Exception as e:  # noqa: BLE001 - one source failing is fine
                    log.info("web source %s failed: %s", futs[f], type(e).__name__)
        items = []
        for i in range(max((len(v) for v in per.values()), default=0)):
            for name, _ in SOURCES:
                if i < len(per[name]):
                    items.append(per[name][i])
        out, seen = [], set()
        for title, url, content in items:
            if not isinstance(url, str) or not _valid_url(url):
                continue
            key = _url_key(url)
            if key in seen:
                continue
            snippet = strip_injections(str(content), max_len=MAX_SNIPPET_CHARS)
            if not snippet:
                continue
            seen.add(key)
            out.append(WebResult(title=strip_injections(str(title), max_len=MAX_TITLE_CHARS) or url,
                                 url=url.strip(), snippet=snippet))
            if len(out) >= max_results:
                break
        return out
    except Exception as e:  # noqa: BLE001 - the web fallback must never break the agent
        log.warning("web search failed: %s", type(e).__name__)
        return []
