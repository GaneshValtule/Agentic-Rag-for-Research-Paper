"""The nine steps of the agent. Each node reads the shared state and returns the fields it changes.

Node signature: ``fn(state, ctx, calls) -> dict``. ``calls`` is the only way a node reaches a
model: it counts every call against ``config.max_llm_calls`` and keeps the token/cost numbers
for the step's trace record. Two private keys in the returned dict are consumed by the graph
wrapper (see graph.py): ``_path`` (entries appended to state["path"]) and ``_io`` (the step's
trace input/output).
"""

from __future__ import annotations

import calendar
import datetime
import importlib
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable

from paperqa import llm
from paperqa.agent import claims as cl
from paperqa.agent import prompts as P
from paperqa.agent.state import AgentState
from paperqa.contracts import AgentConfig, Citation
from paperqa.redact import safe_error

log = logging.getLogger(__name__)

ROUTES = ("papers", "metadata", "multi_part", "out_of_scope")
MAX_SUB_QUESTIONS = 3
EVIDENCE_CHAR_BUDGET = 24_000  # passages given to the writer (~6k tokens, well inside num_ctx)
# Per passage when grading (the chunk only, no neighbours). Chunks are 300-500 tokens (~1,500-2,500
# characters): cutting them shorter hides the answer when it sits in the second half.
GRADE_CHARS = 2_400
N_CLOSEST = 3
# Paper records shown to the writer: listing more makes the strong model write for minutes.
META_LIMIT = 10
# Which/how-many/list questions are answered from the rows without the writer, so more fit.
META_LIST_LIMIT = 20
META_ABSTRACT_CHARS = 300


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class Calls:
    """Model-call gate for one step. Counts against the per-question budget kept in state."""

    used_before: int
    limit: int
    results: list[llm.LLMResult] = field(default_factory=list)
    n: int = 0  # calls attempted in this step (a failed call still used machine time)

    @property
    def used(self) -> int:
        return self.used_before + self.n

    def left(self) -> int:
        return self.limit - self.used

    def complete(self, prompt: str, **kw: Any) -> llm.LLMResult:
        if self.used >= self.limit:
            raise BudgetExceeded(f"model-call budget of {self.limit} reached")
        self.n += 1
        res = llm.complete(prompt, **kw)  # looked up at call time so tests can patch llm.complete
        self.results.append(res)
        return res


@dataclass
class Ctx:
    config: AgentConfig
    emit: Callable[[dict], None]

    def reserve(self) -> int:
        """Calls still needed to finish once evidence is in hand: write (+ check)."""
        return 1 + (1 if self.config.check_answer else 0)


# ---------------------------------------------------------------- external pieces (patchable)


@lru_cache(maxsize=1)
def get_retriever():
    from paperqa.retrieval.search import Retriever

    return Retriever()


def _tool(name: str):
    """Tools are imported lazily: the agent still runs (and abstains cleanly) if one is missing."""
    return importlib.import_module(f"paperqa.tools.{name}")


def _settings():
    from paperqa.config import get_settings

    return get_settings()


# ---------------------------------------------------------------- evidence helpers


def _context(c: Citation) -> str:
    return "\n".join(p for p in (c.before, c.text, c.after) if p)


# Untrusted text (paper chunks, titles, web snippets, metadata) must not be able to close its
# <passage> block and open a forged one: chat-template tokens are dropped and any "<" that could
# start a tag ("</passage>", "<passage id=9>", "< /passage>", "<|im_start|>") becomes "‹".
# Comparisons such as "p < 0.05" or "<= 3" are left alone.
_CHAT_TOKEN = re.compile(r"<\|[^|<>\n]{0,40}\|>")
_TAG_START = re.compile(r"<(?=\s*/|\s*passage|[A-Za-z!?|])", re.I)


def fence(text: str | None) -> str:
    return _TAG_START.sub("‹", _CHAT_TOKEN.sub(" ", text or ""))


def _label(c: Citation) -> str:
    if c.source == "web":
        label = f"WEB: {c.title or ''} ({c.url or ''})"
    elif c.source == "metadata":
        label = f"METADATA: paper record arXiv:{c.arxiv_id}"
    else:
        label = f"PAPER: {c.title} (arXiv:{c.arxiv_id}) - {' > '.join(c.section_path)}"
    return fence(" ".join(label.split()))  # one line: a title cannot add a fake source line


def _passage(i: int, c: Citation, body: str) -> str:
    return f'<passage id="{i}">\n{_label(c)}\n{fence(body)}\n</passage>'


def format_evidence(ev: list[Citation], ids: list[int] | None = None, budget: int = EVIDENCE_CHAR_BUDGET) -> str:
    """Numbered, clearly delimited passages. Neighbour context is included while the budget allows."""
    ids = ids or list(range(1, len(ev) + 1))
    used = sum(len(c.text) for c in ev)
    blocks = []
    for i, c in zip(ids, ev):
        body = c.text
        ctx = _context(c)
        if ctx != c.text and used + len(ctx) - len(c.text) <= budget:
            used += len(ctx) - len(c.text)
            body = ctx
        blocks.append(_passage(i, c, body))
    return "\n\n".join(blocks)


def passage_to_citation(p) -> Citation:
    return Citation(
        n=0, source="web" if getattr(p, "source", "paper") == "web" else "paper", text=p.text,
        chunk_id=p.chunk_id, arxiv_id=p.arxiv_id, title=p.title, section_path=list(p.section_path),
        url=f"https://arxiv.org/abs/{p.arxiv_id}", before=p.before, after=p.after,
    )


def _merge(*lists: list[Citation]) -> list[Citation]:
    seen: set[str] = set()
    out: list[Citation] = []
    for lst in lists:
        for c in lst:
            key = c.chunk_id or c.url or c.text
            if key not in seen:
                seen.add(key)
                out.append(c)
    return out


def _numbered(cs: list[Citation]) -> list[Citation]:
    return [Citation(**{**c.__dict__, "n": i}) for i, c in enumerate(cs, 1)]


def _json(text: str) -> Any:
    return llm.parse_json(text)


# ---------------------------------------------------------------- route


_STOP = {"paper", "papers", "published", "publish", "collection", "which", "what", "list", "many",
         "how", "the", "in", "of", "and", "by", "use", "using", "uses", "about", "were", "was", "are"}


def _years(question: str) -> tuple[int | None, int | None]:
    """Deterministic year range from the wording ("in 2025", "since 2024", "between 2023 and 2024")."""
    q = question.lower()
    m = re.search(r"between\s+((?:19|20)\d\d)\s+and\s+((?:19|20)\d\d)", q) or re.search(
        r"((?:19|20)\d\d)\s*(?:-|–|to)\s*((?:19|20)\d\d)", q)
    if m:
        a, b = sorted((int(m.group(1)), int(m.group(2))))
        return a, b
    m = re.search(r"(?:since|after|from)\s+((?:19|20)\d\d)", q)
    if m:
        return int(m.group(1)) + (1 if "after" in m.group(0) else 0), None
    m = re.search(r"(?:before|until|up to)\s+((?:19|20)\d\d)", q)
    if m:
        return None, int(m.group(1)) - (1 if "before" in m.group(0) else 0)
    ys = re.findall(r"\b((?:19|20)\d\d)\b", q)
    if len(ys) == 1:
        return int(ys[0]), int(ys[0])
    return None, None


_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
_MON = (r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
        r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_DAY = r"(\d{1,2})(?:st|nd|rd|th)?"
_YEAR = r"((?:19|20)\d\d)"


def _iso_day(y: int, m: int, d: int) -> str | None:
    try:
        return datetime.date(y, m, d).isoformat()
    except ValueError:
        return None


def _dates(question: str) -> tuple[str | None, str | None]:
    """Deterministic day-level range from the wording, as inclusive ISO dates: "in October 2026",
    "between November 1 and November 7, 2026", "on 2026-11-12", "from 2026-11-01 to 2026-11-07"."""
    q = question.lower()
    iso = [_iso_day(int(y), int(m), int(d)) for y, m, d in re.findall(r"\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b", q)]
    iso = sorted(d for d in iso if d)
    if iso:
        return iso[0], iso[-1]
    m = re.search(rf"\b{_MON}\s+{_DAY}\s*(?:-|–|to|and|through|until)\s*(?:{_MON}\s+)?{_DAY},?\s+{_YEAR}", q)
    if m:
        m1, d1, m2, d2, y = m.groups()
        a = _iso_day(int(y), _MONTHS[m1[:3]], int(d1))
        b = _iso_day(int(y), _MONTHS[(m2 or m1)[:3]], int(d2))
        if a and b:
            return min(a, b), max(a, b)
    m = re.search(rf"\b{_MON}\s+{_DAY},?\s+{_YEAR}", q)
    if m:
        d = _iso_day(int(m.group(3)), _MONTHS[m.group(1)[:3]], int(m.group(2)))
        if d:
            return d, d
    m = re.search(rf"\b{_MON}\s+(?:of\s+)?{_YEAR}", q)
    if m:
        y, mo = int(m.group(2)), _MONTHS[m.group(1)[:3]]
        return _iso_day(y, mo, 1), _iso_day(y, mo, calendar.monthrange(y, mo)[1])
    return None, None


def _clean_filters(raw: dict, question: str) -> dict:
    """Keep only filters the question actually names (small models invent them)."""
    ql = question.lower()

    def year(v) -> int | None:
        try:
            y = int(v)
        except (TypeError, ValueError):
            return None
        return y if 1990 <= y <= 2100 and str(y) in question else None

    y_from, y_to = _years(question)
    if y_from is None and y_to is None:  # wording gave nothing -> accept model years named in the text
        y_from, y_to = year(raw.get("year_from")), year(raw.get("year_to"))
    authors = [a.strip() for a in raw.get("authors") or [] if isinstance(a, str) and a.strip()
               and a.strip().split()[-1].lower() in ql]
    cats = [c.strip() for c in raw.get("categories") or [] if isinstance(c, str)
            and re.fullmatch(r"[a-z\-]+\.[A-Za-z\-]+", c.strip()) and c.strip().lower() in ql]
    kws = []
    for k in raw.get("keywords") or []:
        if not isinstance(k, str):
            continue
        k = k.strip()
        words = [w for w in re.findall(r"[\w\-]+", k.lower()) if w not in _STOP and not w.isdigit()]
        if words and all(w in ql for w in words) and k.lower() not in kws:
            kws.append(k)
    out = {"year_from": y_from, "year_to": y_to, "authors": authors, "categories": cats, "keywords": kws[:4]}
    d_from, d_to = _dates(question)
    if d_from or d_to:
        out.update(date_from=d_from, date_to=d_to)
        # month names and day numbers are dates, not topic keywords ("published in October")
        out["keywords"] = [k for k in out["keywords"] if not re.fullmatch(rf"{_MON}|\d+", k.lower())]
    # "...with X in the title" / "titles containing X": search titles only. Decided from the wording,
    # not the model, so a small model cannot silently widen it to abstracts.
    if re.search(r"\btitles?\b", ql):
        out["title_keywords"], out["keywords"] = out["keywords"], []
    return out


def route(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    q = state["question"]
    if calls.left() < 1 + ctx.reserve():
        f = _clean_filters({}, q)
        return {"route": "papers", "filters": f, "_path": ["route:papers"],
                "_io": {"input": {"question": q}, "output": {"route": "papers", "skipped": "budget"}}}
    err = None
    try:
        res = calls.complete(P.ROUTE_PROMPT.format(question=q), system=P.ROUTE_SYSTEM, tier="small",
                             max_tokens=300, json_mode=True)
        data = _json(res.text)
        if not isinstance(data, dict):
            raise ValueError("route reply is not a JSON object")
    except Exception as e:  # unparseable or failed -> the safe default route
        err, data = safe_error(e), {}
    r = data.get("route") if data.get("route") in ROUTES else "papers"
    subs = [s.strip() for s in data.get("sub_questions") or [] if isinstance(s, str) and s.strip()]
    subs = list(dict.fromkeys(subs))[:MAX_SUB_QUESTIONS]
    if r == "multi_part" and len(subs) < 2:
        r, subs = "papers", []
    if r != "multi_part":
        subs = []
    filters = _clean_filters(data, q)
    return {"route": r, "sub_questions": subs, "filters": filters, "query": q,
            "_path": [f"route:{r}"],
            "_io": {"input": {"question": q},
                    "output": {"route": r, "sub_questions": subs, "filters": filters, "error": err}}}


# ---------------------------------------------------------------- retrieve


def retrieve(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    from paperqa.retrieval.search import Filters

    f = state.get("filters") or {}
    flt = Filters(year_from=f.get("year_from"), year_to=f.get("year_to"),
                  authors=list(f.get("authors") or []), categories=list(f.get("categories") or []))
    subs = state.get("sub_questions") or []
    queries = subs if subs and state["retries"] == 0 else [state["query"]]
    found: list[Citation] = []
    parts: dict[str, int] = {}  # chunk_id -> which sub-question found it (multi-part grading)
    errors = []
    for j, qu in enumerate(queries):
        try:
            ps = get_retriever().search(qu, mode=ctx.config.retrieval_mode, filters=flt, k=ctx.config.k)
        except Exception as e:  # a search failure is weak retrieval, not a crash
            errors.append(f"{qu!r}: {safe_error(e)}")
            log.warning("retrieval failed for %r: %s", qu, e)
            continue
        found = _merge(found, [passage_to_citation(p) for p in ps])
        for c in found:
            parts.setdefault(c.chunk_id, j)
    # On a retry, keep what the last grade found relevant and add the new passages.
    keep = (state.get("passages") or []) if state["retries"] > 0 else []
    passages = _merge(keep, found)
    return {"passages": passages, "candidates": _merge(state.get("candidates") or [], found),
            "parts": parts if len(queries) > 1 else {}, "_path": ["retrieve"],
            "_io": {"input": {"queries": queries, "filters": f},
                    "output": {"n_found": len(found), "n_passages": len(passages),
                               "chunk_ids": [c.chunk_id for c in passages], "errors": errors or None}}}


# ---------------------------------------------------------------- grade


def _question_text(state: AgentState) -> str:
    subs = state.get("sub_questions") or []
    q = state["question"]
    if not subs:
        return q
    return q + "\nParts to answer:\n" + "\n".join(f"  {i}. {sq}" for i, sq in enumerate(subs, 1))


def _grade_blocks(ps: list[Citation], subs: list[str], parts: dict[str, int]) -> str:
    """Passages for the grader. For a multi-part question they are grouped under the sub-question
    that retrieved them: the small model otherwise grades everything against one part only."""
    out, last = [], None
    for i, c in enumerate(ps, 1):
        part = parts.get(c.chunk_id or "")
        if part is not None and part != last and part < len(subs):
            out.append(f'### Passages found for part {part + 1}: "{subs[part]}"')
            last = part
        out.append(_passage(i, c, c.text[:GRADE_CHARS]))
    return "\n\n".join(out)


def grade(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    ps = state.get("passages") or []
    need = ctx.config.min_relevant_passages
    if not ps:
        return {"grades": [], "graded_ok": False, "missing": "no passages were found", "passages": [],
                "_path": ["grade:fail"], "_io": {"output": {"n_passages": 0}}}
    if calls.left() < 1 + ctx.reserve():
        return {"abstain_reason": "model-call budget exhausted before grading", "_path": ["grade:budget"],
                "_io": {"output": {"skipped": "budget"}}}
    blocks = _grade_blocks(ps, state.get("sub_questions") or [], state.get("parts") or {})
    err = None
    try:
        res = calls.complete(P.GRADE_PROMPT.format(question=_question_text(state), passages=blocks),
                             system=P.GRADE_SYSTEM, tier="small", max_tokens=300, json_mode=True)
        data = _json(res.text)
        rel = _relevant_ids(data, len(ps))
        missing = str(data.get("missing") or "") if isinstance(data, dict) else ""
    except BudgetExceeded:
        raise
    except Exception as e:  # unparseable grade -> keep everything and let the check step guard
        err, rel, missing = safe_error(e), set(range(1, len(ps) + 1)), ""
    grades = [i in rel for i in range(1, len(ps) + 1)]
    ok = sum(grades) >= need
    # Multi-part: the small grader often judges everything against one part. When the grade passes
    # but a part got no relevant passage, keep that part's top-ranked passage too; the writer may
    # use it and the check step still removes anything it does not support.
    rescued: list[int] = []
    parts = state.get("parts") or {}
    if ok and parts:
        covered = {parts.get(c.chunk_id) for c, g in zip(ps, grades) if g}
        for i, c in enumerate(ps, 1):
            part = parts.get(c.chunk_id)
            if part is not None and part not in covered:
                covered.add(part)
                rescued.append(i)
    kept = [c for i, c in enumerate(ps, 1) if grades[i - 1] or i in rescued]
    if ok:
        # The writer sees the graded passages first, then the rest of the top-ranked ones: the small
        # grader misses relevant passages more often than it admits irrelevant ones, and the writer
        # (and the check step) only use what actually answers the question.
        rest = [c for i, c in enumerate(ps, 1) if not grades[i - 1] and i not in rescued]
        kept += rest[: max(0, ctx.config.k - len(kept))]
    return {"grades": grades, "graded_ok": ok, "passages": kept,
            "missing": missing or ("" if ok else "passages that directly answer the question"),
            "_path": [f"grade:{'pass' if ok else 'fail'}"],
            "_io": {"input": {"n_passages": len(ps)},
                    "output": {"relevant": sorted(rel), "rescued": rescued or None, "missing": missing,
                               "pass": ok, "error": err}}}


def _relevant_ids(data: Any, n: int) -> set[int]:
    ids: set[int] = set()
    if isinstance(data, dict):
        if isinstance(data.get("relevant"), list):
            raw = data["relevant"]
        elif isinstance(data.get("grades"), list):  # [{"id": 1, "relevant": true}, ...]
            raw = [g.get("id") for g in data["grades"] if isinstance(g, dict) and g.get("relevant")]
        else:
            raise ValueError("grade reply has no 'relevant' list")
    elif isinstance(data, list):
        raw = data
    else:
        raise ValueError("grade reply is not JSON")
    for x in raw:
        try:
            i = int(x)
        except (TypeError, ValueError):
            continue
        if 1 <= i <= n:
            ids.add(i)
    return ids


# ---------------------------------------------------------------- rewrite


def rewrite(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    q, old = state["question"], state.get("query") or state["question"]
    missing = state.get("missing") or "passages that directly answer the question"
    err, new = None, ""
    try:
        res = calls.complete(P.REWRITE_PROMPT.format(question=q, query=old, missing=missing),
                             system=P.REWRITE_SYSTEM, tier="small", max_tokens=100, json_mode=True)
        data = _json(res.text)
        new = str(data.get("query") or "").strip() if isinstance(data, dict) else ""
    except BudgetExceeded:
        raise
    except Exception as e:
        err = safe_error(e)
    if not new or new.lower() == old.lower():
        new = f"{q} {missing}".strip()
    return {"query": new[:300], "retries": state["retries"] + 1, "_path": ["rewrite"],
            "_io": {"input": {"query": old, "missing": missing}, "output": {"query": new, "error": err}}}


# ---------------------------------------------------------------- web search


def web_search(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    q = state["question"]
    n = state["web_searches"] + 1
    err = None
    try:
        results = _tool("web").search(q, max_results=_settings().web_max_results)
    except Exception as e:  # missing tool or failure = no results
        err, results = safe_error(e), []
    web = [Citation(n=0, source="web", text=(r.snippet or "").strip(), title=r.title, url=r.url)
           for r in results[:_settings().web_max_results] if (r.snippet or "").strip()]
    out: dict = {"web_searches": n, "_io": {"input": {"query": q},
                                            "output": {"n_results": len(web), "urls": [w.url for w in web],
                                                       "error": err}}}
    if not web:
        reason = ("the question is outside the paper collection and the web search found nothing"
                  if state["route"] == "out_of_scope" else
                  "neither the papers nor the web search had an answer")
        return {**out, "abstain_reason": reason, "_path": ["web_search:empty"]}
    paper = [c for c in state.get("passages") or [] if c.source == "paper"]
    return {**out, "passages": paper + web, "used_web": True,
            "candidates": _merge(state.get("candidates") or [], web), "_path": ["web_search"]}


# ---------------------------------------------------------------- metadata


def _meta_text(row: dict) -> str:
    authors = row.get("authors") or []
    if isinstance(authors, str):
        authors = [authors]
    a = ", ".join(authors[:6]) + (" et al." if len(authors) > 6 else "")
    cats = row.get("categories") or []
    abstract = (row.get("abstract") or "").strip().replace("\n", " ")
    if len(abstract) > META_ABSTRACT_CHARS:
        abstract = abstract[:META_ABSTRACT_CHARS].rsplit(" ", 1)[0] + " ..."
    return (f"Title: {row.get('title', '')}\nAuthors: {a}\nPublished: {str(row.get('published', ''))[:10]}\n"
            f"Categories: {', '.join(cats) if isinstance(cats, list) else cats}\nAbstract: {abstract}")


# "Which / how many / list papers ..." questions are answered straight from the rows (no writer
# call); anything else about paper records ("who are the authors of X") goes to the writer.
_PAPERS = r"(?:papers|articles|publications|preprints|titles)"
_LIST_Q = re.compile(
    rf"\bhow\s+many\s+(?:\S+\s+){{0,2}}?{_PAPERS}\b"
    r"|\b(?:which|what)\s+(?:(?!(?:is|are|was|were|do|does|did|has|have|categor\w*|authors?)\b)\S+\s+){0,2}?"
    r"(?:papers?|articles?|publications?|preprints?)\b"
    rf"|^\W*(?:please\s+)?(?:list|name|show|enumerate|find|give\s+me)\b.*\b{_PAPERS}\b"
    rf"|\bare\s+there\s+(?:any\s+)?(?:\S+\s+){{0,2}}?{_PAPERS}\b",
    re.I)
_NOT_LIST_Q = re.compile(
    r"\b(?:most|fewest|least|average|mean|median|per\s+(?:day|week|month|year)|when|"
    r"(?:which|what)\s+(?:publication\s+)?dates?|authors?\s+of)\b", re.I)


def is_list_question(question: str) -> bool:
    return bool(_LIST_Q.search(question)) and not _NOT_LIST_Q.search(question)


def _one_line(text: str | None) -> str:
    # a title must not add lines or citation markers to the answer
    return re.sub(r"\[(\d+)\]", r"(\1)", " ".join(str(text or "").split()))


def list_answer(rows: list[dict], total: int) -> str:
    """The answer to a which/how-many/list question, built from the rows: a count line, then one
    cited line per paper ("- <title> (published <YYYY-MM-DD>) [n]")."""
    n = len(rows)
    total = max(total, n)
    if total == 1:
        head = "1 paper matches:"
    elif total > n:
        head = f"{total} papers match (the newest {n} are listed):"
    else:
        head = f"{total} papers match:"
    lines = [head]
    for i, r in enumerate(rows, 1):
        date = str(r.get("published") or "")[:10]
        lines.append(f"- {_one_line(r.get('title'))}" + (f" (published {date})" if date else "") + f" [{i}]")
    return "\n".join(lines)


# "On which date were the most papers published?" -> counts per publication date.
_DATE_STATS_Q = re.compile(
    r"\b(?:most|fewest|least|busiest)\b.*\b(?:dates?|days?)\b|\b(?:dates?|days?)\b.*\b(?:most|fewest|least)\b",
    re.I)


def is_date_stats_question(question: str) -> bool:
    return bool(_DATE_STATS_Q.search(question))


def date_stats_answer(counts: list[dict], rows: list[dict], fewest: bool) -> str:
    """A lead-in naming the date(s) with the most (or fewest) papers and the count, then the papers
    from those dates in the cited line format of `list_answer`."""
    best = min(c["n"] for c in counts) if fewest else max(c["n"] for c in counts)
    days = sorted(c["date"] for c in counts if c["n"] == best)
    when = days[0] if len(days) == 1 else ", ".join(days[:-1]) + " and " + days[-1]
    shown = f" (the newest {len(rows)} are listed)" if len(rows) < best * len(days) else ""
    head = (f"The {'fewest' if fewest else 'most'} papers were published on {when}, with {best} "
            f"paper{'s' if best != 1 else ''}{' each' if len(days) > 1 else ''}{shown}:")
    lines = [head]
    for i, r in enumerate(rows, 1):
        lines.append(f"- {_one_line(r.get('title'))} (published {str(r.get('published') or '')[:10]}) [{i}]")
    return "\n".join(lines)


def _date_stats(mod, mq, question: str) -> tuple[str | None, list[dict]]:
    fewest = bool(re.search(r"\b(?:fewest|least)\b", question, re.I))
    counts = mod.date_counts(mq, top=10, fewest=fewest)
    if not counts:
        return None, []
    best = min(c["n"] for c in counts) if fewest else max(c["n"] for c in counts)
    rows: list[dict] = []
    for d in sorted((c["date"] for c in counts if c["n"] == best), reverse=True):
        day = mod.MetadataQuery(**{**mq.__dict__, "date_from": d, "date_to": d, "limit": META_LIST_LIMIT})
        rows += mod.query_papers(day) or []
    rows = rows[:META_LIST_LIMIT]
    return date_stats_answer(counts, rows, fewest), rows


def metadata(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    f = state.get("filters") or {}
    err, rows, stats_answer = None, [], None
    listing = is_list_question(state["question"])
    try:
        mod = _tool("metadata")
        mq = mod.MetadataQuery(year_from=f.get("year_from"), year_to=f.get("year_to"),
                               authors=list(f.get("authors") or []), categories=list(f.get("categories") or []),
                               keywords=list(f.get("keywords") or []),
                               limit=META_LIST_LIMIT if listing else META_LIMIT)
        if f.get("title_keywords"):
            mq.title_keywords = list(f["title_keywords"])
        mq.date_from, mq.date_to = f.get("date_from"), f.get("date_to")
        if is_date_stats_question(state["question"]) and hasattr(mod, "date_counts"):
            stats_answer, rows = _date_stats(mod, mq, state["question"])
        if stats_answer is None:
            rows = mod.query_papers(mq) or []
        limit = getattr(mq, "limit", 20)
        total = len(rows)
        if stats_answer is None and len(rows) >= limit and hasattr(mod, "count_papers"):
            total = mod.count_papers(mq)
    except Exception as e:
        err, limit, total = safe_error(e), 20, len(rows)
        log.warning("metadata query failed: %s", e)
    ev = [Citation(n=0, source="metadata", text=_meta_text(r), arxiv_id=r.get("arxiv_id"), title=r.get("title"),
                   url=f"https://arxiv.org/abs/{r.get('arxiv_id')}") for r in rows]
    io = {"input": {"filters": f}, "output": {"n_rows": len(rows), "arxiv_ids": [c.arxiv_id for c in ev],
                                              "error": err}}
    if not ev:
        return {"abstain_reason": "no paper in the collection matches those details", "_path": ["metadata:empty"],
                "_io": io}
    if total > len(ev):
        note = f"(The paper-list search matched {total} papers in total; only the newest {len(ev)} are shown.)"
    else:
        note = f"(The paper-list search matched {len(ev)} papers in total; all are shown.)"
    io["output"]["total"] = total
    out = {"passages": ev, "candidates": ev, "missing": note, "_path": ["metadata"], "_io": io}
    if stats_answer is not None:
        out["meta_answer"] = stats_answer
        io["output"]["date_stats"] = True
    elif listing:
        out["meta_answer"] = list_answer(rows, total)
        io["output"]["list_answer"] = True
    return out


# ---------------------------------------------------------------- write


def write(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    ev = state.get("passages") or []
    if not ev:
        return {"abstain_reason": "no usable passages", "_path": ["write:empty"], "_io": {}}
    if state.get("meta_answer"):  # a paper list built from the metadata rows: no model call
        text = state["meta_answer"]
        return {"answer": text, "_path": ["write"],
                "_io": {"input": {"n_passages": len(ev)}, "output": {"answer": text, "from_rows": True}}}
    if calls.left() < ctx.reserve():
        return {"abstain_reason": "model-call budget exhausted before writing", "_path": ["write:budget"],
                "_io": {"output": {"skipped": "budget"}}}
    subs = state.get("sub_questions") or []
    sub_txt = ("\nAnswer each part: " + " | ".join(subs)) if subs else ""
    extra = ""
    if any(c.source == "metadata" for c in ev):
        extra = ("\n" + state["missing"] if state.get("missing") else "") + P.WRITE_METADATA_RULE
    prompt = P.WRITE_PROMPT.format(passages=format_evidence(ev), question=state["question"],
                                   sub_questions=sub_txt, extra=extra)
    try:
        res = calls.complete(prompt, system=P.WRITE_SYSTEM, tier="strong", max_tokens=700)
    except BudgetExceeded:
        raise
    except Exception as e:
        return {"abstain_reason": f"the answer could not be written ({safe_error(e)})", "_path": ["write:error"],
                "_io": {"output": {"error": safe_error(e)}}}
    text = cl.normalize(res.text)
    valid = [k for k in cl.cites_in(text) if 1 <= k <= len(ev)]
    io = {"input": {"n_passages": len(ev)}, "output": {"answer": text}}
    if not valid:
        why = "the passages do not contain the answer" if P.ABSTAIN.lower().rstrip(".") in text.lower() \
            else "the written answer cited no passage"
        return {"answer": text, "abstain_reason": why, "_path": ["write"], "_io": io}
    return {"answer": text, "_path": ["write"], "_io": io}


# ---------------------------------------------------------------- check


def check(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    ev = state.get("passages") or []
    claims = cl.split_claims(state.get("answer") or "")
    cited = [c for c in claims if any(1 <= k <= len(ev) for k in c.cites)]
    uncited = [c for c in claims if c not in cited and not cl.is_lead_in(c)]
    if not cited:
        return {"abstain_reason": "no claim in the answer cites a passage", "_path": ["check:fail"],
                "_io": {"output": {"n_claims": len(claims)}}}
    if state.get("meta_answer") and state.get("answer") == state["meta_answer"]:
        return _check_rows(ev, claims, cited)
    if calls.left() < 1:
        return {"abstain_reason": "model-call budget exhausted before the answer could be checked",
                "_path": ["check:budget"], "_io": {"output": {"skipped": "budget"}}}
    ids = sorted({k for c in cited for k in c.cites if 1 <= k <= len(ev)})
    claim_txt = "\n".join(
        f"{i}. {cl._CITE.sub('', c.text).strip()} (cites: {', '.join(f'[{k}]' for k in c.cites)})"
        for i, c in enumerate(cited, 1))
    prompt = P.CHECK_PROMPT.format(passages=format_evidence([ev[k - 1] for k in ids], ids=ids), claims=claim_txt,
                                   n=len(cited), ids=", ".join(str(i) for i in range(1, len(cited) + 1)))
    try:
        res = calls.complete(prompt, system=P.CHECK_SYSTEM, tier="small", max_tokens=200 + 25 * len(cited),
                             json_mode=True)
        ok_ids = _supported_ids(_json(res.text), len(cited))
    except BudgetExceeded:
        raise
    except Exception as e:  # an answer that could not be verified does not reach the user
        return {"abstain_reason": f"the answer could not be verified ({safe_error(e)})", "_path": ["check:error"],
                "_io": {"output": {"error": safe_error(e)}}}
    # Deterministic second opinion: a figure the cited passages never mention is not supported.
    bad_numbers: dict[int, list[str]] = {}
    for i, c in enumerate(cited, 1):
        src = "\n".join(f"{ev[k - 1].title or ''}\n{_context(ev[k - 1])}" for k in c.cites if 1 <= k <= len(ev))
        nums = cl.unsupported_numbers(c.text, src)
        if nums and i in ok_ids:
            bad_numbers[i] = nums
            ok_ids.discard(i)
    supported = {id(c) for i, c in enumerate(cited, 1) if i in ok_ids}
    kept = [c for c in claims if id(c) in supported or (c not in cited and cl.is_lead_in(c))]
    removed = [c.text for c in claims if c not in kept]
    io = {"input": {"n_claims": len(claims), "n_cited": len(cited), "n_uncited": len(uncited)},
          "output": {"supported": sorted(ok_ids), "removed": removed,
                     "unsupported_numbers": {str(k): v for k, v in bad_numbers.items()} or None}}
    if not any(id(c) in supported and not cl.is_meta(c) for c in cited):
        # Only "the passages do not mention ..." remarks survived: that is not an answer.
        return {"answer": "", "abstain_reason": "no claim in the answer was supported by its passages",
                "_path": ["check:fail"], "_io": io}
    return {"answer": cl.join_claims(kept), "_path": ["check:pass" if not removed else "check:partial"], "_io": io}


def _check_rows(ev: list[Citation], claims: list, cited: list) -> dict:
    """Check for a paper list built from the metadata rows: each line must name the title of the
    record it cites (true by construction, so no model call). The uncited count line is kept as
    the list's lead-in."""
    ok = [c for c in cited
          if all(cl.normalize(_one_line(ev[k - 1].title)) in c.text for k in c.cites if 1 <= k <= len(ev))]
    keep = {id(c) for c in ok}
    kept = [c for c in claims if id(c) in keep or (c not in cited and cl.is_lead_in(c))]
    removed = [c.text for c in claims if c not in kept]
    io = {"input": {"n_claims": len(claims), "n_cited": len(cited), "from_rows": True},
          "output": {"supported": [i for i, c in enumerate(cited, 1) if id(c) in keep], "removed": removed}}
    if not ok:
        return {"answer": "", "abstain_reason": "no claim in the answer was supported by its passages",
                "_path": ["check:fail"], "_io": io}
    return {"answer": cl.join_claims(kept), "_path": ["check:pass" if not removed else "check:partial"], "_io": io}


def _supported_ids(data: Any, n: int) -> set[int]:
    ok: set[int] = set()
    if isinstance(data, dict) and isinstance(data.get("claims"), list):
        for i, c in enumerate(data["claims"], 1):
            if not isinstance(c, dict):
                continue
            try:
                cid = int(c.get("id", i))
            except (TypeError, ValueError):
                continue
            sup = c.get("supported")
            if (sup is True or str(sup).lower() == "true") and 1 <= cid <= n:
                ok.add(cid)
        return ok
    if isinstance(data, dict) and isinstance(data.get("supported"), list):
        return {int(x) for x in data["supported"] if str(x).isdigit() and 1 <= int(x) <= n}
    if isinstance(data, dict) and isinstance(data.get("unsupported"), list):
        bad = {int(x) for x in data["unsupported"] if str(x).isdigit()}
        return set(range(1, n + 1)) - bad
    raise ValueError("check reply has no 'claims' list")


# ---------------------------------------------------------------- terminal steps


def finish(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    """The `return` step: renumber [n] markers contiguously and attach the cited passages."""
    ev = state.get("passages") or []
    text, order = cl.renumber(state.get("answer") or "", len(ev))
    cites = [Citation(**{**ev[old - 1].__dict__, "n": new}) for new, old in enumerate(order, 1)]
    return {"answer": text, "citations": cites, "abstained": False, "_path": ["return"],
            "_io": {"output": {"n_citations": len(cites), "sources": sorted({c.source for c in cites})}}}


def abstain(state: AgentState, ctx: Ctx, calls: Calls) -> dict:
    reason = state.get("abstain_reason") or "no passages answered the question"
    q = state["question"]
    if state["route"] == "out_of_scope":
        msg = f'"{q}" is outside the research-paper collection, and the web search found no answer.'
    else:
        tried = ["the paper collection"]
        if state["retries"]:
            tried.append("a rewritten search query")
        if state["web_searches"]:
            tried.append("a web search")
        msg = f"{P.ABSTAIN} Searched {', '.join(tried)} for: \"{q}\" ({reason})."
        missing = state.get("missing") or ""
        if missing and state["route"] != "metadata" and missing not in reason:
            msg += f" Missing: {missing.rstrip('.')}."
    closest = _numbered((state.get("candidates") or [])[:N_CLOSEST])
    return {"answer": msg, "citations": [], "closest": closest, "abstained": True, "_path": ["abstain"],
            "_io": {"output": {"reason": reason, "n_closest": len(closest)}}}
