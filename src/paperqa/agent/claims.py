"""Answer text helpers: split an answer into cited claims, drop claims, renumber [n] markers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_CITE = re.compile(r"\[(\d+)\]")
_CITE_GROUP = re.compile(r"(?:\s*\[\d+(?:\s*,\s*\d+)*\])+")
# "[1, 3]" -> "[1][3]"
_MULTI = re.compile(r"\[(\d+(?:\s*,\s*\d+)+)\]")
# Sentence boundary: end punctuation (optionally followed by citations) then whitespace + capital/digit.
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(*])")
_LIST_ITEM = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")
_ABBREV = re.compile(r"\b(?:et al|e\.g|i\.e|vs|Fig|Eq|Sec|approx|cf)\.$", re.I)


@dataclass
class Claim:
    id: int
    text: str
    cites: list[int] = field(default_factory=list)
    line: int = 0  # which line of the answer it came from (keeps list formatting)


_LATEX_INLINE = re.compile(r"\$\$?([^$]{1,200}?)\$?\$")


def delatex(text: str) -> str:
    r"""Plain text from the inline LaTeX some models write anyway: "$2 \times 10^{-5}$" -> "2 x 10^-5"."""
    if "$" not in text and "\\" not in text:
        return text
    text = _LATEX_INLINE.sub(lambda m: m.group(1), text)
    for a, b in ((r"\times", "x"), (r"\cdot", "*"), (r"\approx", "~"), (r"\leq", "<="), (r"\geq", ">="),
                 (r"\le", "<="), (r"\ge", ">="), (r"\%", "%"), (r"\pm", "+/-"), (r"\,", " "), (r"\sim", "~")):
        text = text.replace(a, b)
    text = re.sub(r"\\(?:text|mathrm|mathbf|textbf|emph)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\^\{([^{}]*)\}", r"^\1", text)
    text = re.sub(r"_\{([^{}]*)\}", r"_\1", text)
    return text


def normalize(text: str) -> str:
    """Canonical citation form: "[1, 2]" -> "[1][2]"; "claim. [1]" -> "claim [1]."."""
    text = delatex(text)
    # "[Passage 2]" / "[source 2]" -> "[2]"
    text = re.sub(r"\[\s*(?:passage|source|ref)\s*(\d+)\s*\]", r"[\1]", text, flags=re.I)
    text = _MULTI.sub(lambda m: "".join(f"[{n.strip()}]" for n in m.group(1).split(",")), text)
    # Echoed numbering glued to a marker: "changes (1)[1]" / "changes (1) [1]" / "[1](1)" -> just the marker.
    text = re.sub(r"\s*\(\d+(?:\s*,\s*\d+)*\)\s*(?=\[\d+\])", " ", text)
    text = re.sub(r"(\[\d+\])\s*\(\d+(?:\s*,\s*\d+)*\)", r"\1", text)
    text = re.sub(r"([.!?])((?:\s*\[\d+\])+)", lambda m: m.group(2).rstrip() + m.group(1), text)
    return text.strip()


def cites_in(text: str) -> list[int]:
    out: list[int] = []
    for m in _CITE.findall(text):
        if int(m) not in out:
            out.append(int(m))
    return out


def split_claims(text: str) -> list[Claim]:
    """One claim per sentence (list items and lines are split first)."""
    claims: list[Claim] = []
    for li, line in enumerate(normalize(text).splitlines()):
        if not line.strip():
            continue
        # A list item is one claim (titles may contain ". " that is not a sentence end).
        parts = [line] if _LIST_ITEM.match(line) else _SENT.split(line)
        merged: list[str] = []
        for p in parts:  # re-join splits made after abbreviations like "et al."
            if merged and _ABBREV.search(merged[-1]):
                merged[-1] += " " + p
            else:
                merged.append(p)
        for s in merged:
            if s.strip():
                claims.append(Claim(id=len(claims) + 1, text=s.strip(), cites=cites_in(s), line=li))
    return claims


_NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    return {m.replace(",", "").rstrip(".") for m in _NUM.findall(text)}


def unsupported_numbers(claim: str, sources: str) -> list[str]:
    """Numbers in a claim (3+ digits, or with a decimal point) that no cited source contains.

    A cheap deterministic guard for the small checker, which tends to wave through
    near-miss figures such as "59300" for "5930". Short integers are skipped because
    sources often spell them out ("three epochs").
    """
    body = _CITE.sub(" ", _LIST_ITEM.sub("", claim, count=1))
    have = _numbers(sources)
    return sorted(n for n in _numbers(body) if (len(n) >= 3 or "." in n) and n not in have)


_META = re.compile(
    r"\b(?:passages?|sources?|context|documents?|provided (?:text|information))\b[^.]*?"
    r"\b(?:do(?:es)? not|don't|doesn't|did not|no information|not (?:mention|provide|contain|cover|specify|state))",
    re.I)


def is_meta(c: Claim) -> bool:
    """A statement about the passages rather than the subject ("the passages do not mention X")."""
    return bool(_META.search(c.text))


def is_lead_in(c: Claim) -> bool:
    """Uncited connective text that states no fact, e.g. "The papers are:" or a heading."""
    t = c.text.strip().strip("*#").strip()
    return not c.cites and (t.endswith(":") or len(t.split()) <= 3)


def join_claims(claims: list[Claim]) -> str:
    lines: dict[int, list[str]] = {}
    for c in claims:
        lines.setdefault(c.line, []).append(c.text)
    return "\n".join(" ".join(parts) for _, parts in sorted(lines.items())).strip()


def renumber(text: str, n_sources: int) -> tuple[str, list[int]]:
    """Map the cited source numbers to 1..m in order of first appearance.

    Returns the rewritten text and, for each new number (index + 1), the old source number.
    Markers that point outside 1..n_sources are removed.
    """
    text = normalize(text)
    order: list[int] = []
    for m in _CITE.findall(text):
        k = int(m)
        if 1 <= k <= n_sources and k not in order:
            order.append(k)
    new = {old: i + 1 for i, old in enumerate(order)}

    def sub(m: re.Match) -> str:
        k = int(m.group(1))
        return f"[{new[k]}]" if k in new else ""

    out = _CITE.sub(sub, text)
    out = re.sub(r"(\[\d+\])(?:\1)+", r"\1", out)  # "[1][1]" -> "[1]"
    out = re.sub(r"[ \t]+([.,;:!?])", r"\1", out)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return out.strip(), order
