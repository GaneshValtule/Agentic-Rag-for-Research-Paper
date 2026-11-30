"""Test set format and gold-passage matching.

One JSON object per line in data/testset/questions.jsonl:

{
  "id": "q001",
  "type": "single_fact",            # single_fact | comparison | table_equation | metadata | uncovered
  "question": "...",
  "expected_answer": "...",         # for `uncovered`: what a correct fallback/abstention looks like
  "expected_route": "papers",       # papers | metadata | multi_part | out_of_scope
  "gold": [{"arxiv_id": "2106.09685", "quote": "a short exact phrase from the passage"}],
  "injection": false                # true for the prompt-injection cases
}

Gold passages are labelled by arXiv id + a quote rather than chunk id, so labels
survive re-chunking. A retrieved passage counts as correct when it comes from the
same paper and contains the quote (compared on lowercase letters and digits only,
which absorbs PDF hyphenation and whitespace differences).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

QUESTION_TYPES = ("single_fact", "comparison", "table_equation", "metadata", "uncovered")
_norm = re.compile(r"[^a-z0-9]")


def norm(s: str) -> str:
    return _norm.sub("", s.lower())


@dataclass
class Gold:
    arxiv_id: str
    quote: str = ""


@dataclass
class Question:
    id: str
    type: str
    question: str
    expected_answer: str = ""
    expected_route: str = ""
    gold: list[Gold] = field(default_factory=list)
    injection: bool = False


def load(path: str | Path) -> list[Question]:
    out = []
    for i, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        d = json.loads(line)
        if d["type"] not in QUESTION_TYPES:
            raise ValueError(f"line {i}: unknown type {d['type']!r}")
        d["gold"] = [Gold(**g) for g in d.get("gold", [])]
        out.append(Question(**d))
    return out


def is_gold(arxiv_id: str, text: str, gold: list[Gold]) -> bool:
    t = norm(text)
    return any(g.arxiv_id == arxiv_id and (not g.quote or norm(g.quote) in t) for g in gold)
