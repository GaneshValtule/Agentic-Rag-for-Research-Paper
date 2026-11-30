"""Structure-aware chunking.

Rules (from the spec):
- Chunks of roughly 300-500 tokens that end at paragraph boundaries, never crossing sections.
- An equation stays with the paragraph before it (introduces it) and after it (explains it).
- A table is one chunk with its caption and is never split, whatever its size.
- A figure caption is its own chunk, linked to the section that refers to it.
- The text that gets embedded is prefixed with the paper title and section path,
  so the chunk makes sense on its own.
"""

from __future__ import annotations

import hashlib
import math
import re
import uuid
from dataclasses import dataclass, field

import tiktoken

from paperqa.ingest.tei import Block, ParsedPaper, table_to_text

_enc = tiktoken.get_encoding("cl100k_base")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")
CHUNK_NS = uuid.UUID("6f1c2a52-8f0e-4d8a-9a51-3c1f0b7f2e10")


def n_tokens(s: str) -> int:
    return len(_enc.encode(s, disallowed_special=()))


@dataclass
class Unit:
    text: str
    tokens: int
    has_equation: bool = False

    def merge(self, other: "Unit") -> "Unit":
        return Unit(
            self.text + "\n" + other.text,
            self.tokens + other.tokens + 1,
            self.has_equation or other.has_equation,
        )


@dataclass
class Chunk:
    arxiv_id: str
    ord: int
    section_idx: int
    section_path: list[str]
    kind: str  # text | table | figure
    text: str
    embed_text: str
    n_tokens: int
    has_equation: bool = False
    text_hash: str = ""
    chunk_id: str = ""
    extra: dict = field(default_factory=dict)

    def row(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "arxiv_id": self.arxiv_id,
            "ord": self.ord,
            "section_idx": self.section_idx,
            "section_path": self.section_path,
            "kind": self.kind,
            "text": self.text,
            "text_hash": self.text_hash,
            "n_tokens": self.n_tokens,
            "has_equation": self.has_equation,
        }


def _split_long(text: str, limit: int) -> list[str]:
    """Split an over-long paragraph at sentence boundaries into pieces of at most `limit` tokens."""
    pieces, cur, cur_t = [], [], 0
    for sent in _SENT.split(text):
        t = n_tokens(sent)
        if cur and cur_t + t > limit:
            pieces.append(" ".join(cur))
            cur, cur_t = [], 0
        cur.append(sent)
        cur_t += t
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def build_units(blocks: list[Block], max_tokens: int) -> list[Unit]:
    """Paragraph-level units, with each equation glued to its neighbouring paragraphs."""
    units: list[Unit] = []
    glue_next = False
    for b in blocks:
        if b.kind == "formula":
            u = Unit(b.text, n_tokens(b.text), has_equation=True)
            if units:
                units[-1] = units[-1].merge(u)
            else:
                units.append(u)
            glue_next = True
            continue
        # Long paragraphs are split in halves-of-max so an equation unit stays near the max size.
        t = n_tokens(b.text)
        pieces = [b.text] if t <= max_tokens else _split_long(b.text, max_tokens // 2)
        for i, piece in enumerate(pieces):
            u = Unit(piece, n_tokens(piece))
            if glue_next and i == 0 and units:
                units[-1] = units[-1].merge(u)
            else:
                units.append(u)
        glue_next = False
    return units


def pack(units: list[Unit], max_tokens: int) -> list[Unit]:
    """Greedy packing into balanced chunks: n = ceil(total/max), each aiming for total/n tokens."""
    total = sum(u.tokens for u in units)
    if not units:
        return []
    target = total / max(1, math.ceil(total / max_tokens))
    out: list[Unit] = []
    cur: Unit | None = None
    for u in units:
        if cur is None:
            cur = u
        elif cur.tokens + u.tokens > max_tokens or cur.tokens >= target:
            out.append(cur)
            cur = u
        else:
            cur = cur.merge(u)
    out.append(cur)
    return out


def _prefix(title: str, path: list[str]) -> str:
    return f"{title}\nSection: {' > '.join(path)}\n\n"


def chunk_paper(arxiv_id: str, paper: ParsedPaper, title: str, abstract: str, max_tokens: int = 500) -> list[Chunk]:
    chunks: list[Chunk] = []

    def add(section_idx: int, path: list[str], kind: str, text: str, has_eq: bool = False) -> None:
        embed = _prefix(title, path) + text
        chunks.append(
            Chunk(arxiv_id, len(chunks), section_idx, path, kind, text, embed, n_tokens(text), has_eq)
        )

    abstract = abstract or paper.abstract
    if abstract:
        add(-1, ["Abstract"], "text", abstract)

    figs_by_section: dict[int | None, list] = {}
    for f in paper.figures:
        figs_by_section.setdefault(f.section_idx, []).append(f)

    for sec in paper.sections:
        for u in pack(build_units(sec.blocks, max_tokens), max_tokens):
            add(sec.idx, sec.path, "text", u.text, u.has_equation)
        # Tables/figures come after the section's text so text neighbours stay contiguous in `ord`.
        for f in figs_by_section.pop(sec.idx, []):
            if f.kind == "table":
                add(sec.idx, sec.path, "table", table_to_text(f))
            elif f.caption:
                add(sec.idx, sec.path, "figure", f"{f.label}: {f.caption}")
    for f in (f for figs in figs_by_section.values() for f in figs):  # unlinked leftovers
        text = table_to_text(f) if f.kind == "table" else f"{f.label}: {f.caption}"
        if f.kind == "table" or f.caption:
            add(-2, ["Unplaced figures and tables"], f.kind, text)

    seen: dict[str, int] = {}
    for c in chunks:
        h = hashlib.sha256(c.embed_text.encode()).hexdigest()
        dup = seen.get(h, 0)
        seen[h] = dup + 1
        c.text_hash = h
        c.chunk_id = str(uuid.uuid5(CHUNK_NS, f"{arxiv_id}:{h}:{dup}"))
    return chunks
