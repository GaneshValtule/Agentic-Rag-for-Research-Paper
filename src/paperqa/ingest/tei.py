"""Turn GROBID TEI XML into a structured paper.

What we keep, and how:
- Sections: GROBID emits flat <div>s; we rebuild the hierarchy from heading numbers
  ("3", "3.2", "A.1") so every block carries its section path.
- Equations: <formula> elements stay as their own blocks so the chunker can glue them
  to the sentences that introduce and explain them.
- Tables and figures: kept whole with their captions, and linked to the first section
  that refers to them (falling back to the section they appear in).
- References: the bibliography is pulled out of the searchable text and returned as metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from lxml import etree

TEI = "http://www.tei-c.org/ns/1.0"
NS = {"t": TEI}
XML_ID = "{http://www.w3.org/XML/1998/namespace}id"


@dataclass
class Block:
    kind: str  # "p" | "formula"
    text: str


@dataclass
class Section:
    idx: int
    path: list[str]
    blocks: list[Block] = field(default_factory=list)


@dataclass
class Figure:
    id: str
    kind: str  # "figure" | "table"
    label: str
    caption: str
    table_rows: list[list[str]] = field(default_factory=list)
    section_idx: int | None = None


@dataclass
class ParsedPaper:
    title: str
    abstract: str
    sections: list[Section]
    figures: list[Figure]
    references: list[dict]

    @property
    def stats(self) -> dict:
        return {
            "sections": len(self.sections),
            "paragraphs": sum(b.kind == "p" for s in self.sections for b in s.blocks),
            "equations": sum(b.kind == "formula" for s in self.sections for b in s.blocks),
            "tables": sum(f.kind == "table" for f in self.figures),
            "tables_with_cells": sum(f.kind == "table" and bool(f.table_rows) for f in self.figures),
            "figures": sum(f.kind == "figure" for f in self.figures),
            "references": len(self.references),
        }


def _clean(s: str) -> str:
    return " ".join(s.split())


def _text(el: etree._Element | None) -> str:
    return _clean("".join(el.itertext())) if el is not None else ""


def _local(el: etree._Element) -> str:
    return etree.QName(el).localname


def _heading_level(n: str | None) -> int:
    """'3' -> 1, '3.2' -> 2, '3.2.1.' -> 3, 'A.1' -> 2. Unnumbered headings are top level."""
    if not n:
        return 1
    parts = [p for p in n.strip().strip(".").split(".") if p]
    return max(1, len(parts))


def _formula_text(el: etree._Element) -> str:
    label = el.find("t:label", NS)
    label_txt = _text(label)
    body = _clean(
        (el.text or "") + "".join(etree.tostring(c, method="text", encoding="unicode") for c in el if c is not label)
    )
    return f"[Equation {label_txt}] {body}" if label_txt else f"[Equation] {body}"


def _parse_reference(b: etree._Element) -> dict:
    title = _text(b.find("t:analytic/t:title", NS)) or _text(b.find("t:monogr/t:title", NS))
    authors = []
    for pn in b.findall(".//t:analytic/t:author/t:persName", NS) or b.findall(
        ".//t:monogr/t:author/t:persName", NS
    ):
        name = " ".join(filter(None, [_text(f) for f in pn.findall("t:forename", NS)] + [_text(pn.find("t:surname", NS))]))
        if name:
            authors.append(name)
    date = b.find(".//t:monogr/t:imprint/t:date", NS)
    year = (date.get("when") or "")[:4] if date is not None else ""
    ids = {i.get("type", "").lower(): _text(i) for i in b.findall(".//t:idno", NS)}
    raw = b.find("t:note[@type='raw_reference']", NS)
    return {
        "title": title,
        "authors": authors,
        "year": int(year) if year.isdigit() else None,
        "doi": ids.get("doi"),
        "arxiv": ids.get("arxiv"),
        "raw": _text(raw),
    }


def _parse_figure(el: etree._Element, fallback_section: int | None) -> Figure:
    kind = "table" if el.get("type") == "table" else "figure"
    head, label = _text(el.find("t:head", NS)), _text(el.find("t:label", NS))
    desc = _text(el.find("t:figDesc", NS))
    if not label and head:
        label = head
    elif label and not label.lower().startswith(("fig", "tab")):
        label = f"{'Table' if kind == 'table' else 'Figure'} {label}"
    rows = [
        [_text(c) for c in row.findall("t:cell", NS)] for row in el.findall(".//t:table/t:row", NS)
    ]
    rows = [r for r in rows if any(r)]
    return Figure(
        id=el.get(XML_ID) or "",
        kind=kind,
        label=label or ("Table" if kind == "table" else "Figure"),
        caption=desc,
        table_rows=rows,
        section_idx=fallback_section,
    )


def parse_tei(xml: bytes | str) -> ParsedPaper:
    root = etree.fromstring(xml.encode() if isinstance(xml, str) else xml)
    title = _text(root.find(".//t:teiHeader//t:titleStmt/t:title", NS))
    abstract = " ".join(_text(p) for p in root.findall(".//t:teiHeader//t:abstract//t:p", NS)) or _text(
        root.find(".//t:teiHeader//t:abstract", NS)
    )

    sections: list[Section] = []
    figures: dict[str, Figure] = {}
    first_ref: dict[str, int] = {}
    stack: list[tuple[int, str]] = []  # (level, heading)

    def walk_divs(divs: list[etree._Element], prefix: list[str]) -> None:
        nonlocal stack
        stack = []
        for div in divs:
            head = div.find("t:head", NS)
            heading = _text(head)
            if heading:
                level = _heading_level(head.get("n"))
                stack = [s for s in stack if s[0] < level] + [(level, heading)]
                sections.append(Section(idx=len(sections), path=prefix + [h for _, h in stack]))
            elif not sections or sections[-1].path[: len(prefix)] != prefix:
                # headless div at the start of a part: give it the part name
                sections.append(Section(idx=len(sections), path=prefix or ["Body"]))
            sec = sections[-1]

            for child in div:
                name = _local(child)
                if name == "p":
                    txt = _text(child)
                    if txt:
                        sec.blocks.append(Block("p", txt))
                    for ref in child.iter(f"{{{TEI}}}ref"):
                        if ref.get("type") in ("figure", "table") and ref.get("target"):
                            first_ref.setdefault(ref.get("target").lstrip("#"), sec.idx)
                elif name == "formula":
                    sec.blocks.append(Block("formula", _formula_text(child)))
                elif name == "figure":
                    fig = _parse_figure(child, sec.idx)
                    figures.setdefault(fig.id or f"_anon{len(figures)}", fig)
                elif name == "list":
                    items = [_text(i) for i in child.findall("t:item", NS)]
                    if items:
                        sec.blocks.append(Block("p", " ".join(f"- {i}" for i in items if i)))

    body = root.find(".//t:text/t:body", NS)
    if body is not None:
        walk_divs(body.findall("t:div", NS), [])
    back = root.find(".//t:text/t:back", NS)
    if back is not None:
        annex = [d for a in back.findall("t:div[@type='annex']", NS) for d in a.findall("t:div", NS)]
        if annex:
            walk_divs(annex, ["Appendix"])

    # Figures/tables placed outside divs (GROBID usually puts them at the end of body/back).
    for el in root.iterfind(".//t:text//t:figure", NS):
        fid = el.get(XML_ID) or ""
        if fid and fid not in figures:
            figures[fid] = _parse_figure(el, sections[-1].idx if sections else None)
    for fid, fig in figures.items():
        if fid in first_ref:
            fig.section_idx = first_ref[fid]

    references = [
        _parse_reference(b)
        for b in root.iterfind(".//t:text/t:back//t:listBibl/t:biblStruct", NS)
    ]
    return ParsedPaper(
        title=title,
        abstract=abstract,
        sections=sections,  # keep empty parent headings so section_idx stays stable
        figures=list(figures.values()),
        references=references,
    )


_ws = re.compile(r"\s+")


def table_to_text(fig: Figure) -> str:
    lines = [f"{fig.label}: {fig.caption}".strip(": ")]
    lines += [" | ".join(_ws.sub(" ", c) for c in row) for row in fig.table_rows]
    return "\n".join(lines)
