from pathlib import Path

from paperqa.ingest.chunker import Unit, build_units, chunk_paper, n_tokens, pack
from paperqa.ingest.tei import Block, parse_tei

TEI = (Path(__file__).parent / "fixtures" / "sample.tei.xml").read_bytes()


def test_sections_keep_hierarchy():
    p = parse_tei(TEI)
    paths = [s.path for s in p.sections]
    assert ["Introduction"] in paths
    assert ["Method", "Low-rank update"] in paths
    assert ["Method", "Training setup"] in paths
    assert ["Appendix", "Extra results"] in paths
    assert not any("Acknowledgements" in path for path in paths)


def test_formula_table_figure_and_references():
    p = parse_tei(TEI)
    blocks = next(s for s in p.sections if s.path[-1] == "Low-rank update").blocks
    assert [b.kind for b in blocks] == ["p", "formula", "p", "p"]
    assert blocks[1].text.startswith("[Equation (1)]") and "W_0 + BA" in blocks[1].text

    table = next(f for f in p.figures if f.kind == "table")
    assert table.table_rows == [["Rank", "Acc"], ["8", "71.2"]]
    intro = next(s for s in p.sections if s.path == ["Introduction"])
    assert table.section_idx == intro.idx  # linked to the first section that refers to it

    fig = next(f for f in p.figures if f.kind == "figure")
    assert fig.caption == "Loss curves for each rank."
    assert p.sections[fig.section_idx].path == ["Method", "Low-rank update"]

    assert p.references[0]["title"].startswith("LoRA")
    assert p.references[0]["year"] == 2021
    assert p.stats["equations"] == 1 and p.stats["tables"] == 1


def test_references_not_in_searchable_text():
    p = parse_tei(TEI)
    chunks = chunk_paper("x", p, "T", "")
    assert not any("E. Hu et al." in c.text for c in chunks)


def test_equation_glued_to_neighbouring_paragraphs():
    blocks = [Block("p", "intro sentence."), Block("formula", "[Equation (1)] y = x"),
              Block("p", "where x is input."), Block("p", "unrelated.")]
    units = build_units(blocks, 500)
    assert len(units) == 2
    assert units[0].has_equation and "intro" in units[0].text and "where x" in units[0].text


def test_table_never_split_and_chunks_prefixed():
    p = parse_tei(TEI)
    chunks = chunk_paper("2401.00001", p, "Low-Rank Adapters", "abstract text")
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1 and "Rank | Acc" in tables[0].text and "Accuracy by rank" in tables[0].text
    figs = [c for c in chunks if c.kind == "figure"]
    assert figs[0].section_path == ["Method", "Low-rank update"]
    for c in chunks:
        assert c.embed_text.startswith("Low-Rank Adapters\nSection: ")
    # text chunks of a section come before its tables/figures, so text neighbours are contiguous
    intro = [c for c in chunks if c.section_path == ["Introduction"]]
    assert [c.kind for c in intro] == ["text", "table"]


def test_chunk_ids_stable_and_content_addressed():
    p = parse_tei(TEI)
    a = chunk_paper("2401.00001", p, "T", "abs")
    b = chunk_paper("2401.00001", p, "T", "abs")
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    c = chunk_paper("2401.00001", p, "T", "changed abstract")
    assert a[0].chunk_id != c[0].chunk_id and a[1].chunk_id == c[1].chunk_id


def test_pack_respects_max_and_balances():
    para = "word " * 120  # ~120 tokens each
    units = [Unit(para, n_tokens(para)) for _ in range(9)]  # ~1080 tokens
    chunks = pack(units, 500)
    assert all(c.tokens <= 500 for c in chunks)
    assert len(chunks) == 3  # ceil(1080/500) = 3 balanced chunks rather than 500/500/80


def test_long_paragraph_split_at_sentences():
    long = " ".join(f"Sentence number {i} talks about adapters." for i in range(200))
    units = build_units([Block("p", long)], 500)
    assert len(units) > 1 and all(u.tokens <= 260 for u in units)
