"""Hand-review of parse quality on a sample of papers (spec: 20 papers, report the intact rate).

    python -m paperqa.eval.parse_review sample --n 20     # writes results/parse_review/
    python -m paperqa.eval.parse_review report            # after you fill in the CSV

`sample` writes, for each sampled paper, a markdown file with every table chunk and every
chunk containing an equation, so you can compare them side by side with the PDF. It also
writes review.csv with the parser's counts and empty columns for your counts.
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

from paperqa import db

OUT = Path("results/parse_review")
COLS = ["arxiv_id", "title", "pdf_url", "parsed_tables", "parsed_equations",
        "pdf_tables", "tables_intact", "pdf_equations", "equations_intact", "notes"]


def sample(n: int, seed: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with db.connect() as conn:
        papers = conn.execute("SELECT * FROM papers WHERE status='indexed' ORDER BY arxiv_id").fetchall()
        picked = random.Random(seed).sample(papers, min(n, len(papers)))
        with (OUT / "review.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, COLS)
            w.writeheader()
            for p in picked:
                st = p["parse_stats"] or {}
                w.writerow({"arxiv_id": p["arxiv_id"], "title": p["title"], "pdf_url": p["pdf_url"],
                            "parsed_tables": st.get("tables", 0), "parsed_equations": st.get("equations", 0)})
                chunks = conn.execute(
                    "SELECT kind, section_path, text FROM chunks WHERE arxiv_id=%s "
                    "AND (kind='table' OR has_equation) ORDER BY ord", (p["arxiv_id"],),
                ).fetchall()
                lines = [f"# {p['title']}", f"{p['pdf_url']}", ""]
                for c in chunks:
                    lines += [f"## {c['kind']} - {' > '.join(c['section_path'])}", "```", c["text"], "```", ""]
                (OUT / f"{p['arxiv_id'].replace('/', '_')}.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {len(picked)} papers to {OUT}; fill pdf_tables, tables_intact, pdf_equations, equations_intact")


def report() -> None:
    rows = list(csv.DictReader((OUT / "review.csv").open(encoding="utf-8")))
    rows = [r for r in rows if r["pdf_tables"].strip() or r["pdf_equations"].strip()]

    def total(col: str) -> int:
        return sum(int(r[col] or 0) for r in rows)

    t_pdf, t_ok, e_pdf, e_ok = total("pdf_tables"), total("tables_intact"), total("pdf_equations"), total("equations_intact")
    print(f"Papers reviewed: {len(rows)}\n")
    print("| Element | In PDFs | Intact after parsing | Rate |\n|---|---|---|---|")
    print(f"| Tables | {t_pdf} | {t_ok} | {t_ok / t_pdf:.0%} |" if t_pdf else "| Tables | 0 | 0 | n/a |")
    print(f"| Equations | {e_pdf} | {e_ok} | {e_ok / e_pdf:.0%} |" if e_pdf else "| Equations | 0 | 0 | n/a |")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    sub.add_parser("report")
    args = ap.parse_args()
    sample(args.n, args.seed) if args.cmd == "sample" else report()


if __name__ == "__main__":
    main()
