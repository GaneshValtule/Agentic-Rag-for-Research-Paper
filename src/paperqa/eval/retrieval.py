"""Retrieval metrics per stage: recall@5 and MRR@10 for dense, hybrid, and hybrid + rerank.

    python -m paperqa.eval.retrieval --testset data/testset/questions.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from paperqa.eval.testset import Question, is_gold, load
from paperqa.retrieval.search import Retriever

MODES = ("dense", "hybrid", "hybrid_rerank")


def first_hit_rank(ranked: list[tuple[str, str]], q: Question) -> int | None:
    for rank, (arxiv_id, text) in enumerate(ranked, 1):
        if is_gold(arxiv_id, text, q.gold):
            return rank
    return None


def recall_at(ranks: list[int | None], k: int) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def mrr(ranks: list[int | None]) -> float:
    return sum(1 / r for r in ranks if r) / len(ranks) if ranks else 0.0


def evaluate(questions: list[Question], modes=MODES, depth: int = 10) -> dict:
    retriever = Retriever()
    qs = [q for q in questions if q.gold]
    results = {}
    for mode in modes:
        ranks, per_q, t0 = [], [], time.perf_counter()
        for q in qs:
            ps = retriever.search(q.question, mode=mode, k=depth, expand=False)
            r = first_hit_rank([(p.arxiv_id, p.text) for p in ps], q)
            ranks.append(r)
            per_q.append({"id": q.id, "type": q.type, "rank": r})
        results[mode] = {
            "recall@5": recall_at(ranks, 5),
            "mrr@10": mrr(ranks),
            "n": len(qs),
            "sec_per_query": (time.perf_counter() - t0) / max(1, len(qs)),
            "per_question": per_q,
        }
    return results


def to_markdown(results: dict) -> str:
    lines = ["| Retrieval | Recall@5 | MRR@10 | s/query |", "|---|---|---|---|"]
    for mode, r in results.items():
        lines.append(f"| {mode} | {r['recall@5']:.3f} | {r['mrr@10']:.3f} | {r['sec_per_query']:.2f} |")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--testset", default="data/testset/questions.jsonl")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    res = evaluate(load(args.testset))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / "retrieval.json").write_text(json.dumps(res, indent=2))
    md = to_markdown(res)
    (out / "retrieval.md").write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
