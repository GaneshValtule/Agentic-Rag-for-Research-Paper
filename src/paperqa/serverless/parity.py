"""Compare EmbeddedRetriever (bundle) with the live Retriever (Qdrant + Postgres).

    python -m paperqa.serverless.parity --bundle DIR [--modes dense,hybrid,hybrid_rerank] [--k 10]

Reports overlap@k, exact top-k order agreement and Kendall-style rank agreement per mode. Chunks the
live index gained after the export (an ingest may be running) are counted separately and excluded
from the adjusted overlap.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

QUERIES = [
    "How does LoRA initialize its low-rank matrices?",
    "What learning rate is used for supervised fine-tuning?",
    "instruction tuning data quality versus quantity",
    "catastrophic forgetting during fine-tuning of large language models",
    "mixture of experts LoRA for multilingual adaptation",
    "reward hacking of LLM judges in reinforcement learning",
    "parameter-efficient fine-tuning methods comparison",
    "watermarking open-weight language models",
    "how is the KL penalty used in RLHF",
    "direct preference optimization loss function",
    "evaluation benchmark for clinical diagnostic reasoning",
    "lost in the middle long context position bias",
    "hallucination detection in retrieval-augmented generation",
    "multilingual calibration of confidence",
    "QLoRA 4-bit NormalFloat quantization",
    "chain-of-thought reasoning for visual question answering",
    "synthetic data generation for dialogue systems",
    "text-to-SQL context inconsistency",
    "safety alignment with few examples",
    "model merging of LoRA adapters",
    "diffusion language models masking strategy",
    "knowledge distillation from a larger teacher model",
    "temperature during supervised fine-tuning",
    "OCR with vision-language models for financial documents",
    "theory of mind in simulated conversations",
    "grammatical competence of language models in Ukrainian",
    "rank of the adapter matrices ablation",
    "what datasets are used for instruction tuning",
    "self-rewarding reinforcement learning for small models",
    "token efficiency of reasoning traces",
]


def _overlap(live: list[str], emb: list[str], known: set[str], k: int,
             live_scores: list[float] | None = None, emb_scores: list[float] | None = None) -> dict:
    live, emb = live[:k], emb[:k]
    new = [c for c in live if c not in known]
    inter = len(set(live) & set(emb))
    denom = max(1, min(k, len(live)) - len(new))
    # pairwise order agreement over the shared items
    shared = [c for c in live if c in set(emb)]
    pos = {c: i for i, c in enumerate(emb)}
    pairs = agree = 0
    for i in range(len(shared)):
        for j in range(i + 1, len(shared)):
            pairs += 1
            agree += pos[shared[i]] < pos[shared[j]]
    return {
        "overlap": inter / max(1, min(k, len(live))),
        "overlap_adj": min(1.0, inter / denom),
        "exact": live == emb,
        "top1": bool(live and emb and live[0] == emb[0]),
        "rank_agree": agree / pairs if pairs else 1.0,
        "new_in_live": len(new),
        # same score at every rank: any id difference is only an ordering of tied scores
        "scores_equal": bool(live_scores is not None and emb_scores is not None
                             and len(live_scores[:k]) == len(emb_scores[:k])
                             and all(abs(x - y) <= 1e-6 * max(1.0, abs(x))
                                     for x, y in zip(live_scores[:k], emb_scores[:k]))),
    }


def compare(bundle_dir: Path, modes=("dense", "hybrid", "hybrid_rerank"), k: int = 10,
            queries: list[str] | None = None, n_candidates: int = 30) -> dict:
    from paperqa.retrieval.search import Retriever
    from paperqa.serverless.bundle import load
    from paperqa.serverless.retrieval import EmbeddedRetriever, Filters

    b = load(bundle_dir, verify_files=False)
    known = set(b.chunk_ids)
    live, emb = Retriever(), EmbeddedRetriever(b)
    queries = queries or QUERIES
    out: dict = {}
    for mode in modes:
        per_q, t_live, t_emb = [], 0.0, 0.0
        for q in queries:
            t0 = time.perf_counter()
            a = live.search(q, mode=mode, k=k, n_candidates=n_candidates, expand=False)
            t_live += time.perf_counter() - t0
            t0 = time.perf_counter()
            e = emb.search(q, mode=mode, k=k, n_candidates=n_candidates, expand=False)
            t_emb += time.perf_counter() - t0
            r = _overlap([p.chunk_id for p in a], [p.chunk_id for p in e], known, k,
                         [p.score for p in a], [p.score for p in e])
            r["query"] = q
            r["timings"] = dict(emb.last_timings)
            if mode == "dense" and a and e:
                la = {p.chunk_id: p.score for p in a}
                r["max_score_diff"] = max((abs(la[p.chunk_id] - p.score) for p in e if p.chunk_id in la), default=0.0)
            per_q.append(r)
        out[mode] = {
            "n": len(per_q),
            "overlap@k": statistics.mean(r["overlap"] for r in per_q),
            "overlap@k_adj": statistics.mean(r["overlap_adj"] for r in per_q),
            "exact_order": sum(r["exact"] for r in per_q) / len(per_q),
            "top1": sum(r["top1"] for r in per_q) / len(per_q),
            "rank_agree": statistics.mean(r["rank_agree"] for r in per_q),
            "exact_or_tie_only": sum(r["exact"] or r["scores_equal"] for r in per_q) / len(per_q),
            "queries_with_new_live_chunks": sum(r["new_in_live"] > 0 for r in per_q),
            "live_s_per_q": t_live / len(per_q),
            "embedded_s_per_q": t_emb / len(per_q),
            "per_query": per_q,
        }
        if mode == "dense":
            out[mode]["max_score_diff"] = max(r.get("max_score_diff", 0.0) for r in per_q)
    # filtered query sanity (year filter + category)
    f = Filters(year_from=2026, categories=["cs.CL"])
    a = [p.chunk_id for p in live.search(queries[0], mode="hybrid", filters=f, k=k, expand=False)]
    e = [p.chunk_id for p in emb.search(queries[0], mode="hybrid", filters=f, k=k, expand=False)]
    out["filtered_hybrid"] = _overlap(a, e, known, k)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--modes", default="dense,hybrid,hybrid_rerank")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n", type=int, default=len(QUERIES))
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    res = compare(a.bundle, tuple(a.modes.split(",")), a.k, QUERIES[: a.n])
    if a.json:
        a.json.write_text(json.dumps(res, indent=2), "utf-8")
    for mode, r in res.items():
        if mode == "filtered_hybrid":
            print(mode, r)
            continue
        print(f"{mode:14s} overlap@{a.k}={r['overlap@k']:.3f} adj={r['overlap@k_adj']:.3f} exact={r['exact_order']:.2f} "
              f"exact_or_ties={r['exact_or_tie_only']:.2f} "
              f"top1={r['top1']:.2f} rank_agree={r['rank_agree']:.3f} new_live={r['queries_with_new_live_chunks']} "
              f"live={r['live_s_per_q']:.2f}s emb={r['embedded_s_per_q']:.2f}s"
              + (f" max_score_diff={r['max_score_diff']:.5f}" if "max_score_diff" in r else ""))


if __name__ == "__main__":
    main()
