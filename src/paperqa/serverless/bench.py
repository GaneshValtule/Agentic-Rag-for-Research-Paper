"""Retrieval cost/quality options for Lambda sizing.

    python -m paperqa.serverless.bench --bundle DIR [--threads 1] [--options SPEC ...]

For each parity query: hybrid candidates once, then each rerank option re-scores the first N
candidates. Quality = overlap@5 with the baseline (bge-reranker-base over 30 candidates, the
current production setting) and whether the baseline's top passage is still in the top 5.
Also reports per-stage retrieval timings (embed / dense / sparse / fuse / rerank / expand).

Option spec: "<model>[@<model_dir>]:<n_candidates>", "none:<n>" = rerank disabled (fused order).
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

DEFAULT_OPTIONS = [
    "BAAI/bge-reranker-base:30",
    "BAAI/bge-reranker-base:15",
    "Xenova/ms-marco-MiniLM-L-6-v2:30",
    "Xenova/ms-marco-MiniLM-L-6-v2:15",
    "jinaai/jina-reranker-v1-tiny-en:30",
    "jinaai/jina-reranker-v1-tiny-en:15",
    "none:30",
]


def _parse(spec: str) -> tuple[str, str | None, int, int]:
    """<model>[@<dir>]:<n>[|<max_chars>]"""
    spec, _, cap = spec.partition("|")
    head, n = spec.rsplit(":", 1)
    model, _, path = head.partition("@")
    return model, path or None, int(n), int(cap or 0)


def quantize_int8(src_dir: Path, dst_dir: Path, model_file: str = "onnx/model.onnx") -> Path:
    """Dynamic int8 quantization of a fastembed model dir (needs the `onnx` package)."""
    import shutil

    from onnxruntime.quantization import QuantType, quantize_dynamic

    dst_dir.mkdir(parents=True, exist_ok=True)
    for f in src_dir.rglob("*"):
        if f.is_file() and f.relative_to(src_dir).as_posix() != model_file:
            t = dst_dir / f.relative_to(src_dir)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, t)
    out = dst_dir / model_file
    out.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(src_dir / model_file), str(out), weight_type=QuantType.QInt8)
    return dst_dir


def run(bundle_dir: Path, options: list[str], threads: int | None, cache_dir: str | None, n_queries: int) -> dict:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    from paperqa.serverless.bundle import load
    from paperqa.serverless.parity import QUERIES
    from paperqa.serverless.retrieval import EmbeddedRetriever

    b = load(bundle_dir, verify_files=False)
    r = EmbeddedRetriever(b)
    queries = QUERIES[:n_queries]
    # stage timings for the default path (warm models; first query pays model load)
    r.search(queries[0], mode="hybrid", k=5)
    stages: dict[str, list[float]] = {}
    cands = {}
    for q in queries:
        r._dcache.d.clear()
        r._scache.d.clear()
        cands[q] = r.candidates(q, "hybrid", None, 30)
        for k, v in r.last_timings.items():
            stages.setdefault(k, []).append(v)
        t0 = time.perf_counter()
        r.expand([p for p in cands[q][:5]])
        stages.setdefault("expand_s", []).append(time.perf_counter() - t0)

    def docs(ps, cap=0):
        return [f"{p.title}\n{' > '.join(p.section_path)}\n{p.text[:cap] if cap else p.text}" for p in ps]

    results, baseline = {}, {}
    for spec in options:
        model, path, n, cap = _parse(spec)
        if model != "none":
            kw = {"cache_dir": cache_dir} if cache_dir else {}
            kw["enable_cpu_mem_arena"] = False
            if path:
                kw["specific_model_path"] = path
            if threads:
                kw["threads"] = threads
            t0 = time.perf_counter()
            enc = TextCrossEncoder(model, **kw)
            list(enc.rerank("warm up", ["warm up"]))
            load_s = time.perf_counter() - t0
        else:
            enc, load_s = None, 0.0
        times, top5 = [], {}
        for q in queries:
            ps = cands[q][:n]
            t0 = time.perf_counter()
            if enc is not None:
                sc = list(enc.rerank(q, docs(ps, cap), batch_size=8))
                order = sorted(range(len(ps)), key=lambda i: -sc[i])
            else:
                order = list(range(len(ps)))
            times.append(time.perf_counter() - t0)
            top5[q] = [ps[i].chunk_id for i in order[:5]]
        if not baseline:
            baseline = top5
        results[spec] = {
            "model_load_s": round(load_s, 2),
            "rerank_s_mean": statistics.mean(times),
            "rerank_s_p95": sorted(times)[int(0.95 * (len(times) - 1))],
            "overlap@5_vs_baseline": statistics.mean(len(set(top5[q]) & set(baseline[q])) / 5 for q in queries),
            "baseline_top1_in_top5": statistics.mean(baseline[q][0] in top5[q] for q in queries),
            "top1_agree": statistics.mean(top5[q][0] == baseline[q][0] for q in queries),
        }
        del enc
        r_ = results[spec]
        print(f"{spec:55s} load={r_['model_load_s']:5.1f}s rerank={r_['rerank_s_mean']:.2f}s "
              f"overlap@5={r_['overlap@5_vs_baseline']:.2f} base_top1_in_top5={r_['baseline_top1_in_top5']:.2f} "
              f"top1={r_['top1_agree']:.2f}", flush=True)
    return {
        "n_queries": len(queries), "threads": threads,
        "stages_mean_s": {k: statistics.mean(v) for k, v in stages.items()},
        "baseline": options[0], "options": results,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True, type=Path)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--options", nargs="*", default=DEFAULT_OPTIONS)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args(argv)
    res = run(a.bundle, a.options, a.threads, a.cache_dir, a.n)
    if a.json:
        a.json.write_text(json.dumps(res, indent=2), "utf-8")
    print("stages (mean s):", {k: round(v, 4) for k, v in res["stages_mean_s"].items()})
    for spec, r in res["options"].items():
        print(f"{spec:55s} load={r['model_load_s']:5.1f}s rerank={r['rerank_s_mean']:.2f}s (p95 {r['rerank_s_p95']:.2f}) "
              f"overlap@5={r['overlap@5_vs_baseline']:.2f} base_top1_in_top5={r['baseline_top1_in_top5']:.2f} "
              f"top1={r['top1_agree']:.2f}")


if __name__ == "__main__":
    main()
