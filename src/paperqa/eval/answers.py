"""Answer-level evaluation: one fixed test set, every system version scored the same way.

    python -m paperqa.eval.answers --system plain                 # full run
    python -m paperqa.eval.answers --system plain --subset 20 \\
        --baseline results/baseline_plain.json --margin 0.05       # CI regression gate

Metrics
- correctness: judge model compares the answer with the expected one (covered questions)
- faithfulness: share of claims supported by the passages they cite
- citation accuracy: share of citations that point to a passage containing the claim
- abstention accuracy: on `uncovered` questions, share where the system abstained or fell back to web
- routing accuracy: share sent down the expected route (systems that report a route)
- latency p50/p95 and cost per question (system cost; judge cost reported separately)

Hand-check: a CSV of 30 judged rows is written so you can confirm the judge agrees with you;
`--agreement FILE` reads it back once you have filled in `your_verdict`.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

from paperqa import llm
from paperqa.config import get_settings
from paperqa.eval.testset import Question, load

JUDGE_SYSTEM = "You are a strict evaluator of answers about research papers. Reply with JSON only."

CORRECTNESS_PROMPT = """Question: {question}

Expected answer: {expected}

System answer: {answer}

Grade the system answer in two steps.
1. List the pieces of information the QUESTION's wording asks for (usually 1-3). Only what the
   question requests: the expected answer often adds context nobody asked for (extra settings,
   schedules, layer names, explanations) - do NOT list that.
2. For each piece, is it in the system answer and does it agree with the expected answer (same value,
   name or meaning; other wording, order and format are fine)? Saying the information is not
   available does not count as giving it.
Reply as JSON:
{{"asked": [{{"item": "...", "given_correctly": true or false}}], "reason": "one sentence"}}"""

# Recorded in every summary; bump when the judging prompt changes (scores are only comparable within one).
# v1: "states the same facts as the expected answer" (counted omitted context the question did not ask for)
# v2: judged against what the question asks
JUDGE_VERSION = 2

SUPPORT_PROMPT = """Answer to check:
{answer}

Passages it cites:
{passages}

Split the answer into its factual claims. For each claim, list the passage numbers it cites and
whether each cited passage supports the claim. A claim is supported if at least one cited passage
supports it; a claim with no citation is unsupported. Reply as JSON:
{{"claims": [{{"claim": "...", "citations": [{{"n": 1, "supports": true}}], "supported": true}}]}}"""


def _system(name: str) -> Callable[[str], dict]:
    from paperqa.rag import plain
    from paperqa.retrieval.search import Retriever

    def agent(check: bool) -> Callable[[str], dict]:
        from paperqa.agent import run
        from paperqa.contracts import AgentConfig

        # Cache off: every eval run must actually exercise the system.
        cfg = AgentConfig(check_answer=check, use_cache=False)
        return lambda q: run(q, config=cfg).to_dict()

    def plain_rag(mode: str) -> Callable[[str], dict]:
        retriever = Retriever()
        return lambda q: asdict(plain.answer(q, retriever, mode=mode))

    # The four versions compared in the README.
    systems = {
        "plain": lambda: plain_rag("dense"),
        "plain_hybrid": lambda: plain_rag("hybrid_rerank"),
        "agent_nocheck": lambda: agent(False),
        "agent": lambda: agent(True),
    }
    if name not in systems:
        raise SystemExit(f"unknown system {name!r}; choose from {sorted(systems)}")
    return systems[name]()


def judge_correct(q: Question, answer: str) -> tuple[dict, float]:
    res = llm.complete(
        CORRECTNESS_PROMPT.format(question=q.question, expected=q.expected_answer, answer=answer),
        system=JUDGE_SYSTEM, tier="strong", max_tokens=400, json_mode=True,
    )
    return verdict_from(llm.parse_json(res.text)), res.cost_usd


def verdict_from(data) -> dict:
    """correct = every piece of information the question asks for is given correctly. Decided from
    the per-item checks, not a single yes/no: the small judge otherwise marks answers wrong for
    leaving out context that only the expected answer contains."""
    if not isinstance(data, dict):
        return {"correct": False, "reason": "unparseable judge reply"}
    items = [i for i in data.get("asked") or [] if isinstance(i, dict)]
    if not items:  # older reply shape
        return {"correct": bool(data.get("correct")), "reason": str(data.get("reason", ""))}
    ok = all(i.get("given_correctly") is True or str(i.get("given_correctly")).lower() == "true" for i in items)
    return {"correct": ok, "reason": str(data.get("reason", "")), "asked": items}


def judge_support(resp: dict) -> tuple[dict, float]:
    cited = {c["n"]: c for c in resp["citations"]}
    if not cited:
        return {"claims": [], "no_citations": True}, 0.0
    passages = "\n\n".join(
        f"[{n}] {c.get('before') or ''}\n{c['text']}\n{c.get('after') or ''}".strip() for n, c in sorted(cited.items())
    )
    res = llm.complete(
        SUPPORT_PROMPT.format(answer=resp["answer"], passages=passages),
        system=JUDGE_SYSTEM, tier="small", max_tokens=1500, json_mode=True,
    )
    return llm.parse_json(res.text), res.cost_usd


def score(q: Question, resp: dict) -> dict:
    row = {
        "id": q.id, "type": q.type, "question": q.question, "expected": q.expected_answer,
        "answer": resp["answer"], "abstained": resp["abstained"], "path": resp["path"],
        "latency_s": resp["latency_s"], "cost_usd": resp["cost_usd"], "judge_cost_usd": 0.0,
    }
    if "route" in resp and q.expected_route:
        row["route_ok"] = resp["route"] == q.expected_route
    if q.type == "uncovered":
        used_web = any(c.get("source") == "web" for c in resp["citations"])
        row["abstain_ok"] = resp["abstained"] or used_web
        return row
    if resp["abstained"]:
        # An abstention on an answerable question is wrong by definition. Not left to the judge:
        # abstention messages say what was found, and the judge reads that as a partial answer.
        row["correct"], row["judge_reason"] = False, "abstained"
        return row
    verdict, c1 = judge_correct(q, resp["answer"])
    row["correct"] = bool(verdict.get("correct"))
    row["judge_reason"] = verdict.get("reason", "")
    support, c2 = judge_support(resp)
    claims = support.get("claims", [])
    cites = [c for cl in claims for c in cl.get("citations", [])]
    row["faithfulness"] = (sum(bool(cl.get("supported")) for cl in claims) / len(claims)) if claims else 0.0
    row["citation_accuracy"] = (sum(bool(c.get("supports")) for c in cites) / len(cites)) if cites else 0.0
    row["claims"] = claims
    row["judge_cost_usd"] = c1 + c2
    return row


def _mean(xs: list) -> float | None:
    return statistics.fmean(xs) if xs else None


def summarize(rows: list[dict]) -> dict:
    for r in rows:  # also fixes rows scored before abstentions were ruled out in score()
        if "correct" in r and r.get("abstained"):
            r["correct"] = False
    lat = sorted(r["latency_s"] for r in rows)
    covered = [r for r in rows if "correct" in r]
    out = {
        "n": len(rows),
        "correctness": _mean([r["correct"] for r in covered]),
        "faithfulness": _mean([r["faithfulness"] for r in covered if "faithfulness" in r]),
        "citation_accuracy": _mean([r["citation_accuracy"] for r in covered if "citation_accuracy" in r]),
        "abstention_accuracy": _mean([r["abstain_ok"] for r in rows if "abstain_ok" in r]),
        "false_abstention_rate": _mean([r["abstained"] for r in covered]),
        "routing_accuracy": _mean([r["route_ok"] for r in rows if "route_ok" in r]),
        "latency_p50_s": statistics.median(lat) if lat else None,
        "latency_p95_s": lat[min(len(lat) - 1, int(0.95 * len(lat)))] if lat else None,
        "cost_per_question_usd": _mean([r["cost_usd"] for r in rows]),
        "judge_cost_total_usd": sum(r["judge_cost_usd"] for r in rows),
        "by_type": {},
    }
    for t in sorted({r["type"] for r in rows}):
        sub = [r for r in rows if r["type"] == t]
        out["by_type"][t] = {
            "n": len(sub),
            "correctness": _mean([r["correct"] for r in sub if "correct" in r]),
            "abstention_accuracy": _mean([r["abstain_ok"] for r in sub if "abstain_ok" in r]),
        }
    return out


def write_handcheck(rows: list[dict], path: Path, n: int = 30, seed: int = 0) -> None:
    judged = [r for r in rows if "correct" in r]
    sample = random.Random(seed).sample(judged, min(n, len(judged)))
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "question", "expected", "answer", "judge_correct", "judge_reason", "your_verdict"])
        for r in sample:
            w.writerow([r["id"], r["question"], r["expected"], r["answer"], r["correct"], r.get("judge_reason", ""), ""])


def agreement(path: Path) -> float:
    rows = [r for r in csv.DictReader(path.open(encoding="utf-8")) if r["your_verdict"].strip()]
    agree = sum(
        (r["judge_correct"].lower() == "true") == (r["your_verdict"].strip().lower() in ("1", "true", "yes", "y"))
        for r in rows
    )
    return agree / len(rows) if rows else 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", default="plain")
    ap.add_argument("--testset", default="data/testset/questions.jsonl")
    ap.add_argument("--subset", type=int, default=0, help="first N questions (CI)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--baseline", help="summary JSON to compare against; exit 1 on regression")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--agreement", help="filled hand-check CSV; print judge agreement and exit")
    ap.add_argument("--retry-errors", help="answers_*.jsonl of an earlier run of --system: re-run only its errored questions")
    ap.add_argument("--rejudge", help="answers_*.jsonl of an earlier run of --system: re-score correctness only")
    args = ap.parse_args()

    if args.agreement:
        print(f"judge agreement: {agreement(Path(args.agreement)):.1%}")
        return

    qs = load(args.testset)
    if args.subset:
        qs = qs[: args.subset]
    run = None if args.rejudge else _system(args.system)

    def answer(q: Question) -> dict:
        try:
            return score(q, run(q.question))
        except Exception as e:  # a failed question is a wrong answer, not a crashed eval
            return {"id": q.id, "type": q.type, "question": q.question, "expected": q.expected_answer,
                    "answer": f"ERROR: {e}", "abstained": False, "path": [], "latency_s": 0.0,
                    "cost_usd": 0.0, "judge_cost_usd": 0.0,
                    **({"abstain_ok": False} if q.type == "uncovered" else {"correct": False})}

    if args.rejudge:
        # Same answers, current correctness judge: separates a judge change from a system change.
        by_id = {q.id: q for q in qs}
        rows = [json.loads(line) for line in Path(args.rejudge).read_text(encoding="utf-8").splitlines() if line]
        for n, r in enumerate(rows, 1):
            if "correct" in r and r.get("abstained"):
                r["correct"], r["judge_reason"] = False, "abstained"
            elif "correct" in r and not str(r.get("answer", "")).startswith("ERROR:"):
                verdict, cost = judge_correct(by_id[r["id"]], r["answer"])
                r["correct"], r["judge_reason"] = bool(verdict.get("correct")), verdict.get("reason", "")
                r["judge_cost_usd"] = r.get("judge_cost_usd", 0.0) + cost
            print(f"[rejudge {n}/{len(rows)}] {r['id']} {r.get('correct', r.get('abstain_ok'))}",
                  file=sys.stderr, flush=True)
    elif args.retry_errors:
        # Re-run only the questions that errored (LLM timeouts, dropped connections) in an
        # earlier run of the same system; every other row is kept as it was.
        by_id = {q.id: q for q in qs}
        rows = [json.loads(line) for line in Path(args.retry_errors).read_text(encoding="utf-8").splitlines() if line]
        todo = [i for i, r in enumerate(rows) if str(r.get("answer", "")).startswith("ERROR:")]
        for n, i in enumerate(todo, 1):
            rows[i] = answer(by_id[rows[i]["id"]])
            print(f"[retry {n}/{len(todo)}] {rows[i]['id']} {rows[i].get('correct', rows[i].get('abstain_ok'))}",
                  file=sys.stderr)
    else:
        rows = []
        for i, q in enumerate(qs, 1):
            rows.append(answer(q))
            print(f"[{i}/{len(qs)}] {q.id} {rows[-1].get('correct', rows[-1].get('abstain_ok'))}",
                  file=sys.stderr, flush=True)
    n_err = sum(str(r.get("answer", "")).startswith("ERROR:") for r in rows)

    summary = summarize(rows)
    s = get_settings()
    summary["system"] = args.system
    summary["models"] = {"small": s.small_model, "strong": s.strong_model}  # for the open-model comparison
    summary["errors"] = n_err  # questions that failed on the LLM server; scored as wrong
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    summary["judge"] = JUDGE_VERSION
    variant = ("_sub" + str(args.subset) if args.subset else "") + ("_rejudged" if args.rejudge else "")
    tag = f"{args.system}{variant}_{time.strftime('%Y%m%d-%H%M%S')}"
    (out / f"answers_{tag}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    (out / f"summary_{tag}.json").write_text(json.dumps(summary, indent=2))
    if not args.subset:
        write_handcheck(rows, out / f"handcheck_{tag}.csv")
    print(json.dumps({k: v for k, v in summary.items() if k != "by_type"}, indent=2))

    if args.baseline:
        base = json.loads(Path(args.baseline).read_text()).get("correctness")
        if base is None:
            print("WARNING: baseline has no correctness score; skipping regression gate")
        elif summary["correctness"] is None or summary["correctness"] < base - args.margin:
            got = "none" if summary["correctness"] is None else f"{summary['correctness']:.3f}"
            print(f"REGRESSION: correctness {got} < baseline {base:.3f} - {args.margin}")
            sys.exit(1)


if __name__ == "__main__":
    main()
