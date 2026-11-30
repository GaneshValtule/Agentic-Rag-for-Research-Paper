from paperqa.eval.answers import summarize
from paperqa.eval.retrieval import first_hit_rank, mrr, recall_at
from paperqa.eval.testset import Gold, Question, is_gold
from paperqa.rag.plain import cited_indices


def test_gold_match_ignores_hyphenation_and_case():
    gold = [Gold("2106.09685", "low-rank decomposition matrices")]
    assert is_gold("2106.09685", "inject trainable Low-Rank\ndecomposition  matrices into", gold)
    assert not is_gold("2305.14314", "low-rank decomposition matrices", gold)


def test_rank_metrics():
    q = Question("q1", "single_fact", "?", gold=[Gold("a", "needle")])
    assert first_hit_rank([("b", "needle"), ("a", "hay"), ("a", "the needle")], q) == 3
    ranks = [1, 3, None, 6]
    assert recall_at(ranks, 5) == 0.5
    assert abs(mrr(ranks) - (1 + 1 / 3 + 1 / 6) / 4) < 1e-9


def test_cited_indices_ignores_out_of_range():
    assert cited_indices("A [1]. B [2][3]. C [9].", 5) == [1, 2, 3]


def test_summary():
    rows = [
        {"type": "single_fact", "correct": True, "faithfulness": 1.0, "citation_accuracy": 0.5,
         "abstained": False, "latency_s": 1.0, "cost_usd": 0.01, "judge_cost_usd": 0.0},
        {"type": "single_fact", "correct": False, "abstained": True, "latency_s": 3.0,
         "cost_usd": 0.03, "judge_cost_usd": 0.0},
        {"type": "uncovered", "abstain_ok": True, "abstained": True, "latency_s": 2.0,
         "cost_usd": 0.02, "judge_cost_usd": 0.0},
    ]
    s = summarize(rows)
    assert s["correctness"] == 0.5 and s["faithfulness"] == 1.0
    assert s["abstention_accuracy"] == 1.0 and s["false_abstention_rate"] == 0.5
    assert s["latency_p50_s"] == 2.0 and abs(s["cost_per_question_usd"] - 0.02) < 1e-9
