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


def test_verdict_is_decided_from_the_items_the_question_asks_for():
    from paperqa.eval.answers import verdict_from
    both = {"asked": [{"item": "rank", "given_correctly": True}, {"item": "alpha", "given_correctly": "true"}]}
    assert verdict_from(both)["correct"] is True
    one_missing = {"asked": [{"item": "rank", "given_correctly": True}, {"item": "alpha", "given_correctly": False}]}
    assert verdict_from(one_missing)["correct"] is False
    assert verdict_from({"correct": True, "reason": "old shape"})["correct"] is True
    assert verdict_from({"asked": []})["correct"] is False and verdict_from([1, 2])["correct"] is False


def test_an_abstention_on_an_answerable_question_is_never_correct(monkeypatch):
    from paperqa.eval import answers

    def no_judge(*a, **k):
        raise AssertionError("the judge must not score an abstention")

    monkeypatch.setattr(answers, "judge_correct", no_judge)
    monkeypatch.setattr(answers, "judge_support", no_judge)
    q = Question(id="q1", type="single_fact", question="What rank?", expected_answer="32")
    resp = {"answer": "I could not find this. Missing: the rank is 32 in one passage.", "abstained": True,
            "path": ["abstain"], "latency_s": 1.0, "cost_usd": 0.0, "citations": []}
    row = answers.score(q, resp)
    assert row["correct"] is False and row["judge_reason"] == "abstained"
    # rows judged before this rule are corrected when summarized
    old = {"type": "single_fact", "correct": True, "abstained": True, "latency_s": 1.0, "cost_usd": 0.0,
           "judge_cost_usd": 0.0}
    assert summarize([old])["correctness"] == 0.0
