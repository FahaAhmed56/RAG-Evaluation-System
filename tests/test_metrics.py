import math

import pytest

from ragevals.evaluator import get_judge
from ragevals.metrics import (answer_correctness, answer_relevancy, context_precision, context_recall,
                              faithfulness, token_f1)
from ragevals.metrics.retrieval import (dedupe_docs, hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k,
                                        reciprocal_rank)

CTX = ["Kafka retains messages for a configurable period, seven days by default, even after they have been consumed."]


# ---------------------------------------------------------------- retrieval metrics
def test_dedupe_keeps_first_occurrence():
    assert dedupe_docs(["D1", "D2", "D1", "D3"]) == ["D1", "D2", "D3"]


def test_hit_recall_precision():
    ranked, rel = ["A", "B", "C", "D"], {"C", "Z"}
    assert hit_rate_at_k(ranked, rel, 2) == 0.0
    assert hit_rate_at_k(ranked, rel, 3) == 1.0
    assert recall_at_k(ranked, rel, 4) == 0.5
    assert precision_at_k(ranked, rel, 4) == 0.25


def test_mrr_and_ndcg():
    assert reciprocal_rank(["A", "B", "C"], {"C"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["A"], {"Z"}) == 0.0
    assert ndcg_at_k(["C", "A"], {"C"}, 2) == 1.0
    assert ndcg_at_k(["A", "C"], {"C"}, 2) == pytest.approx(1 / math.log2(3))


# ---------------------------------------------------------------- RAGAS-style metrics
def test_context_precision_matches_ragas_formula():
    # useful at ranks 1 and 3 -> (1/1 + 2/3) / 2
    assert context_precision([True, False, True]) == pytest.approx((1 + 2 / 3) / 2)
    assert context_precision([False, False]) == 0.0
    assert context_precision([False, True]) == pytest.approx(0.5)


def test_faithfulness_supported_vs_fabricated():
    judge = get_judge()
    good, _ = faithfulness("Kafka keeps messages for seven days by default.", CTX, judge)
    bad, verdicts = faithfulness("Kafka was invented by Microsoft in 2009 and needs a paid license.", CTX, judge)
    assert good == 1.0
    assert bad == 0.0 and not any(v.supported for v in verdicts)


def test_faithfulness_partial_hallucination():
    judge = get_judge()
    score, _ = faithfulness("Kafka keeps messages for seven days by default. It only runs on Windows servers.",
                            CTX, judge)
    assert score == pytest.approx(0.5)


def test_idk_answer_handling():
    judge = get_judge()
    assert faithfulness("I don't know.", CTX, judge)[0] == 1.0      # abstaining is not a hallucination
    assert answer_relevancy("How long does Kafka keep messages?", "I don't know.", judge) == 0.0


def test_context_recall():
    judge = get_judge()
    full, _ = context_recall("Kafka retains messages for seven days by default.", CTX, judge)
    none, _ = context_recall("Redis evicts keys with the allkeys-lru policy.", CTX, judge)
    assert full == 1.0 and none == 0.0


def test_relevancy_and_correctness_rank_correctly():
    judge = get_judge()
    q, ref = "How long does Kafka keep messages?", "Seven days by default."
    right, wrong = "Kafka keeps messages for seven days by default.", "Redis stores data in RAM."
    assert answer_relevancy(q, right, judge) > answer_relevancy(q, wrong, judge)
    assert answer_correctness(right, ref, judge) > answer_correctness(wrong, ref, judge)


def test_token_f1():
    assert token_f1("seven days", "seven days") == 1.0
    assert token_f1("", "x") == 0.0
