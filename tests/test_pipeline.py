import pytest

from ragevals.data import Document, chunk_documents, load_corpus, load_eval_set
from ragevals.evaluator import EvalConfig, RAGPipeline, run_evaluation, validate_metrics
from ragevals.retrievers import BM25Retriever, HybridRetriever, LSARetriever, TfidfRetriever
from ragevals.text import split_claims, stem, tokenize

DOC = Document("X1", "t", "One. Two. Three. Four. Five.")


def test_tokenize_keeps_technical_tokens():
    assert "allkeys-lru" in tokenize("Use allkeys-lru on S3 buckets")
    assert "s3" in tokenize("Use allkeys-lru on S3 buckets")


def test_stem():
    assert stem("deployments") == stem("deployment")


def test_split_claims_splits_contrast():
    claims = split_claims("Sync replication is safe but slow; async replication is fast.")
    assert len(claims) == 2


@pytest.mark.parametrize("size,overlap,expected", [(2, 1, 4), (2, 0, 3), (5, 0, 1)])
def test_sentence_chunking(size, overlap, expected):
    assert len(chunk_documents([DOC], "sentence", size, overlap)) == expected


def test_chunking_validates_overlap():
    with pytest.raises(ValueError):
        chunk_documents([DOC], "sentence", 2, 2)


def test_data_files_are_consistent():
    doc_ids = {d.doc_id for d in load_corpus()}
    for path in ("data/eval_set.jsonl", "data/eval_set_hard.jsonl"):
        for item in load_eval_set(path):
            assert set(item.relevant_doc_ids) <= doc_ids, item.qid


@pytest.mark.parametrize("cls", [BM25Retriever, TfidfRetriever, LSARetriever, HybridRetriever])
def test_retrievers_return_k_ranked_results(cls):
    chunks = chunk_documents(load_corpus(), "sentence", 2, 1)
    res = cls(chunks).retrieve("What is the maximum size of a single S3 object?", 5)
    assert len(res) == 5 and [r.rank for r in res] == [1, 2, 3, 4, 5]
    assert res[0].score >= res[-1].score


def test_bm25_finds_exact_match():
    chunks = chunk_documents(load_corpus(), "sentence", 2, 1)
    top = BM25Retriever(chunks).retrieve("allkeys-lru eviction policy", 1)[0]
    assert top.chunk.doc_id == "D19"


def test_pipeline_answers_from_context():
    # needs the answer-type prior: "how long" -> prefer a sentence with a duration
    out = RAGPipeline(EvalConfig(retriever="hybrid", k=5)).ask("How long can a Lambda function run?")
    assert "fifteen minutes" in out["answer"]


def test_answer_type_bonus():
    from ragevals.generator import expected_type_bonus
    assert expected_type_bonus("How long does it last?", "It lasts fifteen minutes.") > 0
    assert expected_type_bonus("How long does it last?", "It is serverless.") == 0
    assert expected_type_bonus("What is Kafka?", "It lasts fifteen minutes.") == 0


def test_run_evaluation_and_metric_validation():
    items = load_eval_set()[:8]
    run = run_evaluation(EvalConfig(retriever="hybrid", k=5), items=items, save=False)
    agg = run["aggregate"]
    for key in ("hit@5", "mrr", "faithfulness", "answer_relevancy", "context_precision", "context_recall",
                "answer_correctness", "ragas_score"):
        assert 0.0 <= agg[key] <= 1.0
    assert agg["n"] == 8
    v = validate_metrics(run)
    assert v["hallucination_injected"]["faithfulness"] < v["clean"]["faithfulness"]
    assert v["answer_swapped"]["answer_relevancy"] < v["clean"]["answer_relevancy"]
    assert v["contexts_swapped"]["context_recall"] < v["clean"]["context_recall"]
