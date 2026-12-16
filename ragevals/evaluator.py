"""The evaluation engine: build a RAG pipeline from a config, run it over the eval set,
score every question with retrieval + RAGAS-style metrics, and aggregate the results."""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .data import ROOT, QAItem, chunk_documents, corpus_stats, load_corpus, load_eval_set
from .generator import build_generator
from .metrics import (SupportJudge, answer_correctness, answer_relevancy, context_precision,
                      context_recall, context_relevance_flags, faithfulness, retrieval_scores)
from .metrics.retrieval import dedupe_docs, hit_rate_at_k, ndcg_at_k, recall_at_k, reciprocal_rank
from .retrievers import build_retriever

RUNS_DIR = ROOT / "reports" / "runs"
RAGAS_KEYS = ["faithfulness", "answer_relevancy", "context_precision", "context_recall", "answer_correctness"]


@dataclass
class EvalConfig:
    retriever: str = "hybrid"
    k: int = 5
    chunk_strategy: str = "sentence"
    chunk_size: int = 2
    chunk_overlap: int = 1
    generator: str = "extractive"

    def label(self) -> str:
        return f"{self.retriever} | k={self.k} | {self.chunk_strategy}:{self.chunk_size}/{self.chunk_overlap}"


@lru_cache(maxsize=1)
def get_judge() -> SupportJudge:
    return SupportJudge([d.text for d in load_corpus()])


class RAGPipeline:
    def __init__(self, cfg: EvalConfig):
        self.cfg = cfg
        self.docs = load_corpus()
        self.chunks = chunk_documents(self.docs, cfg.chunk_strategy, cfg.chunk_size, cfg.chunk_overlap)
        self.retriever = build_retriever(cfg.retriever, self.chunks)
        self.generator = build_generator(cfg.generator, [d.text for d in self.docs])

    def ask(self, question: str, k: int | None = None) -> dict:
        k = k or self.cfg.k
        t0 = time.perf_counter()
        contexts = self.retriever.retrieve(question, k)
        t1 = time.perf_counter()
        answer = self.generator.generate(question, contexts)
        t2 = time.perf_counter()
        return {"contexts": contexts, "answer": answer,
                "retrieval_ms": (t1 - t0) * 1000, "generation_ms": (t2 - t1) * 1000}


def score_record(item: QAItem, out: dict, k: int) -> dict:
    judge = get_judge()
    ctx_texts = [rc.chunk.text for rc in out["contexts"]]
    doc_ids = [rc.chunk.doc_id for rc in out["contexts"]]
    faith, claims = faithfulness(out["answer"], ctx_texts, judge)
    recall, ref_claims = context_recall(item.reference_answer, ctx_texts, judge)
    flags = context_relevance_flags(ctx_texts, item.reference_answer, judge)
    scores = {
        **retrieval_scores(doc_ids, item.relevant_doc_ids, k),
        "faithfulness": faith,
        "answer_relevancy": answer_relevancy(item.question, out["answer"], judge),
        "context_precision": context_precision(flags),
        "context_recall": recall,
        "answer_correctness": answer_correctness(out["answer"], item.reference_answer, judge),
    }
    return {
        "qid": item.qid, "type": item.type, "question": item.question,
        "reference_answer": item.reference_answer, "relevant_doc_ids": item.relevant_doc_ids,
        "answer": out["answer"],
        "contexts": [{**rc.to_dict(), "useful": f, "gold_doc": rc.chunk.doc_id in item.relevant_doc_ids}
                     for rc, f in zip(out["contexts"], flags)],
        "answer_claims": [c.to_dict() for c in claims],
        "reference_claims": [c.to_dict() for c in ref_claims],
        "scores": {k_: round(float(v), 4) for k_, v in scores.items()},
        "latency_ms": {"retrieval": round(out["retrieval_ms"], 2), "generation": round(out["generation_ms"], 2)},
    }


def run_evaluation(cfg: EvalConfig, items: list[QAItem] | None = None, save: bool = True,
                   progress=None) -> dict:
    items = items or load_eval_set()
    t0 = time.perf_counter()
    pipe = RAGPipeline(cfg)
    build_s = time.perf_counter() - t0
    records = []
    for i, item in enumerate(items):
        records.append(score_record(item, pipe.ask(item.question), cfg.k))
        if progress:
            progress(i + 1, len(items))
    run = {
        "run_id": datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": asdict(cfg), "label": cfg.label(),
        "corpus": corpus_stats(pipe.docs, pipe.chunks),
        "n_questions": len(records),
        "index_build_s": round(build_s, 3),
        "aggregate": aggregate([r["scores"] for r in records]),
        "by_type": {t: aggregate([r["scores"] for r in records if r["type"] == t])
                    for t in sorted({r["type"] for r in records})},
        "latency_ms": {
            "retrieval_p50": round(float(np.median([r["latency_ms"]["retrieval"] for r in records])), 2),
            "generation_p50": round(float(np.median([r["latency_ms"]["generation"] for r in records])), 2),
        },
        "records": records,
    }
    if save:
        save_run(run)
    return run


def aggregate(score_dicts: list[dict]) -> dict:
    if not score_dicts:
        return {}
    keys = score_dicts[0].keys()
    out = {k: round(float(np.mean([s[k] for s in score_dicts])), 4) for k in keys}
    out["ragas_score"] = round(float(np.mean([out[k] for k in RAGAS_KEYS[:4]])), 4)  # mean of core 4
    out["n"] = len(score_dicts)
    return out


def save_run(run: dict) -> Path:
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    path = RUNS_DIR / f"{run['run_id']}.json"
    path.write_text(json.dumps(run, indent=2))
    (RUNS_DIR.parent / "latest_run.json").write_text(json.dumps(run, indent=2))
    return path


def list_runs() -> list[dict]:
    if not RUNS_DIR.exists():
        return []
    runs = []
    for p in sorted(RUNS_DIR.glob("*.json"), reverse=True):
        r = json.loads(p.read_text())
        runs.append({"run_id": r["run_id"], "created_at": r["created_at"], "label": r["label"],
                     "k": r["config"]["k"], "eval_set": r.get("eval_set", "custom"),
                     "aggregate": r["aggregate"]})
    return runs


def load_run(run_id: str) -> dict:
    path = RUNS_DIR / f"{run_id}.json"
    if not path.exists() or path.parent != RUNS_DIR:
        raise FileNotFoundError(run_id)
    return json.loads(path.read_text())


# ------------------------------------------------------------------ benchmark helpers
def recall_curve(retriever_name: str, items: list[QAItem], ks=range(1, 11), chunking=("sentence", 2, 1)) -> dict:
    """Hit@k / Recall@k / nDCG@k for k = 1..10 from a single top-30 retrieval per question."""
    chunks = chunk_documents(load_corpus(), *chunking)
    r = build_retriever(retriever_name, chunks)
    ranked = [(dedupe_docs([c.chunk.doc_id for c in r.retrieve(it.question, 30)]), set(it.relevant_doc_ids))
              for it in items]
    return {
        "k": list(ks),
        "hit": [float(np.mean([hit_rate_at_k(d, rel, k) for d, rel in ranked])) for k in ks],
        "recall": [float(np.mean([recall_at_k(d, rel, k) for d, rel in ranked])) for k in ks],
        "ndcg": [float(np.mean([ndcg_at_k(d, rel, k) for d, rel in ranked])) for k in ks],
        "mrr": float(np.mean([reciprocal_rank(d[:max(ks)], rel) for d, rel in ranked])),  # MRR@10
    }


FABRICATIONS = [
    "This feature was introduced by Microsoft in 2009 and requires a paid enterprise license.",
    "It only works on Windows servers with at least 64 gigabytes of RAM.",
    "Most companies replaced it with a blockchain ledger in 2021.",
]


def validate_metrics(run: dict) -> dict:
    """Meta-evaluation: corrupt answers/contexts on purpose and check each metric reacts.

    A trustworthy metric must drop when the thing it measures gets worse.
    """
    judge = get_judge()
    recs = run["records"]
    n = len(recs)
    rows = {"clean": [], "hallucination_injected": [], "answer_swapped": [], "contexts_swapped": []}
    for i, r in enumerate(recs):
        ctx = [c["text"] for c in r["contexts"]]
        other = recs[(i + n // 2) % n]
        other_ctx = [c["text"] for c in other["contexts"]]
        variants = {
            "clean": (r["answer"], ctx),
            "hallucination_injected": (r["answer"] + " " + FABRICATIONS[i % len(FABRICATIONS)], ctx),
            "answer_swapped": (other["answer"], ctx),
            "contexts_swapped": (r["answer"], other_ctx),
        }
        for name, (ans, cx) in variants.items():
            flags = context_relevance_flags(cx, r["reference_answer"], judge)
            rows[name].append({
                "faithfulness": faithfulness(ans, cx, judge)[0],
                "answer_relevancy": answer_relevancy(r["question"], ans, judge),
                "context_precision": context_precision(flags),
                "context_recall": context_recall(r["reference_answer"], cx, judge)[0],
                "answer_correctness": answer_correctness(ans, r["reference_answer"], judge),
            })
    return {name: {k: round(float(np.mean([x[k] for x in vals])), 4) for k in RAGAS_KEYS}
            for name, vals in rows.items()}
