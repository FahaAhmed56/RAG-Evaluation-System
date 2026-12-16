"""Full benchmark: every retriever on both eval sets, k-curves, chunking sweep, metric
validation and reranker training — then charts + the evaluation report."""
from __future__ import annotations

import json
import time

from . import charts
from .data import DATA_DIR, ROOT, chunk_documents, load_corpus, load_eval_set
from .evaluator import EvalConfig, recall_curve, run_evaluation, save_run, validate_metrics
from .reranker import load_reranker, reranker_exists, train_reranker

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
EVAL_SETS = {"standard": DATA_DIR / "eval_set.jsonl", "hard": DATA_DIR / "eval_set_hard.jsonl"}
FIRST_STAGE = ["bm25", "tfidf", "dense_lsa", "hybrid"]
RERANKED = ["bm25_rerank", "hybrid_rerank"]
CHUNKINGS = [("sentence", 1, 0), ("sentence", 2, 1), ("sentence", 3, 1), ("sentence", 4, 2),
             ("fixed", 40, 10), ("fixed", 80, 20), ("document", 1, 0)]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def run_benchmark(retrain: bool = False) -> dict:
    t0 = time.time()
    if retrain or not reranker_exists():
        log("training reranker on synthetic queries ...")
        train_reranker(chunk_documents(load_corpus(), "sentence", 2, 1))
    bundle = load_reranker()
    retrievers = FIRST_STAGE + RERANKED
    sets = {name: load_eval_set(p) for name, p in EVAL_SETS.items()}

    bench = {"retriever_runs": {}, "recall_curves": {}, "eval_sets": {n: len(v) for n, v in sets.items()}}
    full_runs = {}
    for set_name, items in sets.items():
        bench["retriever_runs"][set_name] = {}
        bench["recall_curves"][set_name] = {}
        for r in retrievers:
            log(f"evaluating {r:<14} on {set_name} set ({len(items)} questions)")
            run = run_evaluation(EvalConfig(retriever=r, k=5), items=items, save=False)
            run["eval_set"] = set_name
            full_runs[(set_name, r)] = run
            bench["retriever_runs"][set_name][r] = {k: run[k] for k in ("aggregate", "by_type", "latency_ms", "label")}
            bench["recall_curves"][set_name][r] = recall_curve(r, items)

    # best = highest mean RAGAS score across both sets (robust to easy and hard queries)
    def combined(r):
        return sum(bench["retriever_runs"][s][r]["aggregate"]["ragas_score"] for s in sets) / len(sets)
    best = max(retrievers, key=combined)
    bench["best_config"] = {"retriever": best, "k": 5, "combined_ragas": round(combined(best), 4)}
    bench["ranking"] = sorted(([r, round(combined(r), 4)] for r in retrievers), key=lambda x: -x[1])
    log(f"best retriever: {best}")

    # save the best runs so the dashboard can drill into every question
    for s in sets:
        save_run(full_runs[(s, best)])
    save_run(full_runs[("standard", best)])  # 'latest' = standard set, best retriever

    bench["sweep_set"] = "hard"
    bench["chunk_sweep"] = []
    for strat, size, ov in CHUNKINGS:
        cfg = EvalConfig(retriever=best, k=5, chunk_strategy=strat, chunk_size=size, chunk_overlap=ov)
        log(f"chunk sweep: {strat}:{size}/{ov}")
        run = run_evaluation(cfg, items=sets["hard"], save=False)
        label = ("whole doc" if strat == "document" else
                 f"{size} sent / {ov} overlap" if strat == "sentence" else f"{size} words / {ov} overlap")
        bench["chunk_sweep"].append({"label": label, "config": run["config"], "aggregate": run["aggregate"],
                                     "chunks": run["corpus"]["chunks"],
                                     "avg_chunk_tokens": run["corpus"]["avg_chunk_tokens"]})

    log("validating metrics with deliberate corruptions ...")
    bench["metric_validation"] = validate_metrics(full_runs[("standard", best)])
    bench["reranker"] = bundle["summary"]
    bench["corpus"] = full_runs[("standard", best)]["corpus"]
    bench["worst_questions"] = worst_questions([full_runs[(s, best)] for s in sets])
    bench["runtime_s"] = round(time.time() - t0, 1)

    log("rendering charts ...")
    render_charts(bench, full_runs, bundle)
    (REPORTS / "benchmark.json").write_text(json.dumps(bench, indent=2))

    from .report import write_reports
    paths = write_reports(bench)
    log(f"done in {bench['runtime_s']}s -> {paths['html']}")
    return bench


def worst_questions(runs: list[dict], n: int = 8) -> list[dict]:
    recs = []
    for run in runs:
        for r in run["records"]:
            s = r["scores"]
            recs.append({"set": run["eval_set"], "qid": r["qid"], "question": r["question"], "type": r["type"],
                         "hit@5": s["hit@5"], "context_recall": s["context_recall"],
                         "answer_correctness": s["answer_correctness"],
                         "retrieved_docs": list(dict.fromkeys(c["doc_id"] for c in r["contexts"])),
                         "gold_docs": r["relevant_doc_ids"], "answer": r["answer"]})
    recs.sort(key=lambda x: (x["hit@5"], x["context_recall"], x["answer_correctness"]))
    return recs[:n]


def render_charts(bench: dict, full_runs: dict, bundle: dict):
    best = bench["best_config"]["retriever"]
    charts.retriever_comparison(bench, FIG / "retriever_comparison.png")
    charts.ragas_overview(bench, FIG / "ragas_metrics.png")
    charts.hit_at_k_curves(bench, FIG / "hit_at_k.png")
    charts.chunk_sweep(bench, FIG / "chunk_sweep.png")
    charts.by_question_type(full_runs[("standard", best)], FIG / "by_question_type.png",
                            f"Scores by question type — standard set ({best})")
    charts.per_question_heatmap(full_runs[("hard", best)], FIG / "per_question_heatmap_hard.png",
                                f"Per-question scores — hard set ({best})")
    charts.metric_validation(bench["metric_validation"], FIG / "metric_validation.png")
    charts.reranker_training(bundle["history"], bundle["summary"], FIG / "reranker_training.png")
    charts.reranker_diagnostics(bundle, FIG / "reranker_diagnostics.png")
    charts.score_distributions(full_runs[("hard", best)], FIG / "score_distributions_hard.png",
                               f"Score distributions — hard set ({best})")
