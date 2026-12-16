"""Command-line interface.

    python -m ragevals benchmark            # full benchmark + report (+ trains reranker if missing)
    python -m ragevals evaluate --retriever hybrid --k 5 --eval-set hard
    python -m ragevals ask "How long can a Lambda function run?"
    python -m ragevals train-reranker
    python -m ragevals ragas                # optional, official ragas with an LLM judge
    python -m ragevals check --min-ragas 0.8   # CI quality gate
"""
from __future__ import annotations

import argparse
import json
import sys

from .data import DATA_DIR, load_eval_set


def _set_path(name: str):
    return DATA_DIR / ("eval_set_hard.jsonl" if name == "hard" else "eval_set.jsonl") if name in ("standard", "hard") else name


def main(argv=None):
    p = argparse.ArgumentParser(prog="ragevals", description="RAG evaluation system")
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("benchmark", help="run the full benchmark and write the report")
    b.add_argument("--retrain", action="store_true", help="retrain the reranker first")

    e = sub.add_parser("evaluate", help="evaluate one configuration")
    e.add_argument("--retriever", default="hybrid")
    e.add_argument("--k", type=int, default=5)
    e.add_argument("--chunk-strategy", default="sentence", choices=["sentence", "fixed", "document"])
    e.add_argument("--chunk-size", type=int, default=2)
    e.add_argument("--chunk-overlap", type=int, default=1)
    e.add_argument("--generator", default="extractive", choices=["extractive", "llm"])
    e.add_argument("--eval-set", default="standard", help="'standard', 'hard', or a path to a .jsonl file")

    a = sub.add_parser("ask", help="ask one question and show retrieval + answer")
    a.add_argument("question")
    a.add_argument("--retriever", default="hybrid")
    a.add_argument("--k", type=int, default=5)

    sub.add_parser("train-reranker", help="train the learned reranker")
    r = sub.add_parser("ragas", help="score the latest run with the official ragas library (needs API key)")
    r.add_argument("--run", default=None)
    c = sub.add_parser("check", help="quality gate for CI: exit 1 if the standard set falls below thresholds")
    c.add_argument("--min-ragas", type=float, default=0.80)
    c.add_argument("--min-hit", type=float, default=0.90)
    c.add_argument("--retriever", default="hybrid")

    args = p.parse_args(argv)

    if args.cmd == "benchmark":
        from .benchmark import run_benchmark
        run_benchmark(retrain=args.retrain)

    elif args.cmd == "evaluate":
        from .evaluator import EvalConfig, run_evaluation
        cfg = EvalConfig(args.retriever, args.k, args.chunk_strategy, args.chunk_size, args.chunk_overlap, args.generator)
        run = run_evaluation(cfg, items=load_eval_set(_set_path(args.eval_set)),
                             progress=lambda i, n: print(f"\r  {i}/{n}", end="", file=sys.stderr))
        print(file=sys.stderr)
        print(json.dumps({"run_id": run["run_id"], "config": run["config"], "aggregate": run["aggregate"]}, indent=2))

    elif args.cmd == "ask":
        from .evaluator import EvalConfig, RAGPipeline
        out = RAGPipeline(EvalConfig(retriever=args.retriever, k=args.k)).ask(args.question)
        for rc in out["contexts"]:
            print(f"[{rc.rank}] {rc.chunk.chunk_id} ({rc.score:.3f}) {rc.chunk.title}: {rc.chunk.text[:110]}...")
        print("\nAnswer:", out["answer"])

    elif args.cmd == "train-reranker":
        from .data import chunk_documents, load_corpus
        from .reranker import train_reranker
        s = train_reranker(chunk_documents(load_corpus(), "sentence", 2, 1))["summary"]
        print(json.dumps(s, indent=2))

    elif args.cmd == "ragas":
        from .metrics.ragas_adapter import evaluate_with_ragas, ragas_available
        from .evaluator import RUNS_DIR
        if not ragas_available():
            sys.exit("ragas is not installed: pip install ragas langchain-openai  (and set OPENAI_API_KEY)")
        print(json.dumps(evaluate_with_ragas(args.run or RUNS_DIR.parent / "latest_run.json")["aggregate"], indent=2))

    elif args.cmd == "check":
        from .evaluator import EvalConfig, run_evaluation
        agg = run_evaluation(EvalConfig(retriever=args.retriever), save=False)["aggregate"]
        ok = agg["ragas_score"] >= args.min_ragas and agg["hit@5"] >= args.min_hit
        print(f"ragas_score={agg['ragas_score']:.3f} (min {args.min_ragas})  hit@5={agg['hit@5']:.3f} (min {args.min_hit})")
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
