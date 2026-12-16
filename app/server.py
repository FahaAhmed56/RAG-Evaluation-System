"""Flask dashboard for the RAG evaluation system.

    python app/server.py            # http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import sys
import threading
import traceback
import uuid
from pathlib import Path

from flask import Flask, abort, jsonify, redirect, render_template, request, send_from_directory, url_for

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ragevals import charts  # noqa: E402
from ragevals.data import DATA_DIR, load_eval_set  # noqa: E402
from ragevals.evaluator import (EvalConfig, RAGPipeline, get_judge, list_runs, load_run,  # noqa: E402
                                run_evaluation)
from ragevals.metrics import (answer_correctness, answer_relevancy, context_precision,  # noqa: E402
                              context_recall, context_relevance_flags, faithfulness)
from ragevals.retrievers import available_retrievers  # noqa: E402

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
app = Flask(__name__)
JOBS: dict[str, dict] = {}
EVAL_SETS = {"standard": DATA_DIR / "eval_set.jsonl", "hard": DATA_DIR / "eval_set_hard.jsonl"}
_pipelines: dict[tuple, RAGPipeline] = {}


def benchmark() -> dict | None:
    p = REPORTS / "benchmark.json"
    return json.loads(p.read_text()) if p.exists() else None


def pipeline(retriever: str, k: int) -> RAGPipeline:
    key = (retriever, k)
    if key not in _pipelines:
        _pipelines[key] = RAGPipeline(EvalConfig(retriever=retriever, k=k))
    return _pipelines[key]


@app.template_filter("pct")
def pct(x):
    return f"{100 * float(x):.1f}%"


@app.template_filter("score_class")
def score_class(x):
    x = float(x)
    return "good" if x >= 0.75 else "mid" if x >= 0.5 else "bad"


# ------------------------------------------------------------------ pages
@app.route("/")
def dashboard():
    return render_template("dashboard.html", b=benchmark(), page="dashboard")


@app.route("/evaluate")
def evaluate_page():
    return render_template("evaluate.html", retrievers=available_retrievers(), page="evaluate")


@app.route("/runs")
def runs_page():
    return render_template("runs.html", runs=list_runs(), page="runs")


@app.route("/runs/<run_id>")
def run_detail(run_id):
    try:
        run = load_run(run_id)
    except FileNotFoundError:
        abort(404)
    chart = FIG / f"run_{run_id}.png"
    if not chart.exists():
        charts.single_run_summary(run, chart)
    return render_template("run_detail.html", run=run, k=run["config"]["k"], page="runs")


@app.route("/playground")
def playground():
    return render_template("playground.html", retrievers=available_retrievers(), page="playground")


@app.route("/report")
def report():
    if not (REPORTS / "rag_evaluation_report.html").exists():
        return redirect(url_for("dashboard"))
    return send_from_directory(REPORTS, "rag_evaluation_report.html")


@app.route("/figures/<path:name>")
def figures(name):
    return send_from_directory(FIG, name)


# ------------------------------------------------------------------ API
def _start_job(kind: str, fn) -> str:
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"id": job_id, "kind": kind, "status": "running", "done": 0, "total": 0, "result": None}

    def target():
        try:
            JOBS[job_id]["result"] = fn(JOBS[job_id])
            JOBS[job_id]["status"] = "finished"
        except Exception as e:  # surface errors in the UI
            JOBS[job_id].update(status="error", error=f"{e}", trace=traceback.format_exc())

    threading.Thread(target=target, daemon=True).start()
    return job_id


@app.post("/api/evaluate")
def api_evaluate():
    f = request.get_json(force=True)
    cfg = EvalConfig(retriever=f.get("retriever", "hybrid"), k=int(f.get("k", 5)),
                     chunk_strategy=f.get("chunk_strategy", "sentence"), chunk_size=int(f.get("chunk_size", 2)),
                     chunk_overlap=int(f.get("chunk_overlap", 1)), generator=f.get("generator", "extractive"))
    set_name = f.get("eval_set", "standard")
    if set_name not in EVAL_SETS:
        return jsonify(error="unknown eval set"), 400

    def work(job):
        def progress(i, n):
            job["done"], job["total"] = i, n
        run = run_evaluation(cfg, items=load_eval_set(EVAL_SETS[set_name]), save=False, progress=progress)
        run["eval_set"] = set_name
        from ragevals.evaluator import save_run
        save_run(run)
        return {"run_id": run["run_id"]}
    return jsonify(job_id=_start_job("evaluate", work))


@app.post("/api/benchmark")
def api_benchmark():
    def work(job):
        from ragevals.benchmark import run_benchmark
        job["total"] = 1
        run_benchmark()
        job["done"] = 1
        return {"ok": True}
    return jsonify(job_id=_start_job("benchmark", work))


@app.get("/api/jobs/<job_id>")
def api_job(job_id):
    job = JOBS.get(job_id)
    return (jsonify(job), 200) if job else (jsonify(error="no such job"), 404)


@app.post("/api/ask")
def api_ask():
    f = request.get_json(force=True)
    q = (f.get("question") or "").strip()
    if not q:
        return jsonify(error="question is required"), 400
    retriever, k = f.get("retriever", "hybrid"), int(f.get("k", 5))
    ref = (f.get("reference") or "").strip()
    out = pipeline(retriever, k).ask(q)
    judge = get_judge()
    ctx = [rc.chunk.text for rc in out["contexts"]]
    faith, claims = faithfulness(out["answer"], ctx, judge)
    scores = {"faithfulness": faith, "answer_relevancy": answer_relevancy(q, out["answer"], judge)}
    flags = [None] * len(ctx)
    if ref:
        flags = context_relevance_flags(ctx, ref, judge)
        scores.update(context_precision=context_precision(flags),
                      context_recall=context_recall(ref, ctx, judge)[0],
                      answer_correctness=answer_correctness(out["answer"], ref, judge))
    return jsonify(
        answer=out["answer"],
        contexts=[{**rc.to_dict(), "useful": fl} for rc, fl in zip(out["contexts"], flags)],
        claims=[c.to_dict() for c in claims],
        scores={k_: round(v, 3) for k_, v in scores.items()},
        latency_ms={"retrieval": round(out["retrieval_ms"], 1), "generation": round(out["generation_ms"], 1)},
    )


@app.get("/api/runs")
def api_runs():
    return jsonify(list_runs())


@app.get("/api/eval-set/<name>")
def api_eval_set(name):
    if name not in EVAL_SETS:
        abort(404)
    return jsonify([i.__dict__ for i in load_eval_set(EVAL_SETS[name])])


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    a = ap.parse_args()
    app.run(host=a.host, port=a.port, debug=False, threaded=True)
