"""Turn benchmark results into findings, recommendations, and HTML / Markdown / JSON reports."""
from __future__ import annotations

import base64
from datetime import datetime
from pathlib import Path

from jinja2 import Template

from .data import ROOT

REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"
METRIC_HELP = {
    "hit@5": "Share of questions with at least one relevant document in the top 5.",
    "mrr": "Mean reciprocal rank of the first relevant document (1.0 = always ranked first).",
    "ndcg@5": "Ranking quality that rewards relevant documents near the top.",
    "context_precision": "RAGAS: are the useful chunks ranked above the useless ones?",
    "context_recall": "RAGAS: share of the reference answer's facts present in the retrieved context.",
    "faithfulness": "RAGAS: share of answer statements supported by the retrieved context.",
    "answer_relevancy": "RAGAS: does the answer address the question that was asked?",
    "answer_correctness": "RAGAS-style: factual overlap + semantic similarity with the reference answer.",
}


TYPE_EXPLAIN = {
    "paraphrase": "When the question shares few words with the document, both retrieval and the extractive "
                  "answer selector latch onto sentences with overlapping words instead of the one that answers it.",
    "multi-hop": "These need facts from two documents; a short extractive answer usually covers only one.",
    "comparison": "Comparisons need both sides; a two-sentence extractive answer often covers only one side.",
    "reasoning": "These need an explanation ('why'), which is spread across sentences rather than stated once.",
}


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def build_findings(b: dict) -> list[dict]:
    best = b["best_config"]["retriever"]
    std, hard = b["retriever_runs"]["standard"][best]["aggregate"], b["retriever_runs"]["hard"][best]["aggregate"]
    f = []
    f.append({"title": "Overall quality", "severity": "info",
              "text": f"Best configuration is <b>{best}</b> (k=5). Combined RAGAS score "
                      f"{b['best_config']['combined_ragas']:.3f}. On the standard set it reaches Hit@5 {pct(std['hit@5'])}, "
                      f"context recall {pct(std['context_recall'])} and answer correctness {pct(std['answer_correctness'])}."})
    gap = std["hit@5"] - hard["hit@5"]
    f.append({"title": "Large drop on paraphrased questions", "severity": "high" if gap > 0.2 else "medium",
              "text": f"Hit@5 falls from {pct(std['hit@5'])} (standard) to {pct(hard['hit@5'])} (hard, paraphrased) "
                      f"— a {pct(gap)} gap. Context recall falls from {pct(std['context_recall'])} to "
                      f"{pct(hard['context_recall'])}. Retrieval depends heavily on the user reusing the documents' own "
                      f"words; real users often don't."})
    first = {r: b["retriever_runs"]["hard"][r]["aggregate"] for r in ["bm25", "tfidf", "dense_lsa", "hybrid"]}
    top_first = max(first, key=lambda r: first[r]["mrr"])
    f.append({"title": "Sparse vs dense retrieval", "severity": "medium",
              "text": "Hard-set MRR — " + ", ".join(f"{r}: {first[r]['mrr']:.3f}" for r in first) +
                      f". <b>{top_first}</b> ranks best. The offline LSA 'dense' encoder does not beat keyword "
                      f"search here: with only {b['corpus']['documents']} documents it cannot learn real synonyms, "
                      f"which is exactly what a pre-trained neural embedding model provides."})
    rr = b["retriever_runs"]
    parts, d_mrr_hard, d_mrr_std = [], [], []
    for base in ("bm25", "hybrid"):
        h0, h1 = rr["hard"][base]["aggregate"], rr["hard"][f"{base}_rerank"]["aggregate"]
        s0, s1 = rr["standard"][base]["aggregate"], rr["standard"][f"{base}_rerank"]["aggregate"]
        d_mrr_hard.append(h1["mrr"] - h0["mrr"])
        d_mrr_std.append(s1["mrr"] - s0["mrr"])
        parts.append(f"{base}: hard Hit@5 {h0['hit@5']:.2f}→{h1['hit@5']:.2f}, hard MRR {h0['mrr']:.3f}→{h1['mrr']:.3f}, "
                     f"standard MRR {s0['mrr']:.3f}→{s1['mrr']:.3f}")
    mh, ms = sum(d_mrr_hard) / 2, sum(d_mrr_std) / 2
    verdict = ("improves ranking" if mh > 0.01 and ms > -0.01 else
               "gives mixed results" if mh > 0 or any(d > 0 for d in d_mrr_hard) else "does not transfer to real questions")
    top_feat = max(b["reranker"]["feature_importance"], key=b["reranker"]["feature_importance"].get)
    f.append({"title": f"Learned reranker {verdict}", "severity": "medium",
              "text": f"On synthetic validation queries from unseen documents the MLP reranker lifts MRR "
                      f"{b['reranker']['val_mrr_first_stage']:.3f} → {b['reranker']['val_mrr_reranked']:.3f}. "
                      f"On the real questions: {'; '.join(parts)}. "
                      + ("On easy questions it sometimes demotes an already-correct first result. " if ms < 0 else "")
                      + f"Its top feature is <code>{top_feat}</code> — it "
                      f"learned word-overlap cues from keyword-style synthetic queries, which only partly transfer "
                      f"to how people actually phrase questions."})
    sweep = b["chunk_sweep"]
    best_chunk = max(sweep, key=lambda s: s["aggregate"]["ragas_score"])
    worst_chunk = min(sweep, key=lambda s: s["aggregate"]["ragas_score"])
    f.append({"title": "Chunking matters", "severity": "medium",
              "text": f"On the hard set the best chunking was <b>{best_chunk['label']}</b> "
                      f"(RAGAS {best_chunk['aggregate']['ragas_score']:.3f}, ~{best_chunk['avg_chunk_tokens']:.0f} tokens) and "
                      f"the worst was <b>{worst_chunk['label']}</b> ({worst_chunk['aggregate']['ragas_score']:.3f}, "
                      f"~{worst_chunk['avg_chunk_tokens']:.0f} tokens)."})
    types = {t: v for t, v in b["retriever_runs"]["standard"][best]["by_type"].items() if v["n"] >= 3}
    weakest_type = min(types.items(), key=lambda kv: kv[1]["answer_correctness"])
    f.append({"title": f"Weakest question type: {weakest_type[0]}", "severity": "medium",
              "text": f"Answer correctness for '{weakest_type[0]}' questions is "
                      f"{pct(weakest_type[1]['answer_correctness'])} (n={weakest_type[1]['n']}), versus "
                      f"{pct(std['answer_correctness'])} overall. " + TYPE_EXPLAIN.get(weakest_type[0], "")})
    mv = b["metric_validation"]
    f.append({"title": "The metrics themselves were validated", "severity": "info",
              "text": f"Injecting a fabricated sentence dropped faithfulness {mv['clean']['faithfulness']:.2f} → "
                      f"{mv['hallucination_injected']['faithfulness']:.2f}; swapping in another question's answer dropped "
                      f"answer relevancy {mv['clean']['answer_relevancy']:.2f} → {mv['answer_swapped']['answer_relevancy']:.2f}; "
                      f"swapping contexts dropped context recall {mv['clean']['context_recall']:.2f} → "
                      f"{mv['contexts_swapped']['context_recall']:.2f}. Each metric reacts to the failure it is meant to catch."})
    f.append({"title": "Faithfulness is high by design", "severity": "info",
              "text": f"Faithfulness is {pct(std['faithfulness'])} because the default generator is extractive: it "
                      "copies sentences from the context, so it cannot hallucinate. Switch to the LLM generator "
                      "(see README) to measure a real model's hallucination rate."})
    return f


def build_recommendations(b: dict) -> list[dict]:
    best = b["best_config"]["retriever"]
    hard = b["retriever_runs"]["hard"][best]["aggregate"]
    std = b["retriever_runs"]["standard"][best]["aggregate"]
    recs = []
    if std["hit@5"] - hard["hit@5"] > 0.15:
        recs.append({"priority": "P1", "title": "Add a pre-trained neural embedding model and use hybrid search",
                     "why": f"Paraphrased questions lose {pct(std['hit@5'] - hard['hit@5'])} Hit@5.",
                     "how": "pip install sentence-transformers; the 'dense_sbert' retriever is detected "
                            "automatically. Fuse it with BM25 via the existing hybrid RRF retriever."})
        recs.append({"priority": "P1", "title": "Add query rewriting / expansion",
                     "why": "Users describe symptoms ('restarts in a loop') rather than names ('startup probe').",
                     "how": "Before retrieval, have an LLM rewrite the question into 2–3 keyword-rich variants "
                            "(multi-query or HyDE) and fuse the results."})
    recs.append({"priority": "P2", "title": "Retrain the reranker on question-shaped data",
                 "why": "It is trained on keyword fragments, so it over-weights word overlap.",
                 "how": "Generate natural-language questions per chunk with an LLM, or use a pre-trained "
                        "cross-encoder (e.g. ms-marco-MiniLM-L-6-v2) instead of the feature MLP."})
    sweep = max(b["chunk_sweep"], key=lambda s: s["aggregate"]["ragas_score"])
    recs.append({"priority": "P2", "title": f"Use the '{sweep['label']}' chunking setting",
                 "why": f"Highest RAGAS score on the hard set ({sweep['aggregate']['ragas_score']:.3f}). Caveat: documents "
                        f"here are short (~80 tokens), so larger chunks win; on long documents re-run the sweep.",
                 "how": f"chunk_strategy={sweep['config']['chunk_strategy']}, chunk_size={sweep['config']['chunk_size']}, "
                        f"chunk_overlap={sweep['config']['chunk_overlap']}."})
    if std["answer_correctness"] < 0.75:
        recs.append({"priority": "P2", "title": "Use an LLM generator for synthesis",
                     "why": f"Answer correctness is {pct(std['answer_correctness'])}; extractive answers can't combine facts.",
                     "how": "Set RAG_LLM_BASE_URL / RAG_LLM_MODEL and run with --generator llm; keep watching "
                            "faithfulness, which will no longer be 100% by construction."})
    recs.append({"priority": "P3", "title": "Grow the evaluation set and add it to CI",
                 "why": f"{sum(b['eval_sets'].values())} questions give wide confidence intervals (±~10 points).",
                 "how": "Log real user questions, label gold documents, aim for 200+ items. The included GitHub "
                        "Action fails the build if quality drops below thresholds."})
    recs.append({"priority": "P3", "title": "Cross-check with LLM-judged RAGAS",
                 "why": "Local metrics are lexical/semantic approximations of the LLM judge.",
                 "how": "pip install ragas langchain-openai, set OPENAI_API_KEY, run `python -m ragevals ragas`."})
    return recs


def _img(name: str) -> str:
    p = FIG / name
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode() if p.exists() else ""


HTML = Template(r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>RAG Evaluation Report</title>
<style>
body{font-family:Inter,Segoe UI,system-ui,sans-serif;margin:0;background:#f6f7fb;color:#111827;line-height:1.55}
.wrap{max-width:1150px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:30px;margin:0 0 4px} h2{margin-top:44px;border-bottom:2px solid #e5e7eb;padding-bottom:6px}
.sub{color:#6b7280}.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:22px 0}
.card{background:#fff;border-radius:12px;padding:14px 16px;box-shadow:0 1px 3px rgba(0,0,0,.07)}
.card .v{font-size:26px;font-weight:700}.card .l{font-size:12px;color:#6b7280;text-transform:uppercase;letter-spacing:.04em}
table{border-collapse:collapse;width:100%;background:#fff;border-radius:10px;overflow:hidden;font-size:13.5px;box-shadow:0 1px 3px rgba(0,0,0,.06)}
th,td{padding:8px 10px;border-bottom:1px solid #eef0f4;text-align:left} th{background:#f3f4f6;font-weight:600}
td.n{text-align:right;font-variant-numeric:tabular-nums} tr.best td{background:#ecfdf5;font-weight:600}
img{max-width:100%;background:#fff;border-radius:10px;padding:8px;box-shadow:0 1px 3px rgba(0,0,0,.06);margin:10px 0}
.f{background:#fff;border-left:5px solid #2563eb;border-radius:8px;padding:12px 16px;margin:10px 0}
.f.high{border-color:#dc2626}.f.medium{border-color:#f59e0b}.tag{font-size:11px;font-weight:700;padding:2px 8px;border-radius:99px;background:#e5e7eb;margin-right:6px}
.P1{background:#fee2e2;color:#991b1b}.P2{background:#fef3c7;color:#92400e}.P3{background:#dbeafe;color:#1e40af}
code{background:#eef2ff;padding:1px 5px;border-radius:4px;font-size:12.5px}.small{font-size:12.5px;color:#6b7280}
</style></head><body><div class="wrap">
<h1>RAG Evaluation Report</h1>
<div class="sub">Generated {{ now }} · {{ b.corpus.documents }} documents · {{ b.corpus.chunks }} chunks ·
{{ b.eval_sets.standard }} standard + {{ b.eval_sets.hard }} hard questions · runtime {{ b.runtime_s }}s</div>
{% set s = b.retriever_runs.standard[best].aggregate %}{% set h = b.retriever_runs.hard[best].aggregate %}
<div class="cards">
<div class="card"><div class="l">Best retriever</div><div class="v">{{ best }}</div></div>
<div class="card"><div class="l">RAGAS score (std / hard)</div><div class="v">{{ '%.2f'|format(s.ragas_score) }} / {{ '%.2f'|format(h.ragas_score) }}</div></div>
<div class="card"><div class="l">Hit@5 (std / hard)</div><div class="v">{{ '%.0f'|format(100*s['hit@5']) }}% / {{ '%.0f'|format(100*h['hit@5']) }}%</div></div>
<div class="card"><div class="l">Context recall (std / hard)</div><div class="v">{{ '%.2f'|format(s.context_recall) }} / {{ '%.2f'|format(h.context_recall) }}</div></div>
<div class="card"><div class="l">Answer correctness (std)</div><div class="v">{{ '%.2f'|format(s.answer_correctness) }}</div></div>
</div>

<h2>1. Key findings</h2>
{% for f in findings %}<div class="f {{ f.severity }}"><b>{{ f.title }}.</b> {{ f.text|safe }}</div>{% endfor %}

<h2>2. Retrieval quality</h2>
{% for set_name, runs in b.retriever_runs.items() %}
<h3>{{ set_name|capitalize }} set</h3>
<table><tr><th>Retriever</th><th>Hit@5</th><th>Recall@5</th><th>MRR</th><th>nDCG@5</th><th>Ctx precision</th><th>Ctx recall</th><th>p50 latency</th></tr>
{% for r, x in runs.items() %}{% set a = x.aggregate %}<tr class="{{ 'best' if r == best else '' }}"><td>{{ r }}</td>
<td class="n">{{ '%.3f'|format(a['hit@5']) }}</td><td class="n">{{ '%.3f'|format(a['recall@5']) }}</td><td class="n">{{ '%.3f'|format(a.mrr) }}</td>
<td class="n">{{ '%.3f'|format(a['ndcg@5']) }}</td><td class="n">{{ '%.3f'|format(a.context_precision) }}</td><td class="n">{{ '%.3f'|format(a.context_recall) }}</td>
<td class="n">{{ x.latency_ms.retrieval_p50 }} ms</td></tr>{% endfor %}</table>
{% endfor %}
<img src="{{ img('retriever_comparison.png') }}"><img src="{{ img('hit_at_k.png') }}">

<h2>3. Response accuracy (RAGAS)</h2>
<table><tr><th>Retriever</th><th>Set</th><th>Faithfulness</th><th>Answer relevancy</th><th>Context precision</th><th>Context recall</th><th>Answer correctness</th><th>RAGAS score</th></tr>
{% for set_name, runs in b.retriever_runs.items() %}{% for r, x in runs.items() %}{% set a = x.aggregate %}
<tr class="{{ 'best' if r == best else '' }}"><td>{{ r }}</td><td>{{ set_name }}</td><td class="n">{{ '%.3f'|format(a.faithfulness) }}</td><td class="n">{{ '%.3f'|format(a.answer_relevancy) }}</td>
<td class="n">{{ '%.3f'|format(a.context_precision) }}</td><td class="n">{{ '%.3f'|format(a.context_recall) }}</td><td class="n">{{ '%.3f'|format(a.answer_correctness) }}</td><td class="n">{{ '%.3f'|format(a.ragas_score) }}</td></tr>
{% endfor %}{% endfor %}</table>
<img src="{{ img('ragas_metrics.png') }}"><img src="{{ img('by_question_type.png') }}"><img src="{{ img('score_distributions_hard.png') }}">

<h2>4. Chunking sweep</h2>
<table><tr><th>Chunking</th><th>Chunks</th><th>Avg tokens</th><th>Hit@5</th><th>Ctx precision</th><th>Ctx recall</th><th>Answer correctness</th><th>RAGAS</th></tr>
{% for c in b.chunk_sweep %}{% set a = c.aggregate %}<tr><td>{{ c.label }}</td><td class="n">{{ c.chunks }}</td><td class="n">{{ c.avg_chunk_tokens }}</td><td class="n">{{ '%.3f'|format(a['hit@5']) }}</td>
<td class="n">{{ '%.3f'|format(a.context_precision) }}</td><td class="n">{{ '%.3f'|format(a.context_recall) }}</td><td class="n">{{ '%.3f'|format(a.answer_correctness) }}</td><td class="n">{{ '%.3f'|format(a.ragas_score) }}</td></tr>{% endfor %}</table>
<img src="{{ img('chunk_sweep.png') }}">

<h2>5. Failure analysis — worst questions</h2>
<table><tr><th>Set</th><th>Q</th><th>Question</th><th>Gold</th><th>Retrieved</th><th>Hit@5</th><th>Correctness</th></tr>
{% for w in b.worst_questions %}<tr><td>{{ w.set }}</td><td>{{ w.qid }}</td><td>{{ w.question }}</td><td>{{ w.gold_docs|join(', ') }}</td>
<td class="small">{{ w.retrieved_docs|join(', ') }}</td><td class="n">{{ '%.0f'|format(w['hit@5']) }}</td><td class="n">{{ '%.2f'|format(w.answer_correctness) }}</td></tr>{% endfor %}</table>
<img src="{{ img('per_question_heatmap_hard.png') }}">

<h2>6. Recommendations</h2>
<table><tr><th>Priority</th><th>Action</th><th>Why</th><th>How</th></tr>
{% for r in recs %}<tr><td><span class="tag {{ r.priority }}">{{ r.priority }}</span></td><td><b>{{ r.title }}</b></td><td>{{ r.why }}</td><td>{{ r.how }}</td></tr>{% endfor %}</table>

<h2>7. Can we trust these metrics?</h2>
<p>Each run was re-scored after deliberately breaking one part of the pipeline. A good metric must drop.</p>
<table><tr><th>Variant</th><th>Faithfulness</th><th>Answer relevancy</th><th>Context precision</th><th>Context recall</th><th>Answer correctness</th></tr>
{% for v, m in b.metric_validation.items() %}<tr><td>{{ v.replace('_',' ') }}</td>{% for k in ['faithfulness','answer_relevancy','context_precision','context_recall','answer_correctness'] %}<td class="n">{{ '%.3f'|format(m[k]) }}</td>{% endfor %}</tr>{% endfor %}</table>
<img src="{{ img('metric_validation.png') }}">

<h2>8. Reranker training</h2>
<p>{{ b.reranker.n_queries }} synthetic queries → {{ b.reranker.n_pairs }} (query, chunk) pairs, positive rate {{ '%.1f'|format(100*b.reranker.positive_rate) }}%.
Validation uses documents never seen in training ({{ b.reranker.val_docs|join(', ') }}). Best epoch {{ b.reranker.best_epoch }},
val AUC {{ '%.4f'|format(b.reranker.val_auc) }}, val MRR {{ '%.3f'|format(b.reranker.val_mrr_first_stage) }} → {{ '%.3f'|format(b.reranker.val_mrr_reranked) }}.</p>
<img src="{{ img('reranker_training.png') }}"><img src="{{ img('reranker_diagnostics.png') }}">

<h2>Appendix — metric definitions</h2>
<table>{% for k, v in help.items() %}<tr><td><code>{{ k }}</code></td><td>{{ v }}</td></tr>{% endfor %}</table>
<p class="small">RAGAS-style metrics are computed locally with a lexical + semantic judge (no LLM). See docs/METRICS.md.</p>
</div></body></html>""")


def write_reports(bench: dict) -> dict:
    findings, recs = build_findings(bench), build_recommendations(bench)
    bench["findings"], bench["recommendations"] = findings, recs
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = HTML.render(b=bench, best=bench["best_config"]["retriever"], findings=findings, recs=recs,
                       img=_img, help=METRIC_HELP, now=now)
    out_html = REPORTS / "rag_evaluation_report.html"
    out_html.write_text(html, encoding="utf-8")
    out_md = REPORTS / "rag_evaluation_report.md"
    out_md.write_text(markdown(bench, findings, recs, now), encoding="utf-8")
    import json
    (REPORTS / "benchmark.json").write_text(json.dumps(bench, indent=2))
    return {"html": out_html, "md": out_md}


def markdown(b: dict, findings: list, recs: list, now: str) -> str:
    import re
    best = b["best_config"]["retriever"]
    L = [f"# RAG Evaluation Report", "", f"_Generated {now} · {b['corpus']['documents']} documents · "
         f"{b['eval_sets']['standard']} standard + {b['eval_sets']['hard']} hard questions_", "",
         "## Key findings", ""]
    L += [f"- **{f['title']}.** {re.sub('<[^>]+>', '', f['text'])}" for f in findings]
    for set_name, runs in b["retriever_runs"].items():
        L += ["", f"## Results — {set_name} set (k=5)", "",
              "| Retriever | Hit@5 | MRR | nDCG@5 | Ctx prec | Ctx recall | Faithful | Ans relev | Ans correct | RAGAS |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for r, x in runs.items():
            a = x["aggregate"]
            name = f"**{r}**" if r == best else r
            L.append(f"| {name} | {a['hit@5']:.3f} | {a['mrr']:.3f} | {a['ndcg@5']:.3f} | {a['context_precision']:.3f} | "
                     f"{a['context_recall']:.3f} | {a['faithfulness']:.3f} | {a['answer_relevancy']:.3f} | "
                     f"{a['answer_correctness']:.3f} | {a['ragas_score']:.3f} |")
    L += ["", "![retrievers](figures/retriever_comparison.png)", "![ragas](figures/ragas_metrics.png)",
          "", "## Chunking sweep (hard set)", "", "| Chunking | Avg tokens | Hit@5 | Ctx recall | Ans correct | RAGAS |",
          "|---|---|---|---|---|---|"]
    for c in b["chunk_sweep"]:
        a = c["aggregate"]
        L.append(f"| {c['label']} | {c['avg_chunk_tokens']} | {a['hit@5']:.3f} | {a['context_recall']:.3f} | "
                 f"{a['answer_correctness']:.3f} | {a['ragas_score']:.3f} |")
    L += ["", "## Recommendations", ""]
    L += [f"{i}. **[{r['priority']}] {r['title']}** — {r['why']} _How:_ {r['how']}" for i, r in enumerate(recs, 1)]
    L += ["", "## Worst questions", "", "| Set | Q | Question | Gold | Retrieved | Hit@5 |", "|---|---|---|---|---|---|"]
    L += [f"| {w['set']} | {w['qid']} | {w['question']} | {', '.join(w['gold_docs'])} | "
          f"{', '.join(w['retrieved_docs'])} | {w['hit@5']:.0f} |" for w in b["worst_questions"]]
    return "\n".join(L) + "\n"
