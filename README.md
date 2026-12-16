# RAG Evaluation System

**Measure how well a Retrieval-Augmented Generation pipeline retrieves and answers — with
retrieval metrics (Hit@k, MRR, nDCG) and RAGAS metrics (faithfulness, answer relevancy,
context precision, context recall, answer correctness) — and get a report that says what is
wrong and what to fix.**

Runs fully offline on a laptop CPU in ~30 seconds, is deterministic (same scores every run),
and comes with a web dashboard, a CLI, an auto-generated HTML/Markdown report, a trained
reranker, unit tests and a CI quality gate.

![Dashboard](docs/images/ui_dashboard.png)

---

## Contents
1. [What problem this solves](#1-what-problem-this-solves)
2. [Results](#2-results)
3. [Quick start](#3-quick-start)
4. [Using the dashboard](#4-using-the-dashboard)
5. [Using the CLI](#5-using-the-cli)
6. [How it works](#6-how-it-works)
7. [The metrics explained](#7-the-metrics-explained)
8. [Training the reranker](#8-training-the-reranker)
9. [Can we trust the metrics?](#9-can-we-trust-the-metrics)
10. [Evaluate your own data / an LLM](#10-evaluate-your-own-data--an-llm)
11. [Project structure](#11-project-structure)
12. [Testing and CI](#12-testing-and-ci)
13. [Limitations and honest notes](#13-limitations-and-honest-notes)

---

## 1. What problem this solves

A RAG system has two places to fail:

1. **Retrieval** — the retriever doesn't fetch the passage that contains the answer.
2. **Generation** — the passage is there, but the answer ignores it, gets it wrong, or adds
   things that aren't in it (hallucination).

Looking at a few answers by hand can't tell you which one is failing, how often, or whether a
change (new chunk size, new retriever, reranker) made things better. This system answers those
questions with numbers:

| Question | Metric |
|---|---|
| Did we fetch the right document? How high did we rank it? | Hit@k, Recall@k, MRR, nDCG@k |
| Did the retrieved text contain what the answer needs? | **Context recall** |
| Were the useful chunks ranked above the junk? | **Context precision** |
| Is every statement in the answer backed by the retrieved text? | **Faithfulness** |
| Does the answer address the question? | **Answer relevancy** |
| Does it match the reference answer? | **Answer correctness** |

---

## 2. Results

Benchmark: **54-document** cloud/DevOps/AI knowledge base (198 chunks), **6 retrievers**, two
eval sets — **62 standard questions** (worded like the docs) and **30 hard questions**
(paraphrased the way real users ask), k = 5. Full report:
[`reports/rag_evaluation_report.html`](reports/rag_evaluation_report.html) ·
[Markdown version](reports/rag_evaluation_report.md).

### Retrieval quality and response accuracy

| Retriever | Std Hit@5 | Std MRR | Std ctx recall | Std RAGAS | **Hard Hit@5** | **Hard MRR** | **Hard ctx recall** | **Hard RAGAS** |
|---|---|---|---|---|---|---|---|---|
| **tfidf** (best) | 1.000 | 0.992 | 0.992 | 0.905 | 0.633 | **0.583** | 0.500 | **0.589** |
| bm25 | 1.000 | 1.000 | 0.976 | 0.900 | 0.667 | 0.567 | 0.500 | 0.582 |
| hybrid (BM25 + LSA, RRF) | 1.000 | 1.000 | 0.992 | 0.905 | 0.600 | 0.511 | 0.500 | 0.577 |
| bm25 + reranker | 1.000 | 0.968 | 0.952 | 0.894 | 0.667 | 0.547 | 0.483 | 0.575 |
| hybrid + reranker | 1.000 | 0.976 | 0.952 | 0.890 | **0.700** | 0.556 | 0.483 | 0.575 |
| dense_lsa | 1.000 | 1.000 | 0.992 | 0.895 | 0.567 | 0.494 | 0.433 | 0.558 |

Answer-level, best retriever: faithfulness **1.00**, answer relevancy **0.74**, answer
correctness **0.68** (standard set); answer correctness **0.30** (hard set).

![Retriever comparison](docs/images/retriever_comparison.png)

### Key findings (generated automatically by the report)

1. **Large drop on paraphrased questions.** Hit@5 falls from **100% → 63%** and context recall
   from **0.99 → 0.50** when users don't reuse the documents' wording. An eval set made only of
   "easy" questions would have reported a near-perfect system. This is the most important finding.
2. **Keyword retrieval beats the offline "dense" model.** LSA embeddings learned from 54
   documents can't learn real synonyms (hard MRR 0.49 vs 0.58 for TF-IDF). A pre-trained neural
   embedding model is the fix (recommendation P1).
3. **The learned reranker gives mixed results.** It lifts MRR 0.923 → 0.969 on synthetic
   validation queries and raises hybrid's hard Hit@5 0.60 → 0.70, but slightly demotes some
   already-correct first results on easy questions. Its synthetic training queries are
   keyword-shaped, so the gains only partly transfer to real phrasing — a classic train/test
   distribution mismatch.
4. **Chunking matters a lot.** On the hard set the RAGAS score ranges from 0.49 (1-sentence
   chunks, ~17 tokens) to 0.71 (whole document, ~81 tokens): tiny chunks cut the answer off
   from its context.
5. **The metrics were validated.** Deliberately corrupting the pipeline makes each metric drop
   exactly where it should (section 9).

![Hit@k curves](docs/images/hit_at_k.png)

### Recommendations (from the report)

| Priority | Action | Why |
|---|---|---|
| P1 | Add a pre-trained neural embedding model + hybrid search | Paraphrased questions lose 37 pts Hit@5 |
| P1 | Add query rewriting / expansion (multi-query, HyDE) | Users describe symptoms, docs use names |
| P2 | Retrain the reranker on question-shaped data, or use a cross-encoder | It over-weights word overlap |
| P2 | Use larger chunks (~60–80 tokens) | Highest context recall on hard questions |
| P2 | Use an LLM generator for synthesis | Extractive answers can't combine facts (correctness 0.68) |
| P3 | Grow the eval set to 200+ and keep the CI gate | 92 questions → ±~10 pt confidence intervals |
| P3 | Cross-check with LLM-judged RAGAS | Local judge is an approximation |

---

## 3. Quick start

```bash
git clone https://github.com/<you>/rag-eval-system.git
cd rag-eval-system
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python -m ragevals benchmark      # ~30 s: trains reranker, runs everything, writes reports/
python app/server.py              # open http://127.0.0.1:5000
```

Python 3.10+. No GPU, API key or internet needed. Docker: `docker build -t rag-eval . && docker run -p 5000:5000 rag-eval`.

---

## 4. Using the dashboard

| Page | What it does |
|---|---|
| **Dashboard** | KPI cards (standard vs hard), retriever leaderboard, key findings, all charts, recommendations. "Re-run benchmark" runs everything in the background. |
| **Run evaluation** | Pick retriever, top-k, chunking strategy/size/overlap, eval set and generator → live progress bar → results page. |
| **Runs & questions** | Every saved run with all metrics side by side. Open one to drill into each question. |
| **Playground** | Ask any question, optionally give a reference answer, and see retrieval, the answer, claim-by-claim verdicts and live RAGAS scores. |
| **Full report** | The generated HTML report. |

**Run an evaluation with live progress:**
![Evaluate](docs/images/ui_evaluate_running.png)

**Drill into a failure.** Filter by "retrieval misses" and open a question to see why it failed.
Here the user asked *"How do I add more copies of my web app automatically when it gets busy?"*
— the answer is the Horizontal Pod Autoscaler, but keyword retrieval fetched the RDS Multi-AZ
document (it matches "copies" and "automatically"). Each chunk is tagged *gold doc* /
*useful* / *not useful*, and each statement is tagged *supported* / *unsupported*:
![Question drill-down](docs/images/ui_question_drilldown.png)

**Playground:**
![Playground](docs/images/ui_playground.png)

**All runs side by side:**
![Runs](docs/images/ui_runs.png)

**Generated report:**
![Report](docs/images/ui_report.png)

---

## 5. Using the CLI

```bash
python -m ragevals benchmark                     # full study + report (add --retrain to retrain the reranker)
python -m ragevals evaluate --retriever bm25 --k 3 --eval-set hard \
       --chunk-strategy fixed --chunk-size 80 --chunk-overlap 20
python -m ragevals ask "How long can a Lambda function run?" --retriever hybrid
python -m ragevals train-reranker
python -m ragevals check --min-ragas 0.85 --min-hit 0.95   # CI gate: exit code 1 on regression
python -m ragevals ragas                         # optional, official ragas + LLM judge
python scripts/ablation_generator.py             # ablation study for the answer generator
```

Retrievers: `bm25`, `tfidf`, `dense_lsa`, `hybrid`, `bm25_rerank`, `hybrid_rerank` (+ `dense_sbert`
if sentence-transformers is installed).

---

## 6. How it works

```mermaid
flowchart LR
    Q[Question] --> RET[Retriever<br/>BM25 / TF-IDF / LSA / Hybrid]
    RET -->|top 20| RR[MLP reranker<br/>optional]
    RET -->|top k| CTX[Contexts]
    RR -->|top k| CTX
    CTX --> GEN[Generator<br/>extractive or LLM]
    GEN --> ANS[Answer]
    CTX & ANS & REF[Reference answer + gold doc ids] --> MET[Metrics]
    MET --> REP[Report + Dashboard]
```

**Step by step, for every question in the eval set:**

1. **Chunk** the 54 documents (default: 2-sentence windows with 1-sentence overlap → 198 chunks).
2. **Retrieve** the top-k chunks:
   * **BM25** (written from scratch) — keyword scoring with term-frequency saturation (`k1=1.5`)
     and length normalisation (`b=0.75`).
   * **TF-IDF** — cosine similarity over stemmed unigrams + bigrams.
   * **Dense (LSA)** — TF-IDF compressed to 64 "topic" dimensions with SVD; an offline stand-in
     for neural embeddings.
   * **Hybrid** — Reciprocal Rank Fusion: `score = Σ 1/(60 + rank)` over BM25 and LSA.
   * **+ Reranker** — a trained MLP re-scores the top 20 candidates (section 8).
3. **Generate** an answer. The default *extractive* generator picks the 1–2 context sentences
   that best answer the question, using word coverage, TF-IDF similarity, an **expected-answer-type
   prior** ("how long" → prefer sentences with durations) and a **document-consensus prior**
   (prefer the document most retrieved chunks come from). Both priors were kept only after
   an ablation showed they help (mean answer correctness 0.473 → 0.488;
   `reports/ablation_generator.json`). It's deterministic and free; switch to an LLM with `--generator llm`.
4. **Score** retrieval and RAGAS metrics (section 7).
5. **Aggregate** overall, by question type (factoid, paraphrase, comparison, multi-hop, reasoning),
   and store every question's contexts, answer and claim verdicts.

The **benchmark** repeats this for 6 retrievers × 2 eval sets, sweeps 7 chunking settings,
computes Hit@k for k = 1…10, validates the metrics, trains the reranker, then writes charts,
findings and recommendations. Findings are computed from the numbers, not hard-coded, so
they change if your data does.

---

## 7. The metrics explained

Full formulas: [`docs/METRICS.md`](docs/METRICS.md).

**Retrieval metrics** (need gold document ids):
* **Hit@5** — share of questions with at least one relevant document in the top 5.
* **Recall@5** — share of *all* relevant documents found (matters for multi-document questions).
* **MRR** — 1 / rank of the first relevant document, averaged. 1.0 = always first.
* **nDCG@5** — rewards relevant documents near the top.

**RAGAS metrics** — same definitions as the [RAGAS paper](https://arxiv.org/abs/2309.15217);
the LLM judge is replaced by a local lexical + semantic judge:

* **Faithfulness** = supported answer statements / all answer statements. Low = hallucination.
* **Answer relevancy** — does the answer address the question? (0 for "I don't know".)
* **Context precision** — are useful chunks ranked first? `Σ precision@k·useful_k / #useful`.
* **Context recall** = reference-answer statements found in the context / all reference statements.
* **Answer correctness** = 0.75 × token F1 + 0.25 × semantic similarity to the reference.

A statement counts as **supported** if some context sentence (or adjacent pair) scores
≥ 0.5 on `0.65 × word overlap + 0.35 × TF-IDF cosine`.

> Why Hit@5 = 1.00 but context recall < 1.00? Hit@k is document-level: it says the right
> *document* appeared. Context recall says the right *passage* appeared. Example: for
> "How long can a Lambda function run?" BM25 at k=3 retrieves two Lambda chunks, so Hit@3 = 1,
> but neither contains "fifteen minutes", so context recall = 0. Both views are needed.

![RAGAS metrics](docs/images/ragas_metrics.png)
![By question type](docs/images/by_question_type.png)
![Per-question heatmap](docs/images/per_question_heatmap_hard.png)
![Chunk sweep](docs/images/chunk_sweep.png)

---

## 8. Training the reranker

The reranker is a small neural network (scikit-learn `MLPClassifier`, 32 → 16 hidden units)
that scores (query, chunk) pairs from 9 interpretable features: BM25 score, TF-IDF cosine,
LSA cosine, query-term coverage, bigram coverage, title overlap, first-stage rank, chunk length,
and best single-sentence coverage.

**Training data without labels.** No eval questions are used, so the eval sets stay a clean
test. Instead, **792 synthetic queries** are generated from corpus sentences: random word
dropout (keep 20–50%), synonym swaps, a distractor word from another chunk, shuffling, and a
question opener ("how do I …"). Each query's top-20 hybrid candidates are labelled 1 if they
contain the source sentence → **15,840 training pairs** (8.6% positive).

**Validation on unseen documents.** 20% of the *documents* (not pairs) are held out, so the
model can't memorise which words go with which chunk. Training runs 60 epochs with early
stopping on validation MRR.

**An honest detail.** The first version used light noise, and validation AUC hit 0.9996 at
epoch 1 — the task was too easy to teach anything. Making the queries noisier gave a real
learning curve: validation MRR **0.923 → 0.969** (best epoch 10, AUC 0.998).

![Reranker training](docs/images/reranker_training.png)
![Reranker diagnostics](docs/images/reranker_diagnostics.png)

On the real questions the gain is smaller and mixed (section 2, finding 3). That's the main
lesson of this experiment: **improvement on synthetic validation data does not guarantee
improvement on real users' questions** — which is exactly why you evaluate on a realistic set.

---

## 9. Can we trust the metrics?

A metric is only useful if it drops when the thing it measures breaks. The benchmark corrupts
the pipeline on purpose and re-scores it:

| Corruption | Faithfulness | Answer relevancy | Context precision | Context recall | Correctness |
|---|---|---|---|---|---|
| Clean | 1.00 | 0.74 | 0.89 | 0.99 | 0.68 |
| Fabricated sentence appended | **0.59** | 0.74 | 0.89 | 0.99 | 0.59 |
| Answer from another question | **0.02** | **0.03** | 0.89 | 0.99 | **0.01** |
| Contexts from another question | **0.02** | 0.74 | **0.01** | **0.02** | 0.68 |

Each metric reacts to its own failure and stays flat for the others.

![Metric validation](docs/images/metric_validation.png)

---

## 10. Evaluate your own data / an LLM

**Your own documents** — replace `data/corpus.jsonl` (one JSON per line):
```json
{"doc_id": "D01", "title": "Docker containers", "text": "Docker is a platform that ..."}
```
**Your own questions** — `data/eval_set.jsonl`:
```json
{"qid": "Q01", "question": "...", "reference_answer": "...", "relevant_doc_ids": ["D01"], "type": "factoid"}
```
Then `python -m ragevals benchmark --retrain`.

**An LLM generator** (OpenAI, Groq, Together, or local Ollama — any OpenAI-compatible API):
```bash
export RAG_LLM_BASE_URL=http://localhost:11434/v1   # Ollama; or https://api.openai.com/v1
export RAG_LLM_MODEL=llama3.1                       # or gpt-4o-mini
export RAG_LLM_API_KEY=...                          # not needed for Ollama
python -m ragevals evaluate --generator llm --retriever hybrid
```
With an LLM generator, faithfulness becomes a real hallucination measurement (the extractive
generator scores 1.00 by construction).

**Neural embeddings:** `pip install sentence-transformers` → a `dense_sbert` retriever appears
automatically (downloads `all-MiniLM-L6-v2` on first use).

**Official LLM-judged RAGAS:** `pip install -r requirements-optional.txt`, set `OPENAI_API_KEY`,
then `python -m ragevals ragas`. It scores the latest run and writes `reports/ragas_official.json`.

---

## 11. Project structure

```
rag-eval-system/
├── ragevals/                  # the evaluation library
│   ├── text.py                # tokenizer, stemmer, sentence + claim splitting
│   ├── data.py                # corpus / eval-set loading, 3 chunking strategies
│   ├── embeddings.py          # TF-IDF, LSA, optional sentence-transformers encoders
│   ├── retrievers.py          # BM25 (from scratch), TF-IDF, dense LSA, hybrid RRF
│   ├── reranker.py            # synthetic data, MLP training, feature importance
│   ├── generator.py           # extractive generator + OpenAI-compatible LLM generator
│   ├── metrics/
│   │   ├── retrieval.py       # Hit, Recall, Precision, MRR, nDCG
│   │   ├── ragas_style.py     # local RAGAS: faithfulness, relevancy, ctx precision/recall, correctness
│   │   └── ragas_adapter.py   # optional bridge to the official ragas library
│   ├── evaluator.py           # pipeline, scoring, aggregation, metric validation
│   ├── benchmark.py           # full study orchestration
│   ├── charts.py              # all figures
│   ├── report.py              # findings, recommendations, HTML + Markdown report
│   └── cli.py                 # `python -m ragevals ...`
├── app/                       # Flask dashboard (server.py, templates/, static/)
├── data/                      # corpus (54 docs), standard (62 Qs) + hard (30 Qs) eval sets
├── models/                    # trained reranker (.joblib) + training history (.json)
├── reports/                   # generated report, benchmark.json, figures/, runs/
├── docs/                      # METRICS.md, ARCHITECTURE.md, images/
├── scripts/                   # screenshots.py, ablation_generator.py
├── tests/                     # 30 pytest tests (metrics, pipeline, API)
├── .github/workflows/ci.yml   # tests + quality gate + benchmark artifact
├── Dockerfile · Makefile · pyproject.toml · requirements*.txt
```

---

## 12. Testing and CI

```bash
python -m pytest          # 30 tests, ~3 s
```
Tests cover the retrieval metric formulas, the RAGAS context-precision formula, faithfulness on
supported vs fabricated vs partly fabricated answers, chunking edge cases, data consistency (every
gold id exists), each retriever, the answer-type prior, a full evaluation with metric
validation, and the Flask pages and API.

`.github/workflows/ci.yml` runs on every push and PR: unit tests → **quality gate**
(`ragevals check`, fails the build if RAGAS < 0.85 or Hit@5 < 0.95) → full benchmark → uploads
the report as a build artifact. A change that makes retrieval worse can't be merged without anyone noticing.

---

## 13. Limitations and honest notes

* **The local judge approximates the LLM judge.** It is lexical-first: it can miss correct
  paraphrases and can't catch a negation that reuses the context's words. Cross-check with
  `python -m ragevals ragas` when using an LLM generator.
* **Faithfulness = 1.00 is by construction** with the extractive generator (it copies sentences).
  It's a real measurement only with `--generator llm`.
* **The "dense" retriever is LSA, not a neural model**, so the offline benchmark under-states
  what dense retrieval can do. That's why it's the P1 recommendation.
* **Small eval sets** (62 + 30 questions): differences under ~5 points between retrievers are
  within noise. The hard-vs-standard gap (37 points) is far larger than that.
* **Whole-document chunks win here because the documents are short** (~80 tokens). Re-run the
  sweep on long documents before copying that setting.
* The knowledge base and questions were written for this project; swap in your own (section 10).

---

## License
MIT — see [LICENSE](LICENSE).
