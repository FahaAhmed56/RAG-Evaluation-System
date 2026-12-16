# Architecture

```mermaid
flowchart LR
    subgraph Data
      C[corpus.jsonl<br/>54 docs] --> CH[chunk_documents<br/>sentence / fixed / document]
      E1[eval_set.jsonl<br/>62 Qs] --- E2[eval_set_hard.jsonl<br/>30 paraphrased Qs]
    end
    CH --> R{Retriever}
    R -->|bm25| R1[BM25 from scratch]
    R -->|tfidf| R2[TF-IDF cosine]
    R -->|dense_lsa| R3[LSA embeddings]
    R -->|hybrid| R4[RRF fusion BM25 + LSA]
    R -->|*_rerank| R5[MLP reranker<br/>9 features]
    R --> G[Generator<br/>extractive or LLM]
    G --> M[Metrics]
    E1 --> M
    M --> M1[Retrieval: Hit, Recall, Precision, MRR, nDCG]
    M --> M2[RAGAS: faithfulness, relevancy,<br/>context precision / recall, correctness]
    M1 & M2 --> AGG[aggregate + by type]
    AGG --> REP[Report HTML / MD / JSON + charts]
    AGG --> UI[Flask dashboard]
```

## Modules (`ragevals/`)

| Module | Responsibility |
|---|---|
| `text.py` | Tokenizer that keeps tokens like `allkeys-lru` and `.github/workflows`; Porter-lite stemmer; sentence and claim splitting. No NLP dependencies. |
| `data.py` | Loads the corpus and eval sets; three chunking strategies with overlap. |
| `embeddings.py` | `TfidfEncoder`, `LSAEncoder` (TF-IDF → TruncatedSVD), optional `SentenceTransformerEncoder`. |
| `retrievers.py` | BM25 (implemented from scratch, k1=1.5, b=0.75), TF-IDF, LSA dense, hybrid Reciprocal Rank Fusion, factory `build_retriever`. |
| `reranker.py` | Feature extractor, synthetic query generator, MLP training loop with document-grouped validation, early stopping and permutation importance. |
| `generator.py` | Extractive generator (sentence scoring + answer-type and document-consensus priors) and an OpenAI-compatible LLM generator. |
| `metrics/retrieval.py` | Ranked-retrieval metrics at document level. |
| `metrics/ragas_style.py` | Local RAGAS implementation (see METRICS.md). |
| `metrics/ragas_adapter.py` | Optional bridge to the official `ragas` library. |
| `evaluator.py` | `RAGPipeline`, per-question scoring, aggregation, run storage, hit@k curves, metric validation. |
| `benchmark.py` | Orchestrates the full study: 6 retrievers × 2 eval sets, chunking sweep, reranker training, charts, report. |
| `charts.py` | All matplotlib figures. |
| `report.py` | Turns numbers into findings and prioritised recommendations; renders HTML (self-contained, images embedded) and Markdown. |
| `cli.py` | `python -m ragevals {benchmark, evaluate, ask, train-reranker, ragas, check}`. |

`app/server.py` is a Flask app with background jobs (threads + polling) so long evaluations
don't block the browser.

## Key design decisions

**Offline and deterministic by default.** Every score is reproducible bit-for-bit and costs nothing,
so the evaluation can run in CI on every commit. LLM-based judging and generation are opt-in.

**Two eval sets.** The standard set mirrors the documents' wording (as auto-generated eval sets
usually do); the hard set uses how people actually ask. The gap between them is the single
most important number in the report — an eval set made only of "easy" questions would have
reported ~100% retrieval and hidden the problem.

**Document-level retrieval metrics plus chunk-level context metrics.** Hit@k says the right
*document* was found; context recall says the right *passage* reached the generator. Showing
both explains cases like "Hit@5 = 1 but the answer is wrong".

**Reranker validated on unseen documents.** The validation split is grouped by document, so the
model can't just memorise which chunks go with which words. Early stopping keeps the epoch
with the best validation MRR.

**Metrics validated by corruption.** Before trusting a metric we check it drops when the thing
it measures is broken (see METRICS.md §3).

**Every generator heuristic is ablated.** `scripts/ablation_generator.py` switches each prior
on/off; both improved mean answer correctness (0.473 → 0.488), so both were kept.
