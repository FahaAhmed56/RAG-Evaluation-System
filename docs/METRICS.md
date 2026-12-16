# Metrics reference

The system scores a RAG pipeline at three levels: **retrieval** (did we find the right
documents?), **context** (is the retrieved text the text we needed?) and **answer** (is the
response grounded, on-topic and correct?).

Notation: for a question *q*, the retriever returns chunks *c₁ … c_k* (in rank order); *G* is the
set of gold document ids; *R* is the reference answer; *A* is the generated answer.

---

## 1. Retrieval metrics (need gold document ids)

Chunks are first collapsed to a ranked list of **unique documents** (first occurrence wins), so
three chunks from the same document count once.

| Metric | Formula | Reads as |
|---|---|---|
| **Hit@k** | 1 if any of the top-k docs ∈ G else 0 | "Did we find *something* relevant?" |
| **Recall@k** | \|top-k ∩ G\| / \|G\| | "Did we find *all* relevant docs?" (matters for multi-hop) |
| **Precision@k** | \|top-k ∩ G\| / k | "How much of what we retrieved is relevant?" |
| **MRR** | 1 / rank of first relevant doc (0 if none in top-k) | "How high is the first good result?" |
| **nDCG@k** | Σ rel_i / log₂(i+1) ÷ ideal DCG | "Are relevant docs near the top?" |

All are averaged over questions. MRR in the tables is computed over the top-k list used by the
pipeline (k = 5); the hit@k chart uses MRR@10.

---

## 2. RAGAS metrics

[RAGAS](https://docs.ragas.io) (Es et al., 2023) defines reference-free and reference-based
metrics that use an LLM as the judge. This project implements the **same definitions** with a
local, deterministic judge, so it runs offline, costs nothing and gives identical scores on every
run. `ragevals/metrics/ragas_adapter.py` can also call the official library with an LLM.

### The local judge — `SupportJudge.support(statement, contexts)`

For each candidate evidence unit *u* (every context sentence, plus every pair of adjacent
sentences):

```
lexical(s, u)  = |content_tokens(s) ∩ content_tokens(u)| / |content_tokens(s)|   (stemmed, stopwords removed)
semantic(s, u) = cosine(TF-IDF(s), TF-IDF(u))                                      (uni+bigrams, fit on corpus)
score(s, u)    = 0.65 · lexical + 0.35 · semantic
support(s)     = max_u score(s, u)      →  supported if ≥ 0.5
```

The lexical term asks "are this statement's facts (its content words) present in the
evidence?" — the core of an entailment check for short factual statements. The semantic term
gives partial credit for re-phrasing.

### Statement splitting — `split_claims(text)`
RAGAS asks an LLM to break an answer into atomic statements. Here: split into sentences, then
on contrastive clause boundaries (`;`, `, while`, `, whereas`, `, but`). Fragments with fewer
than two content words are dropped.

### Faithfulness (reference-free)
```
faithfulness = (# answer statements supported by the retrieved context) / (# answer statements)
```
Measures hallucination. "I don't know" scores 1.0 (no unsupported claims), as in RAGAS.

### Answer relevancy (reference-free)
RAGAS generates questions from the answer and measures their similarity to the real question.
Local approximation:
```
answer_relevancy = 0.6 · coverage(question terms in answer) + 0.4 · cosine_LSA(question, answer)
```
Non-committal answers ("I don't know") score 0.

### Context precision (with reference)
Each retrieved chunk gets a usefulness flag *v_i* = 1 if it supports at least one statement of the
reference answer. Then, exactly as in RAGAS:
```
context_precision = Σ_k (precision@k · v_k) / Σ_k v_k
```
It rewards rankings that put useful chunks first — `[useful, junk, junk]` scores 1.0 while
`[junk, junk, useful]` scores 0.33.

### Context recall (with reference)
```
context_recall = (# reference statements supported by the retrieved context) / (# reference statements)
```
The single best "did retrieval give the generator what it needed?" number. Note it can be low
even when Hit@k = 1: the right *document* was found but not the right *chunk* of it.

### Answer correctness (with reference)
RAGAS blends factual overlap (statement-level F1) with semantic similarity, 0.75 / 0.25:
```
answer_correctness = 0.75 · token_F1(A, R) + 0.25 · cosine_LSA(A, R)
```
`token_F1` is SQuAD-style F1 over stemmed content tokens.

### RAGAS score
Mean of the four core metrics: faithfulness, answer relevancy, context precision, context recall.

---

## 3. How do we know the metrics work? (meta-evaluation)

`evaluator.validate_metrics()` re-scores a run after deliberately breaking it:

| Corruption | Metric that **must** drop | Result in this project |
|---|---|---|
| Append a fabricated sentence to every answer | faithfulness | 1.00 → 0.59 |
| Replace each answer with another question's answer | answer relevancy, correctness | 0.74 → 0.03, 0.68 → 0.01 |
| Give each question another question's contexts | context precision, context recall | 0.89 → 0.01, 0.99 → 0.02 |

Metrics that should *not* react (e.g. context recall when only the answer changes) stay flat,
showing the metrics are measuring separate things. This check runs in the unit tests too.

---

## 4. Known limitations of the local judge
* It is lexical-first, so a **correct paraphrase** with no shared words can be marked
  unsupported (under-estimates faithfulness for abstractive LLM answers).
* A statement that copies words from the context but **changes their meaning** (e.g. negation)
  can be marked supported. An LLM judge handles both cases better — use `python -m ragevals ragas`
  to cross-check when you switch to an LLM generator.
