# RAG Evaluation Report

_Generated 2026-12-16 23:41 · 54 documents · 62 standard + 30 hard questions_

## Key findings

- **Overall quality.** Best configuration is tfidf (k=5). Combined RAGAS score 0.747. On the standard set it reaches Hit@5 100.0%, context recall 99.2% and answer correctness 68.5%.
- **Large drop on paraphrased questions.** Hit@5 falls from 100.0% (standard) to 63.3% (hard, paraphrased) — a 36.7% gap. Context recall falls from 99.2% to 50.0%. Retrieval depends heavily on the user reusing the documents' own words; real users often don't.
- **Sparse vs dense retrieval.** Hard-set MRR — bm25: 0.567, tfidf: 0.583, dense_lsa: 0.494, hybrid: 0.511. tfidf ranks best. The offline LSA 'dense' encoder does not beat keyword search here: with only 54 documents it cannot learn real synonyms, which is exactly what a pre-trained neural embedding model provides.
- **Learned reranker gives mixed results.** On synthetic validation queries from unseen documents the MLP reranker lifts MRR 0.923 → 0.969. On the real questions: bm25: hard Hit@5 0.67→0.67, hard MRR 0.567→0.547, standard MRR 1.000→0.968; hybrid: hard Hit@5 0.60→0.70, hard MRR 0.511→0.556, standard MRR 1.000→0.976. On easy questions it sometimes demotes an already-correct first result. Its top feature is best_sentence_coverage — it learned word-overlap cues from keyword-style synthetic queries, which only partly transfer to how people actually phrase questions.
- **Chunking matters.** On the hard set the best chunking was whole doc (RAGAS 0.708, ~81 tokens) and the worst was 1 sent / 0 overlap (0.492, ~17 tokens).
- **Weakest question type: paraphrase.** Answer correctness for 'paraphrase' questions is 56.2% (n=10), versus 68.5% overall. When the question shares few words with the document, both retrieval and the extractive answer selector latch onto sentences with overlapping words instead of the one that answers it.
- **The metrics themselves were validated.** Injecting a fabricated sentence dropped faithfulness 1.00 → 0.59; swapping in another question's answer dropped answer relevancy 0.74 → 0.03; swapping contexts dropped context recall 0.99 → 0.02. Each metric reacts to the failure it is meant to catch.
- **Faithfulness is high by design.** Faithfulness is 100.0% because the default generator is extractive: it copies sentences from the context, so it cannot hallucinate. Switch to the LLM generator (see README) to measure a real model's hallucination rate.

## Results — standard set (k=5)

| Retriever | Hit@5 | MRR | nDCG@5 | Ctx prec | Ctx recall | Faithful | Ans relev | Ans correct | RAGAS |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 1.000 | 1.000 | 0.986 | 0.890 | 0.976 | 1.000 | 0.736 | 0.679 | 0.900 |
| **tfidf** | 1.000 | 0.992 | 0.980 | 0.887 | 0.992 | 1.000 | 0.740 | 0.685 | 0.905 |
| dense_lsa | 1.000 | 1.000 | 0.988 | 0.862 | 0.992 | 1.000 | 0.728 | 0.686 | 0.895 |
| hybrid | 1.000 | 1.000 | 0.991 | 0.894 | 0.992 | 1.000 | 0.735 | 0.690 | 0.905 |
| bm25_rerank | 1.000 | 0.968 | 0.962 | 0.885 | 0.952 | 1.000 | 0.738 | 0.657 | 0.894 |
| hybrid_rerank | 1.000 | 0.976 | 0.968 | 0.870 | 0.952 | 1.000 | 0.738 | 0.657 | 0.890 |

## Results — hard set (k=5)

| Retriever | Hit@5 | MRR | nDCG@5 | Ctx prec | Ctx recall | Faithful | Ans relev | Ans correct | RAGAS |
|---|---|---|---|---|---|---|---|---|---|
| bm25 | 0.667 | 0.567 | 0.592 | 0.376 | 0.500 | 1.000 | 0.453 | 0.302 | 0.582 |
| **tfidf** | 0.633 | 0.583 | 0.596 | 0.398 | 0.500 | 1.000 | 0.456 | 0.297 | 0.589 |
| dense_lsa | 0.567 | 0.494 | 0.513 | 0.344 | 0.433 | 1.000 | 0.454 | 0.246 | 0.558 |
| hybrid | 0.600 | 0.511 | 0.534 | 0.351 | 0.500 | 1.000 | 0.456 | 0.281 | 0.577 |
| bm25_rerank | 0.667 | 0.547 | 0.577 | 0.368 | 0.483 | 1.000 | 0.447 | 0.285 | 0.575 |
| hybrid_rerank | 0.700 | 0.556 | 0.586 | 0.368 | 0.483 | 1.000 | 0.449 | 0.293 | 0.575 |

![retrievers](figures/retriever_comparison.png)
![ragas](figures/ragas_metrics.png)

## Chunking sweep (hard set)

| Chunking | Avg tokens | Hit@5 | Ctx recall | Ans correct | RAGAS |
|---|---|---|---|---|---|
| 1 sent / 0 overlap | 17.4 | 0.667 | 0.267 | 0.303 | 0.492 |
| 2 sent / 1 overlap | 35.3 | 0.633 | 0.500 | 0.297 | 0.589 |
| 3 sent / 1 overlap | 47.6 | 0.733 | 0.550 | 0.285 | 0.625 |
| 4 sent / 2 overlap | 63.8 | 0.667 | 0.600 | 0.273 | 0.652 |
| 40 words / 10 overlap | 35.2 | 0.800 | 0.550 | 0.299 | 0.611 |
| 80 words / 20 overlap | 59.7 | 0.767 | 0.683 | 0.290 | 0.676 |
| whole doc | 81.0 | 0.767 | 0.750 | 0.296 | 0.708 |

## Recommendations

1. **[P1] Add a pre-trained neural embedding model and use hybrid search** — Paraphrased questions lose 36.7% Hit@5. _How:_ pip install sentence-transformers; the 'dense_sbert' retriever is detected automatically. Fuse it with BM25 via the existing hybrid RRF retriever.
2. **[P1] Add query rewriting / expansion** — Users describe symptoms ('restarts in a loop') rather than names ('startup probe'). _How:_ Before retrieval, have an LLM rewrite the question into 2–3 keyword-rich variants (multi-query or HyDE) and fuse the results.
3. **[P2] Retrain the reranker on question-shaped data** — It is trained on keyword fragments, so it over-weights word overlap. _How:_ Generate natural-language questions per chunk with an LLM, or use a pre-trained cross-encoder (e.g. ms-marco-MiniLM-L-6-v2) instead of the feature MLP.
4. **[P2] Use the 'whole doc' chunking setting** — Highest RAGAS score on the hard set (0.708). Caveat: documents here are short (~80 tokens), so larger chunks win; on long documents re-run the sweep. _How:_ chunk_strategy=document, chunk_size=1, chunk_overlap=0.
5. **[P2] Use an LLM generator for synthesis** — Answer correctness is 68.5%; extractive answers can't combine facts. _How:_ Set RAG_LLM_BASE_URL / RAG_LLM_MODEL and run with --generator llm; keep watching faithfulness, which will no longer be 100% by construction.
6. **[P3] Grow the evaluation set and add it to CI** — 92 questions give wide confidence intervals (±~10 points). _How:_ Log real user questions, label gold documents, aim for 200+ items. The included GitHub Action fails the build if quality drops below thresholds.
7. **[P3] Cross-check with LLM-judged RAGAS** — Local metrics are lexical/semantic approximations of the LLM judge. _How:_ pip install ragas langchain-openai, set OPENAI_API_KEY, run `python -m ragevals ragas`.

## Worst questions

| Set | Q | Question | Gold | Retrieved | Hit@5 |
|---|---|---|---|---|---|
| hard | H15 | Is it safe to send the same update call twice if the network timed out? | D21 | D17, D47, D03, D06 | 0 |
| hard | H22 | The bot confidently states things that are not in any of our documents. What is this called? | D31 | D06, D07, D26, D30 | 0 |
| hard | H26 | After an outage, how should we write up what happened without pointing fingers? | D50 | D23, D31, D18, D40 | 0 |
| hard | H05 | What's the cheapest way to get compute if my batch jobs can tolerate being killed? | D07 | D46, D21, D12, D04 | 0 |
| hard | H10 | How do I get a Slack message when CPU stays too high? | D14 | D05, D21, D30, D20 | 0 |
| hard | H04 | Where should I put old backups I almost never read, to pay as little as possible? | D06 | D41, D21, D50 | 0 |
| hard | H20 | Users search for 'car' but my docs say 'automobile' and nothing is found. Why? | D26, D27 | D09, D33, D15, D22 | 0 |
| hard | H12 | My lookup on a column is slow even though the table is not huge. What should I check? | D17 | D20, D40, D48, D10 | 0 |
