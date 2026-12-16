"""RAGAS-style metrics implemented locally (no LLM, no API key, deterministic).

RAGAS (Es et al., 2023) defines four core metrics and uses an LLM as the judge for each
step. Here every LLM step is replaced by a transparent lexical + semantic judge:

| RAGAS step                         | Local replacement                                       |
|-----------------------------------|---------------------------------------------------------|
| split answer into statements       | sentence + clause splitting (``split_claims``)          |
| "can this statement be inferred?"  | ``SupportJudge.support``: token recall + TF-IDF cosine  |
| generate questions from the answer | question-term coverage + LSA cosine(question, answer)   |
| "was this context useful?"         | does the chunk support any reference statement?         |

The definitions (what is counted, how it is averaged) follow RAGAS exactly, so scores are
comparable in spirit. For LLM-judged scores, use ``ragas_adapter.py`` with an API key.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from ..embeddings import LSAEncoder, TfidfEncoder
from ..text import content_tokens, split_claims, split_sentences

SUPPORT_THRESHOLD = 0.5
_IDK = re.compile(r"\b(i don't know|i do not know|not (?:mentioned|provided) in the context|cannot answer)\b", re.I)


@dataclass
class ClaimVerdict:
    claim: str
    score: float
    supported: bool
    evidence: str

    def to_dict(self):
        return {"claim": self.claim, "score": round(self.score, 3), "supported": self.supported,
                "evidence": self.evidence}


class SupportJudge:
    """Decides whether a statement is supported by a piece of context."""

    def __init__(self, corpus_texts: list[str], threshold: float = SUPPORT_THRESHOLD):
        self.tfidf = TfidfEncoder().fit(corpus_texts)
        self.lsa = LSAEncoder().fit(corpus_texts)
        self.threshold = threshold

    def support(self, claim: str, contexts: list[str]) -> ClaimVerdict:
        c_tok = set(content_tokens(claim))
        if not c_tok or not contexts:
            return ClaimVerdict(claim, 0.0, False, "")
        units = [s for ctx in contexts for s in split_sentences(ctx)]
        # also consider adjacent sentence pairs, so a claim spanning two sentences can be supported
        units += [" ".join(p) for ctx in contexts for p in zip(split_sentences(ctx), split_sentences(ctx)[1:])]
        sims = self.tfidf.encode(units) @ self.tfidf.encode([claim])[0]
        best, evidence = 0.0, ""
        for u, sim in zip(units, sims):
            lex = len(c_tok & set(content_tokens(u))) / len(c_tok)
            score = 0.65 * lex + 0.35 * float(sim)
            if score > best:
                best, evidence = score, u
        return ClaimVerdict(claim, best, best >= self.threshold, evidence)

    def semantic_similarity(self, a: str, b: str) -> float:
        v = self.lsa.encode([a, b])
        return float(max(0.0, v[0] @ v[1]))


def faithfulness(answer: str, contexts: list[str], judge: SupportJudge) -> tuple[float, list[ClaimVerdict]]:
    """Fraction of answer statements that can be inferred from the retrieved context."""
    if _IDK.search(answer):
        return 1.0, []  # abstaining makes no unsupported claims (RAGAS treats it the same way)
    verdicts = [judge.support(c, contexts) for c in split_claims(answer)]
    return (float(np.mean([v.supported for v in verdicts])) if verdicts else 0.0), verdicts


def answer_relevancy(question: str, answer: str, judge: SupportJudge) -> float:
    """How directly the answer addresses the question (0 for non-committal answers)."""
    if not answer.strip() or _IDK.search(answer):
        return 0.0
    q = set(content_tokens(question))
    a = set(content_tokens(answer))
    coverage = len(q & a) / max(len(q), 1)
    return float(min(1.0, 0.6 * coverage + 0.4 * judge.semantic_similarity(question, answer)))


def context_relevance_flags(contexts: list[str], reference: str, judge: SupportJudge) -> list[bool]:
    """A retrieved chunk is 'useful' if it supports at least one reference statement."""
    claims = split_claims(reference)
    return [any(judge.support(c, [ctx]).supported for c in claims) for ctx in contexts]


def context_precision(flags: list[bool]) -> float:
    """RAGAS context precision: mean of precision@k over the ranks k that hold a useful chunk."""
    if not any(flags):
        return 0.0
    hits, total = 0, 0.0
    for k, f in enumerate(flags, 1):
        if f:
            hits += 1
            total += hits / k
    return total / sum(flags)


def context_recall(reference: str, contexts: list[str], judge: SupportJudge) -> tuple[float, list[ClaimVerdict]]:
    """Fraction of reference-answer statements that are supported by the retrieved context."""
    verdicts = [judge.support(c, contexts) for c in split_claims(reference)]
    return (float(np.mean([v.supported for v in verdicts])) if verdicts else 0.0), verdicts


def token_f1(pred: str, ref: str) -> float:
    p, r = content_tokens(pred), content_tokens(ref)
    if not p or not r:
        return 0.0
    common = sum(min(p.count(t), r.count(t)) for t in set(p) & set(r))
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def answer_correctness(answer: str, reference: str, judge: SupportJudge) -> float:
    """RAGAS-style blend: 0.75 * factual overlap (token F1) + 0.25 * semantic similarity."""
    if _IDK.search(answer):
        return 0.0
    return float(0.75 * token_f1(answer, reference) + 0.25 * judge.semantic_similarity(answer, reference))
