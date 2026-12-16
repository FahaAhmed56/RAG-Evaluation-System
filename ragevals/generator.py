"""Answer generators.

* ``ExtractiveGenerator`` (default, offline, deterministic): selects the context sentences
  that best answer the question. Fast, free, reproducible — ideal for benchmarking retrieval.
* ``LLMGenerator``: any OpenAI-compatible chat endpoint (OpenAI, Groq, Together, or a local
  Ollama server at http://localhost:11434/v1). Configure with env vars:
  ``RAG_LLM_BASE_URL``, ``RAG_LLM_API_KEY``, ``RAG_LLM_MODEL``.
"""
from __future__ import annotations

import os
import re

import numpy as np

from .embeddings import TfidfEncoder
from .retrievers import RetrievedChunk
from .text import content_tokens, split_sentences

PROMPT = """Answer the question using ONLY the context below. If the context does not contain
the answer, say "I don't know". Answer in one to three sentences.

Context:
{context}

Question: {question}
Answer:"""


# Expected-answer-type lexicon: a classic QA trick. "How long ..." expects a duration, so a
# sentence containing a time unit is a better answer candidate even if it shares no words.
_NUM = r"(\d[\d.,]*|one|two|three|four|five|six|seven|eight|nine|ten|eleven|fifteen|twenty|thirty|fifty|hundred)"
ANSWER_TYPES = [
    (re.compile(r"^\s*how long|\bduration\b|\btimeout\b", re.I),
     re.compile(_NUM + r"[\s-]*(milliseconds?|seconds?|minutes?|hours?|days?|weeks?|months?|years?)\b", re.I)),
    (re.compile(r"^\s*how (big|large)|\bsize\b|maximum size", re.I),
     re.compile(_NUM + r"[\s-]*(bytes?|kilobytes?|megabytes?|gigabytes?|terabytes?|[kmgt]b|tokens?)\b", re.I)),
    (re.compile(r"^\s*how (many|much)|what percent|\bdiscount\b", re.I),
     re.compile(r"\b" + _NUM + r"\b|percent|%", re.I)),
    (re.compile(r"^\s*how durable", re.I), re.compile(r"\d+(\.\d+)?\s*percent|nines", re.I)),
]


def expected_type_bonus(question: str, sentence: str) -> float:
    for q_re, a_re in ANSWER_TYPES:
        if q_re.search(question):
            return 0.4 if a_re.search(sentence) else 0.0
    return 0.0


class ExtractiveGenerator:
    name = "extractive"

    def __init__(self, corpus_texts: list[str], max_sentences: int = 2, consensus_weight: float = 0.15,
                 use_answer_type: bool = True):
        self.enc = TfidfEncoder().fit(corpus_texts)
        self.max_sentences = max_sentences
        self.consensus_weight = consensus_weight
        self.use_answer_type = use_answer_type

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> str:
        # document consensus: if most retrieved chunks come from one document, the retriever is
        # "voting" for it, so its sentences get a prior boost
        doc_share = {}
        for rc in contexts:
            doc_share[rc.chunk.doc_id] = doc_share.get(rc.chunk.doc_id, 0) + 1 / len(contexts)
        cands = []
        for rc in contexts:
            for s in split_sentences(rc.chunk.text):
                cands.append((s, rc.rank, doc_share[rc.chunk.doc_id]))
        if not cands:
            return "I don't know."
        q = set(content_tokens(question))
        sims = self.enc.encode([c[0] for c in cands]) @ self.enc.encode([question])[0]
        scored = []
        for (s, rank, share), sim in zip(cands, sims):
            cov = len(q & set(content_tokens(s))) / max(len(q), 1)
            bonus = expected_type_bonus(question, s) if self.use_answer_type else 0.0
            score = 0.55 * cov + 0.45 * float(sim) + 0.03 / rank + self.consensus_weight * share + bonus
            scored.append((score, s))
        scored.sort(key=lambda x: -x[0])
        best_score, best = scored[0]
        if best_score < 0.15:
            return "I don't know."
        picked, seen = [best], set(content_tokens(best))
        for sc, s in scored[1:]:
            if len(picked) >= self.max_sentences or sc < 0.75 * best_score:
                break
            new = set(content_tokens(s)) - seen
            if s not in picked and len(new) >= 3:
                picked.append(s)
                seen |= new
        return " ".join(picked)


class LLMGenerator:
    name = "llm"

    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None,
                 temperature: float = 0.0, timeout: int = 60):
        self.base_url = (base_url or os.getenv("RAG_LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("RAG_LLM_API_KEY") or os.getenv("OPENAI_API_KEY", "")
        self.model = model or os.getenv("RAG_LLM_MODEL", "gpt-4o-mini")
        self.temperature, self.timeout = temperature, timeout

    def generate(self, question: str, contexts: list[RetrievedChunk]) -> str:
        import requests
        ctx = "\n\n".join(f"[{rc.rank}] {rc.chunk.text}" for rc in contexts)
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"} if self.api_key else {},
            json={"model": self.model, "temperature": self.temperature,
                  "messages": [{"role": "user", "content": PROMPT.format(context=ctx, question=question)}]},
            timeout=self.timeout,
        )
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


def build_generator(name: str, corpus_texts: list[str]):
    if name == "extractive":
        return ExtractiveGenerator(corpus_texts)
    if name == "llm":
        return LLMGenerator()
    raise ValueError(f"unknown generator '{name}' (use 'extractive' or 'llm')")
