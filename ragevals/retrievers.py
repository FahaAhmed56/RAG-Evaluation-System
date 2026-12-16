"""First-stage retrievers: BM25 (sparse), TF-IDF, LSA dense, optional SBERT dense, and hybrid RRF.

Every retriever exposes ``retrieve(query, k) -> list[RetrievedChunk]`` and ``score_all(query)``.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from .data import Chunk
from .embeddings import LSAEncoder, TfidfEncoder, SentenceTransformerEncoder, sbert_available
from .text import content_tokens


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float
    rank: int

    def to_dict(self) -> dict:
        return {"rank": self.rank, "score": round(float(self.score), 4), **self.chunk.to_dict()}


class BaseRetriever:
    name = "base"

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks

    def score_all(self, query: str) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        scores = self.score_all(query)
        order = np.argsort(-scores, kind="stable")[:k]
        return [RetrievedChunk(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(order)]


class BM25Retriever(BaseRetriever):
    """Okapi BM25 implemented from scratch (k1 = term-frequency saturation, b = length norm)."""
    name = "bm25"

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        super().__init__(chunks)
        self.k1, self.b = k1, b
        self.docs = [content_tokens(f"{c.title} {c.text}") for c in chunks]
        self.tf = [Counter(d) for d in self.docs]
        self.len = np.array([len(d) for d in self.docs], dtype=float)
        self.avgdl = float(self.len.mean()) if len(self.len) else 0.0
        df = Counter(t for d in self.docs for t in set(d))
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def score_all(self, query: str) -> np.ndarray:
        q = content_tokens(query)
        scores = np.zeros(len(self.docs))
        for i, tf in enumerate(self.tf):
            norm = self.k1 * (1 - self.b + self.b * self.len[i] / (self.avgdl or 1))
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            scores[i] = s
        return scores


class _VectorRetriever(BaseRetriever):
    encoder_cls = TfidfEncoder

    def __init__(self, chunks: list[Chunk], encoder=None):
        super().__init__(chunks)
        texts = [f"{c.title}. {c.text}" for c in chunks]
        self.encoder = encoder or self.encoder_cls().fit(texts)
        self.matrix = self.encoder.encode(texts)

    def score_all(self, query: str) -> np.ndarray:
        return self.matrix @ self.encoder.encode([query])[0]


class TfidfRetriever(_VectorRetriever):
    name = "tfidf"
    encoder_cls = TfidfEncoder


class LSARetriever(_VectorRetriever):
    """Dense retrieval in an LSA embedding space (offline stand-in for neural embeddings)."""
    name = "dense_lsa"
    encoder_cls = LSAEncoder


class SBERTRetriever(_VectorRetriever):
    name = "dense_sbert"
    encoder_cls = SentenceTransformerEncoder


class HybridRetriever(BaseRetriever):
    """Reciprocal Rank Fusion: score = sum_i 1 / (rrf_k + rank_i) over component retrievers."""
    name = "hybrid"

    def __init__(self, chunks: list[Chunk], components: list[BaseRetriever] | None = None, rrf_k: int = 60):
        super().__init__(chunks)
        self.components = components or [BM25Retriever(chunks), LSARetriever(chunks)]
        self.rrf_k = rrf_k

    def score_all(self, query: str) -> np.ndarray:
        fused = np.zeros(len(self.chunks))
        for comp in self.components:
            order = np.argsort(-comp.score_all(query), kind="stable")
            ranks = np.empty_like(order)
            ranks[order] = np.arange(1, len(order) + 1)
            fused += 1.0 / (self.rrf_k + ranks)
        return fused


RETRIEVERS = {
    "bm25": BM25Retriever,
    "tfidf": TfidfRetriever,
    "dense_lsa": LSARetriever,
    "hybrid": HybridRetriever,
}
if sbert_available():  # only offered when installed
    RETRIEVERS["dense_sbert"] = SBERTRetriever


def build_retriever(name: str, chunks: list[Chunk], **kwargs) -> BaseRetriever:
    if name == "hybrid_rerank":
        from .reranker import RerankRetriever, load_reranker
        return RerankRetriever(HybridRetriever(chunks), load_reranker(), **kwargs)
    if name == "bm25_rerank":
        from .reranker import RerankRetriever, load_reranker
        return RerankRetriever(BM25Retriever(chunks), load_reranker(), **kwargs)
    if name not in RETRIEVERS:
        raise ValueError(f"unknown retriever '{name}'. Options: {available_retrievers()}")
    return RETRIEVERS[name](chunks, **kwargs)


def available_retrievers() -> list[str]:
    from .reranker import reranker_exists
    names = list(RETRIEVERS)
    if reranker_exists():
        names += ["bm25_rerank", "hybrid_rerank"]
    return names
