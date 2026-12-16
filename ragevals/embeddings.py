"""Vector encoders used for dense retrieval and for the semantic parts of the metrics.

* ``LSAEncoder`` (default, offline): TF-IDF -> truncated SVD (Latent Semantic Analysis).
  It learns word co-occurrence "topics" from the corpus, so it can match related words
  that never appear together in the query and passage. It is a classic, CPU-only
  stand-in for neural embeddings.
* ``SentenceTransformerEncoder`` (optional): any sentence-transformers model, e.g.
  ``all-MiniLM-L6-v2``. Used automatically if the package and model are available.
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import content_tokens


def _analyzer(text: str) -> list[str]:
    toks = content_tokens(text)
    return toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]


def _l2(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


class TfidfEncoder:
    name = "tfidf"

    def __init__(self):
        self.vec = TfidfVectorizer(analyzer=_analyzer, sublinear_tf=True, min_df=1)

    def fit(self, texts: list[str]) -> "TfidfEncoder":
        self.vec.fit(texts)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        return _l2(self.vec.transform(texts).toarray())


class LSAEncoder:
    name = "lsa"

    def __init__(self, n_components: int = 64, seed: int = 42):
        self.n_components = n_components
        self.seed = seed
        self.tfidf = TfidfEncoder()
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: list[str]) -> "LSAEncoder":
        self.tfidf.fit(texts)
        m = self.tfidf.vec.transform(texts)
        k = max(2, min(self.n_components, m.shape[0] - 1, m.shape[1] - 1))
        self.svd = TruncatedSVD(n_components=k, random_state=self.seed).fit(m)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        assert self.svd is not None, "call fit() first"
        return _l2(self.svd.transform(self.tfidf.vec.transform(texts)))


class SentenceTransformerEncoder:
    name = "sbert"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(model_name)

    def fit(self, texts: list[str]) -> "SentenceTransformerEncoder":
        return self  # pre-trained, nothing to fit

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.asarray(self.model.encode(texts, normalize_embeddings=True))


def sbert_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
        return True
    except Exception:
        return False


def cosine_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.clip(a @ b.T, -1.0, 1.0)
