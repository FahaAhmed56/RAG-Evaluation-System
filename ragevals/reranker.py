"""A learned second-stage reranker.

A small neural network (scikit-learn MLP) scores (query, chunk) pairs from nine
interpretable features. It is trained on *synthetic* queries generated from the corpus
(no evaluation questions are used), which is the standard way to adapt a retriever to a
new domain without labelled data. The eval set stays a clean, held-out test.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .data import Chunk, ROOT
from .retrievers import BaseRetriever, BM25Retriever, HybridRetriever, LSARetriever, RetrievedChunk, TfidfRetriever
from .text import STOPWORDS, content_tokens, split_sentences, tokenize

MODEL_PATH = ROOT / "models" / "reranker.joblib"
FEATURES = ["bm25_norm", "tfidf_cos", "lsa_cos", "query_coverage", "bigram_coverage",
            "title_overlap", "inv_base_rank", "log_len", "best_sentence_coverage"]


class FeatureExtractor:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.idx = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.bm25 = BM25Retriever(chunks)
        self.tfidf = TfidfRetriever(chunks)
        self.lsa = LSARetriever(chunks)
        self.tok = [set(content_tokens(c.text)) for c in chunks]
        self.title_tok = [set(content_tokens(c.title)) for c in chunks]
        self.sent_tok = [[set(content_tokens(s)) for s in split_sentences(c.text)] for c in chunks]
        self.bigrams = [set(zip(t, t[1:])) for t in (content_tokens(c.text) for c in chunks)]

    def features(self, query: str, candidates: list[RetrievedChunk]) -> np.ndarray:
        q = content_tokens(query)
        qset, qbi = set(q), set(zip(q, q[1:]))
        bm = self.bm25.score_all(query)
        tf = self.tfidf.score_all(query)
        ls = self.lsa.score_all(query)
        ids = [self.idx[c.chunk.chunk_id] for c in candidates]
        bmax = max(float(bm[ids].max()), 1e-9) if ids else 1.0
        rows = []
        for cand, i in zip(candidates, ids):
            cov = len(qset & self.tok[i]) / max(len(qset), 1)
            bic = len(qbi & self.bigrams[i]) / max(len(qbi), 1) if qbi else 0.0
            tov = len(qset & self.title_tok[i]) / max(len(qset), 1)
            best = max((len(qset & s) / max(len(qset), 1) for s in self.sent_tok[i]), default=0.0)
            rows.append([bm[i] / bmax, tf[i], ls[i], cov, bic, tov, 1.0 / cand.rank,
                         math.log1p(len(tokenize(cand.chunk.text))), best])
        return np.asarray(rows, dtype=float)


class RerankRetriever(BaseRetriever):
    def __init__(self, base: BaseRetriever, model_bundle: dict, candidates: int = 20):
        super().__init__(base.chunks)
        self.base = base
        self.model = model_bundle["model"]
        self.scaler = model_bundle["scaler"]
        self.n_candidates = candidates
        self.fx = FeatureExtractor(base.chunks)
        self.name = f"{base.name}_rerank"

    def retrieve(self, query: str, k: int = 5) -> list[RetrievedChunk]:
        cands = self.base.retrieve(query, self.n_candidates)
        x = self.scaler.transform(self.fx.features(query, cands))
        p = self.model.predict_proba(x)[:, 1]
        order = np.argsort(-p, kind="stable")[:k]
        return [RetrievedChunk(cands[i].chunk, float(p[i]), r + 1) for r, i in enumerate(order)]

    def score_all(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        pos = {c.chunk_id: i for i, c in enumerate(self.chunks)}
        for rc in self.retrieve(query, self.n_candidates):
            scores[pos[rc.chunk.chunk_id]] = rc.score
        return scores


# --------------------------------------------------------------------------- training
SYNONYMS = {
    "fast": "quick", "faster": "quicker", "smaller": "tinier", "small": "tiny", "large": "big",
    "remove": "delete", "removes": "deletes", "create": "make", "creates": "makes",
    "cost": "price", "low-cost": "cheap", "data": "information", "server": "machine",
    "servers": "machines", "maximum": "max", "error": "failure", "errors": "failures",
    "store": "save", "stores": "saves", "automatically": "automatic", "release": "rollout",
    "discounts": "savings", "measures": "tracks", "users": "people", "application": "app",
}


QUESTION_STARTS = ["how do i", "what is", "why does", "which", "how can i", "what happens when", "", ""]


def synthetic_queries(chunks: list[Chunk], per_sentence: int = 2, seed: int = 7) -> list[dict]:
    """Turn corpus sentences into noisy, question-shaped queries.

    Noise makes the task realistic: heavy word dropout (users mention few terms), synonym
    swaps (users use other words), distractor words borrowed from another chunk, and a
    question opener. Without it the task is trivially easy (val AUC ~1.0) and teaches nothing.
    """
    rng = random.Random(seed)
    vocab_by_chunk = [[w for w in (x.strip(".-/") for x in tokenize(c.text)) if w and w not in STOPWORDS]
                      for c in chunks]
    out = []
    for c in chunks:
        for sent in split_sentences(c.text):
            words = [w.strip(".-/") for w in tokenize(sent)]
            words = [w for w in words if w and w not in STOPWORDS]
            if len(words) < 4:
                continue
            for _ in range(per_sentence):
                keep = [w for w in words if rng.random() < rng.uniform(0.2, 0.5)] or [rng.choice(words)]
                keep = [SYNONYMS.get(w, w) if rng.random() < 0.5 else w for w in keep]
                noise = rng.choice(vocab_by_chunk)
                if noise and rng.random() < 0.6:
                    keep.insert(rng.randrange(len(keep) + 1), rng.choice(noise))
                if rng.random() < 0.4:
                    rng.shuffle(keep)
                q = (rng.choice(QUESTION_STARTS) + " " + " ".join(keep[:8])).strip()
                out.append({"query": q, "doc_id": c.doc_id, "sentence": sent})
    return out


def build_training_data(chunks: list[Chunk], candidates: int = 20, seed: int = 7):
    base = HybridRetriever(chunks)
    fx = FeatureExtractor(chunks)
    queries = synthetic_queries(chunks, seed=seed)
    X, y, groups, qids = [], [], [], []
    for qi, q in enumerate(queries):
        cands = base.retrieve(q["query"], candidates)
        labels = [int(rc.chunk.doc_id == q["doc_id"] and q["sentence"] in rc.chunk.text) for rc in cands]
        if not any(labels):  # first stage missed: inject the true chunk so the model sees a positive
            true = next(ch for ch in chunks if ch.doc_id == q["doc_id"] and q["sentence"] in ch.text)
            cands[-1] = RetrievedChunk(true, 0.0, candidates)
            labels[-1] = 1
        X.append(fx.features(q["query"], cands))
        y.extend(labels)
        groups.extend([q["doc_id"]] * len(cands))
        qids.extend([qi] * len(cands))
    return np.vstack(X), np.array(y), np.array(groups), np.array(qids)


def _group_mrr(scores: np.ndarray, y: np.ndarray, qids: np.ndarray) -> float:
    rr = []
    for q in np.unique(qids):
        m = qids == q
        order = np.argsort(-scores[m])
        hits = np.where(y[m][order] == 1)[0]
        rr.append(1.0 / (hits[0] + 1) if len(hits) else 0.0)
    return float(np.mean(rr))


def train_reranker(chunks: list[Chunk], epochs: int = 60, seed: int = 7, save: bool = True) -> dict:
    """Train the MLP reranker with a document-grouped validation split; returns history + metrics."""
    X, y, groups, qids = build_training_data(chunks, seed=seed)
    docs = sorted(set(groups))
    rng = random.Random(seed)
    val_docs = set(rng.sample(docs, max(1, int(0.2 * len(docs)))))  # unseen documents
    vmask = np.array([g in val_docs for g in groups])
    scaler = StandardScaler().fit(X[~vmask])
    Xtr, Xva = scaler.transform(X[~vmask]), scaler.transform(X[vmask])
    ytr, yva = y[~vmask], y[vmask]

    model = MLPClassifier(hidden_layer_sizes=(32, 16), learning_rate_init=3e-3, alpha=1e-3,
                          random_state=seed)
    hist = {"epoch": [], "train_loss": [], "val_loss": [], "train_auc": [], "val_auc": [], "val_mrr": []}
    best, best_state = -1.0, None
    nprng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        perm = nprng.permutation(len(Xtr))
        for s in range(0, len(perm), 256):
            b = perm[s:s + 256]
            model.partial_fit(Xtr[b], ytr[b], classes=[0, 1])
        ptr, pva = model.predict_proba(Xtr)[:, 1], model.predict_proba(Xva)[:, 1]
        hist["epoch"].append(ep)
        hist["train_loss"].append(log_loss(ytr, ptr, labels=[0, 1]))
        hist["val_loss"].append(log_loss(yva, pva, labels=[0, 1]))
        hist["train_auc"].append(roc_auc_score(ytr, ptr))
        hist["val_auc"].append(roc_auc_score(yva, pva))
        hist["val_mrr"].append(_group_mrr(pva, yva, qids[vmask]))
        if hist["val_mrr"][-1] > best:
            best, best_state = hist["val_mrr"][-1], _clone(model)  # keep best epoch (early stopping)

    model = best_state or model
    # baseline: the first-stage ranking alone (inverse base rank feature)
    base_mrr = _group_mrr(X[vmask][:, FEATURES.index("inv_base_rank")], yva, qids[vmask])
    pva = model.predict_proba(Xva)[:, 1]
    importance = _permutation_importance(model, Xva, yva, qids[vmask], seed)
    summary = {
        "n_pairs": int(len(y)), "n_queries": int(len(np.unique(qids))), "positive_rate": float(y.mean()),
        "train_pairs": int(len(ytr)), "val_pairs": int(len(yva)), "val_docs": sorted(val_docs),
        "best_epoch": int(np.argmax(hist["val_mrr"]) + 1), "val_auc": float(roc_auc_score(yva, pva)),
        "val_mrr_reranked": float(_group_mrr(pva, yva, qids[vmask])), "val_mrr_first_stage": base_mrr,
        "feature_importance": importance,
    }
    bundle = {"model": model, "scaler": scaler, "features": FEATURES, "summary": summary,
              "history": hist, "val": {"y": yva.tolist(), "p": pva.tolist()}}
    if save:
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, MODEL_PATH)
        with open(MODEL_PATH.with_suffix(".json"), "w") as f:
            json.dump({"summary": summary, "history": hist}, f, indent=2)
    return bundle


def _clone(model: MLPClassifier) -> MLPClassifier:
    import copy
    return copy.deepcopy(model)


def _permutation_importance(model, X, y, qids, seed) -> dict:
    rng = np.random.default_rng(seed)
    base = _group_mrr(model.predict_proba(X)[:, 1], y, qids)
    out = {}
    for j, name in enumerate(FEATURES):
        Xp = X.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        out[name] = round(base - _group_mrr(model.predict_proba(Xp)[:, 1], y, qids), 4)
    return out


def reranker_exists() -> bool:
    return MODEL_PATH.exists()


def load_reranker() -> dict:
    """Load the trained reranker; retrain (~10 s) if missing or saved by an incompatible sklearn."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception as e:  # e.g. pickle from a different scikit-learn version
            print(f"[reranker] could not load saved model ({e.__class__.__name__}); retraining ...")
    from .data import chunk_documents, load_corpus
    return train_reranker(chunk_documents(load_corpus(), "sentence", 2, 1))
