"""Loading the knowledge base and evaluation set, and chunking documents."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path

from .text import split_sentences, tokenize

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


@dataclass
class Document:
    doc_id: str
    title: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class QAItem:
    qid: str
    question: str
    reference_answer: str
    relevant_doc_ids: list[str]
    type: str = "factoid"
    meta: dict = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(path: str | Path | None = None) -> list[Document]:
    path = Path(path) if path else DATA_DIR / "corpus.jsonl"
    return [Document(**row) for row in _read_jsonl(path)]


def load_eval_set(path: str | Path | None = None) -> list[QAItem]:
    path = Path(path) if path else DATA_DIR / "eval_set.jsonl"
    items = []
    for row in _read_jsonl(path):
        known = {k: row[k] for k in ("qid", "question", "reference_answer", "relevant_doc_ids", "type") if k in row}
        extra = {k: v for k, v in row.items() if k not in known}
        items.append(QAItem(**known, meta=extra))
    return items


def chunk_documents(docs: list[Document], strategy: str = "sentence", size: int = 2, overlap: int = 1) -> list[Chunk]:
    """Split documents into chunks.

    strategy="sentence": windows of `size` sentences sliding by (size - overlap).
    strategy="fixed":    windows of `size` words sliding by (size - overlap).
    strategy="document": one chunk per document (no splitting).
    """
    if strategy not in {"sentence", "fixed", "document"}:
        raise ValueError(f"unknown chunking strategy: {strategy}")
    if strategy != "document" and not (size >= 1 and 0 <= overlap < size):
        raise ValueError("require size >= 1 and 0 <= overlap < size")

    chunks: list[Chunk] = []
    for doc in docs:
        if strategy == "document":
            pieces = [doc.text]
        elif strategy == "sentence":
            units = split_sentences(doc.text)
            pieces = _windows(units, size, overlap, joiner=" ")
        else:
            units = doc.text.split()
            pieces = _windows(units, size, overlap, joiner=" ")
        for i, piece in enumerate(pieces):
            chunks.append(Chunk(f"{doc.doc_id}-C{i:02d}", doc.doc_id, doc.title, piece))
    return chunks


def _windows(units: list[str], size: int, overlap: int, joiner: str) -> list[str]:
    if len(units) <= size:
        return [joiner.join(units)]
    step = size - overlap
    out = []
    for start in range(0, len(units), step):
        window = units[start:start + size]
        out.append(joiner.join(window))
        if start + size >= len(units):
            break
    return out


def corpus_stats(docs: list[Document], chunks: list[Chunk]) -> dict:
    lens = [len(tokenize(c.text)) for c in chunks]
    return {
        "documents": len(docs),
        "chunks": len(chunks),
        "avg_chunk_tokens": round(sum(lens) / max(len(lens), 1), 1),
        "min_chunk_tokens": min(lens) if lens else 0,
        "max_chunk_tokens": max(lens) if lens else 0,
    }
