"""Text utilities: tokenization, a light stemmer, stopwords and sentence splitting.

Kept dependency-free on purpose so the whole system runs offline.
"""
from __future__ import annotations

import re
from functools import lru_cache

STOPWORDS = frozenset(
    """a an and are as at be been being but by can could did do does doing for from had has have
    having he her here hers him his how i if in into is it its itself just me more most my no nor
    not of off on once only or other our ours out over own same she should so some such than that
    the their theirs them then there these they this those through to too under until up very was
    we were what when where which while who whom why will with would you your yours also about
    after again against all any because before below between both during each few further
    i'm it's let's us use used using via vs per one two may might must shall""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9\-\./]*[a-z0-9]|[a-z0-9]")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")

# A tiny, transparent suffix stripper (Porter-lite). Good enough to make
# "deployments" match "deployment" and "scaling" match "scale".
_SUFFIXES = ("ization", "ational", "fulness", "iveness", "ations", "ation", "ments", "ment",
             "ingly", "edly", "ness", "ings", "ing", "ies", "ied", "ers", "er", "ed", "es", "ly", "s")


@lru_cache(maxsize=50_000)
def stem(word: str) -> str:
    if len(word) <= 4 or any(c.isdigit() for c in word):
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3:
            base = word[: -len(suf)]
            if suf in ("ies", "ied"):
                base += "y"
            return base
    return word


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens, keeping things like 's3', 'allkeys-lru', '.github/workflows'."""
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str, do_stem: bool = True) -> list[str]:
    """Tokens with stopwords removed (optionally stemmed). Used by BM25 and the metrics."""
    toks = [t.strip(".-/") for t in tokenize(text)]
    toks = [t for t in toks if t and t not in STOPWORDS]
    return [stem(t) for t in toks] if do_stem else toks


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_RE.split(text.strip()) if p.strip()]
    return parts


_CLAUSE_RE = re.compile(r";\s+|,\s+(?:while|whereas|but)\s+|\s+while\s+|\s+whereas\s+")


def split_claims(text: str) -> list[str]:
    """Break an answer into atomic-ish claims: sentences, then contrastive clauses.

    RAGAS uses an LLM for this step; we approximate it with sentence + clause splitting,
    which works well for the short factual answers in technical QA.
    """
    claims: list[str] = []
    for sent in split_sentences(text):
        for c in _CLAUSE_RE.split(sent):
            c = c.strip(" ,.;")
            if len(content_tokens(c)) >= 2:
                claims.append(c)
    return claims or ([text.strip()] if text.strip() else [])
