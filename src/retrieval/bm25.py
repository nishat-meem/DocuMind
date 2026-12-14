"""Keyword search with BM25 (Okapi), kept in memory.

Built from the chunks already in the vector store, so both searches always
see the same chunks. Rebuilding takes milliseconds for a corpus this size.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

from src.retrieval.vector_store import StoredChunk

STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before being but by can could
    did do does doing for from had has have how i if in into is it its may me might more
    most must my no not of on or our shall should so than that the their them then there
    these they this those to up us was we were what when where which while who whom why
    will with would you your""".split()
)

_WORD = re.compile(r"[a-z0-9]+")


def _stem(word: str) -> str:
    """Strip plural endings so 'passwords' matches 'password'."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


class BM25Index:
    def __init__(self, chunks: Sequence[StoredChunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self._term_counts = [Counter(tokenize(c.text)) for c in self.chunks]
        self._lengths = [sum(tc.values()) for tc in self._term_counts]
        self._avg_length = (sum(self._lengths) / len(self._lengths)) if self.chunks else 0.0
        doc_freq: Counter[str] = Counter()
        for tc in self._term_counts:
            doc_freq.update(tc.keys())
        n = len(self.chunks)
        # this idf form never goes negative, even for terms in most chunks
        self._idf = {t: math.log((n - df + 0.5) / (df + 0.5) + 1) for t, df in doc_freq.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def score(self, query: str) -> list[float]:
        """BM25 score of every chunk, in index order."""
        terms = set(tokenize(query))
        scores = []
        for counts, length in zip(self._term_counts, self._lengths):
            total = 0.0
            norm = self.k1 * (1 - self.b + self.b * length / self._avg_length) if self._avg_length else 0.0
            for t in terms:
                tf = counts.get(t, 0)
                if tf:
                    total += self._idf[t] * tf * (self.k1 + 1) / (tf + norm)
            scores.append(total)
        return scores

    def search(self, query: str, top_k: int = 5, filenames: Sequence[str] | None = None) -> list[StoredChunk]:
        """Best-matching chunks; chunks sharing no word with the query are left out."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        allowed = set(filenames) if filenames else None
        scored = [
            (s, c)
            for s, c in zip(self.score(query), self.chunks)
            if s > 0 and (allowed is None or c.filename in allowed)
        ]
        # ties broken by chunk_id so results don't depend on insertion order
        scored.sort(key=lambda sc: (-sc[0], sc[1].chunk_id))
        return [replace(c, score=s, keyword_score=s) for s, c in scored[:top_k]]
