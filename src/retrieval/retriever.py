"""Find the chunks most relevant to a question.

Modes:
- semantic: embed the question, nearest chunks in ChromaDB
- bm25:     keyword search
- hybrid:   both, merged with reciprocal rank fusion
Any mode can be followed by a cross-encoder reranker.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Protocol

from src.config import Settings, settings
from src.logging_utils import fields
from src.retrieval.bm25 import BM25Index
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.vector_store import StoredChunk, VectorStore

logger = logging.getLogger(__name__)

MODES = ("semantic", "bm25", "hybrid")


class Embedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class Reranker(Protocol):
    def rerank(self, query: str, chunks: Sequence[StoredChunk]) -> list[StoredChunk]: ...


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        top_k: int = 5,
        mode: str = "semantic",
        candidates: int = 20,
        rrf_k: int = 60,
        reranker: Reranker | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got '{mode}'")
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.mode = mode
        self.candidates = candidates  # per method, before fusion / reranking
        self.rrf_k = rrf_k
        self.reranker = reranker
        self._bm25: BM25Index | None = None
        self.last_timings: dict[str, float] = {}  # milliseconds, from the latest call

    @property
    def description(self) -> str:
        return self.mode + (" + rerank" if self.reranker else "")

    def refresh(self) -> None:
        """Rebuild the keyword index from the store. Call after re-indexing."""
        self._bm25 = BM25Index(self.store.all_chunks())
        logger.info("BM25 index built over %d chunks", len(self._bm25))

    def retrieve(
        self, question: str, top_k: int | None = None, filenames: Sequence[str] | None = None
    ) -> list[StoredChunk]:
        """Top chunks for the question, optionally only from the given files."""
        if not question.strip():
            raise ValueError("question is empty")
        k = top_k or self.top_k
        # fusion and reranking need a longer list to choose from
        pool = max(k, self.candidates) if (self.mode == "hybrid" or self.reranker) else k
        timings: dict[str, float] = {}

        semantic: list[StoredChunk] = []
        keyword: list[StoredChunk] = []
        if self.mode in ("semantic", "hybrid"):
            t0 = time.perf_counter()
            query_vector = self.embedder.embed_query(question)
            t1 = time.perf_counter()
            semantic = self.store.search(query_vector, pool, filenames)
            t2 = time.perf_counter()
            timings["embed_ms"] = (t1 - t0) * 1000
            timings["search_ms"] = (t2 - t1) * 1000
        if self.mode in ("bm25", "hybrid"):
            t0 = time.perf_counter()
            if self._bm25 is None:
                self.refresh()
            keyword = self._bm25.search(question, pool, filenames)
            timings["bm25_ms"] = (time.perf_counter() - t0) * 1000

        if self.mode == "hybrid":
            results = reciprocal_rank_fusion([semantic, keyword], self.rrf_k)
        else:
            results = semantic or keyword

        if self.reranker and results:
            t0 = time.perf_counter()
            results = self.reranker.rerank(question, results)
            timings["rerank_ms"] = (time.perf_counter() - t0) * 1000

        results = results[:k]
        self.last_timings = timings
        logger.info(
            "Retrieved %d chunks with %s in %.0f ms", len(results), self.description, sum(timings.values()),
            extra=fields(event="retrieve", mode=self.description, results=len(results),
                         filtered=bool(filenames), total_ms=sum(timings.values()), timings_ms=timings),
        )
        return results


def build_retriever(
    store: VectorStore,
    embedder: Embedder,
    s: Settings = settings,
    mode: str | None = None,
    rerank: bool | None = None,
    top_k: int | None = None,
) -> Retriever:
    """Retriever configured from settings; arguments override the settings."""
    use_reranker = bool(s.reranker_model) if rerank is None else rerank
    reranker = None
    if use_reranker:
        from src.retrieval.reranker import CrossEncoderReranker

        if not s.reranker_model:
            raise ValueError("RERANKER_MODEL is not set")
        reranker = CrossEncoderReranker(s.reranker_model, s.model_cache_dir)
    return Retriever(
        embedder,
        store,
        top_k=top_k or s.retrieval_top_k,
        mode=mode or s.retrieval_mode,
        candidates=s.retrieval_candidates,
        rrf_k=s.rrf_k,
        reranker=reranker,
    )
