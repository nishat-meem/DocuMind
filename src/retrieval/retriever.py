"""Semantic retrieval: embed the question, then search the vector store."""

from __future__ import annotations

import logging
import time

from src.embeddings.embedding_model import OllamaEmbedder
from src.retrieval.vector_store import StoredChunk, VectorStore

logger = logging.getLogger(__name__)


class Retriever:
    def __init__(self, embedder: OllamaEmbedder, store: VectorStore, top_k: int = 5) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.last_timings: dict[str, float] = {}  # milliseconds, from the latest call

    def retrieve(self, question: str, top_k: int | None = None) -> list[StoredChunk]:
        if not question.strip():
            raise ValueError("question is empty")
        k = top_k or self.top_k

        t0 = time.perf_counter()
        query_vector = self.embedder.embed_query(question)
        t1 = time.perf_counter()
        results = self.store.search(query_vector, k)
        t2 = time.perf_counter()

        self.last_timings = {"embed_ms": (t1 - t0) * 1000, "search_ms": (t2 - t1) * 1000}
        logger.info(
            "Retrieved %d chunks (embed %.0f ms, search %.0f ms)",
            len(results), self.last_timings["embed_ms"], self.last_timings["search_ms"],
        )
        return results
