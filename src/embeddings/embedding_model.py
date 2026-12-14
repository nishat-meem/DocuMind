"""Text embeddings through a local Ollama model."""

from __future__ import annotations

import logging
from collections.abc import Sequence

import httpx
import ollama

from src.config import Settings, settings

logger = logging.getLogger(__name__)


class EmbeddingError(Exception):
    pass


class OllamaEmbedder:
    def __init__(
        self,
        model: str,
        host: str,
        options: dict | None = None,
        batch_size: int = 16,
        document_prefix: str = "",
        query_prefix: str = "",
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        self.model = model
        self.host = host
        self.options = options or {}
        self.batch_size = batch_size
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.tokens_used = 0  # running total reported by Ollama
        self._client = ollama.Client(host=host)

    @classmethod
    def from_settings(cls, s: Settings = settings) -> OllamaEmbedder:
        return cls(
            model=s.embedding_model,
            host=s.ollama_host,
            options=s.ollama_options(),
            batch_size=s.embed_batch_size,
            document_prefix=s.embed_document_prefix,
            query_prefix=s.embed_query_prefix,
        )

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self.document_prefix + t for t in texts[i : i + self.batch_size]]
            vectors.extend(self._embed(batch))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([self.query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[list[float]]:
        if any(not t.strip() for t in inputs):
            raise ValueError("cannot embed empty text")
        try:
            # truncate=False: fail on over-long input instead of silently cutting it
            resp = self._client.embed(
                model=self.model, input=inputs, truncate=False, options=self.options
            )
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise EmbeddingError(
                    f"embedding model '{self.model}' not found, run: ollama pull {self.model}"
                ) from exc
            raise EmbeddingError(f"Ollama error: {exc.error}") from exc
        except (ConnectionError, httpx.HTTPError) as exc:
            raise EmbeddingError(f"cannot reach Ollama at {self.host}; is it running?") from exc

        vectors = resp.embeddings
        if len(vectors) != len(inputs):
            raise EmbeddingError(f"expected {len(inputs)} embeddings, got {len(vectors)}")
        if len({len(v) for v in vectors}) != 1:
            raise EmbeddingError("embeddings have inconsistent dimensions")
        self.tokens_used += resp.prompt_eval_count or 0
        return [list(v) for v in vectors]


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity for unit-length vectors (Ollama normalises them)."""
    return sum(x * y for x, y in zip(a, b, strict=True))
