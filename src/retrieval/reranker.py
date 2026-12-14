"""Cross-encoder reranking with a small local ONNX model (via fastembed).

A cross-encoder reads the question and a passage together, so it judges
relevance better than comparing two separate embeddings, but it has to run
once per passage. It is used on a short candidate list only.

The model is downloaded from Hugging Face on first use and cached in
MODEL_CACHE_DIR. Only the model files are downloaded; no document text or
question leaves the machine.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from src.retrieval.vector_store import StoredChunk

logger = logging.getLogger(__name__)


class RerankerError(Exception):
    pass


class CrossEncoderReranker:
    def __init__(self, model_name: str, cache_dir: str | Path) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        try:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
        except ImportError as exc:
            raise RerankerError("reranking needs fastembed: pip install -r requirements.txt") from exc

        self.model_name = model_name
        logger.info("Loading reranker %s (downloaded on first use)", model_name)
        try:
            self._model = TextCrossEncoder(model_name=model_name, cache_dir=str(cache_dir))
        except Exception as exc:  # fastembed raises plain exceptions for unknown models / failed downloads
            raise RerankerError(f"could not load reranker '{model_name}': {exc}") from exc

    def rerank(self, query: str, chunks: Sequence[StoredChunk]) -> list[StoredChunk]:
        """Chunks sorted by cross-encoder score, best first."""
        if not chunks:
            return []
        scores = [float(s) for s in self._model.rerank(query, [c.text for c in chunks])]
        ranked = sorted(zip(scores, chunks), key=lambda sc: (-sc[0], sc[1].chunk_id))
        return [replace(c, score=s, rerank_score=s) for s, c in ranked]
