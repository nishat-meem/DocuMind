"""Persistent ChromaDB storage for chunk text, embeddings and metadata."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings as ChromaSettings
from chromadb.errors import NotFoundError

from src.chunking.text_chunker import Chunk

logger = logging.getLogger(__name__)

BATCH_SIZE = 1000  # Chroma's hard limit is ~5,000 per call


class VectorStoreError(Exception):
    pass


@dataclass(frozen=True)
class StoredChunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int
    start_char: int
    end_char: int
    text: str
    # scores are only set on search results. `score` is whatever the final
    # ranking used; the others keep each method's own score for inspection.
    score: float | None = None
    semantic_score: float | None = None  # cosine similarity, 0-1
    keyword_score: float | None = None  # BM25, unbounded
    rerank_score: float | None = None  # cross-encoder logit, unbounded


class VectorStore:
    def __init__(self, path: str | Path, collection_name: str, embedding_model: str) -> None:
        self.path = Path(path)
        self.embedding_model = embedding_model
        self._client = chromadb.PersistentClient(
            path=str(self.path), settings=ChromaSettings(anonymized_telemetry=False)
        )
        self._collection = self._open_collection(collection_name)

    def _open_collection(self, name: str):
        # embedding_function=None everywhere: we always pass our own vectors,
        # otherwise Chroma would silently use its default model
        try:
            collection = self._client.get_collection(name, embedding_function=None)
        except NotFoundError:
            logger.info("Creating collection '%s' in %s", name, self.path)
            return self._client.create_collection(
                name,
                embedding_function=None,
                configuration={"hnsw": {"space": "cosine"}},
                metadata={"embedding_model": self.embedding_model},
            )

        stored_model = (collection.metadata or {}).get("embedding_model")
        if stored_model != self.embedding_model:
            raise VectorStoreError(
                f"collection '{name}' was built with embedding model '{stored_model}', "
                f"but the current model is '{self.embedding_model}'. Rebuild the index with --reset."
            )
        return collection

    def count(self) -> int:
        return self._collection.count()

    def add_chunks(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        """Insert or overwrite chunks (keyed by chunk_id)."""
        if len(chunks) != len(embeddings):
            raise ValueError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i : i + BATCH_SIZE]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=[list(e) for e in embeddings[i : i + BATCH_SIZE]],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
            )

    def delete_where(self, **conditions: str) -> int:
        """Delete chunks matching one metadata field, e.g. delete_where(doc_id="abc")."""
        if len(conditions) != 1:
            raise ValueError("pass exactly one metadata condition")
        existing = self._collection.get(where=conditions, include=[])["ids"]
        if existing:
            self._collection.delete(ids=existing)
        return len(existing)

    def search(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        filenames: Sequence[str] | None = None,
    ) -> list[StoredChunk]:
        """Nearest chunks by cosine similarity, optionally only from the given files."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.count() == 0:
            return []
        where = {"filename": {"$in": list(filenames)}} if filenames else None
        result = self._collection.query(
            query_embeddings=[list(query_embedding)],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        results = []
        for chunk_id, text, meta, distance in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            similarity = 1.0 - distance
            results.append(_to_stored_chunk(chunk_id, text, meta, score=similarity, semantic_score=similarity))
        return results

    def all_chunks(self) -> list[StoredChunk]:
        result = self._collection.get(include=["documents", "metadatas"])
        chunks = [
            _to_stored_chunk(i, t, m) for i, t, m in zip(result["ids"], result["documents"], result["metadatas"])
        ]
        return sorted(chunks, key=lambda c: (c.filename, c.chunk_index))

    def documents(self) -> dict[str, dict]:
        """doc_id -> {filename, chunks, pages}."""
        summary: dict[str, dict] = {}
        for meta in self._collection.get(include=["metadatas"])["metadatas"]:
            entry = summary.setdefault(
                meta["doc_id"], {"filename": meta["filename"], "chunks": 0, "pages": set()}
            )
            entry["chunks"] += 1
            entry["pages"].add(meta["page_number"])
        return summary

    def filenames(self) -> list[str]:
        return sorted({entry["filename"] for entry in self.documents().values()})

    def reset(self) -> None:
        """Delete every chunk and recreate an empty collection."""
        name = self._collection.name
        self._client.delete_collection(name)
        self._collection = self._open_collection(name)


def _to_stored_chunk(chunk_id: str, text: str, meta: dict, **scores: float) -> StoredChunk:
    return StoredChunk(
        chunk_id=chunk_id,
        doc_id=meta["doc_id"],
        filename=meta["filename"],
        page_number=int(meta["page_number"]),
        chunk_index=int(meta["chunk_index"]),
        start_char=int(meta["start_char"]),
        end_char=int(meta["end_char"]),
        text=text,
        **scores,
    )
