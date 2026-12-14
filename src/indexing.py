"""Index PDFs end to end: ingest -> chunk -> embed -> store."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

from src.chunking.text_chunker import chunk_document
from src.embeddings.embedding_model import OllamaEmbedder
from src.ingestion.document_processor import ProcessedDocument, ingest_directory
from src.retrieval.vector_store import VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IndexReport:
    indexed: dict[str, int] = field(default_factory=dict)  # filename -> chunks stored
    replaced_chunks: int = 0  # old chunks removed before re-indexing
    failures: dict[str, str] = field(default_factory=dict)
    duplicates: dict[str, str] = field(default_factory=dict)
    tokens: int = 0
    seconds: float = 0.0

    @property
    def total_chunks(self) -> int:
        return sum(self.indexed.values())


def index_document(
    doc: ProcessedDocument,
    embedder: OllamaEmbedder,
    store: VectorStore,
    chunk_size: int,
    overlap: int,
) -> tuple[int, int]:
    """Store one document's chunks. Returns (chunks added, old chunks removed).

    Any earlier version with the same filename is removed first, but only after
    the new embeddings were computed, so a failed run keeps the old index.
    """
    chunks = chunk_document(doc, chunk_size, overlap)
    vectors = embedder.embed_documents([c.text for c in chunks])

    removed = store.delete_where(filename=doc.filename) + store.delete_where(doc_id=doc.doc_id)
    store.add_chunks(chunks, vectors)
    logger.info("Indexed %s: %d chunks (%d old chunks replaced)", doc.filename, len(chunks), removed)
    return len(chunks), removed


def index_directory(
    directory: str | Path,
    embedder: OllamaEmbedder,
    store: VectorStore,
    chunk_size: int,
    overlap: int,
    max_size_mb: int = 50,
) -> IndexReport:
    start = time.perf_counter()
    tokens_before = embedder.tokens_used
    ingestion = ingest_directory(directory, max_size_mb)

    report = IndexReport(failures=dict(ingestion.failures), duplicates=dict(ingestion.duplicates))
    for doc in ingestion.documents:
        added, removed = index_document(doc, embedder, store, chunk_size, overlap)
        report.indexed[doc.filename] = added
        report.replaced_chunks += removed

    report.tokens = embedder.tokens_used - tokens_before
    report.seconds = time.perf_counter() - start
    return report


def verify_index(store: VectorStore, docs: list[ProcessedDocument]) -> list[str]:
    """Check every stored chunk against the page text it claims to come from.

    Returns a list of problems; empty means the index is consistent.
    """
    pages = {(d.doc_id, p.page_number): p.text for d in docs for p in d.pages}
    filenames = {d.doc_id: d.filename for d in docs}
    problems = []
    for chunk in store.all_chunks():
        page_text = pages.get((chunk.doc_id, chunk.page_number))
        if page_text is None:
            problems.append(f"{chunk.chunk_id}: no source page {chunk.page_number} for doc {chunk.doc_id}")
        elif filenames[chunk.doc_id] != chunk.filename:
            problems.append(f"{chunk.chunk_id}: filename {chunk.filename} != {filenames[chunk.doc_id]}")
        elif page_text[chunk.start_char : chunk.end_char] != chunk.text:
            problems.append(f"{chunk.chunk_id}: text does not match page {chunk.page_number} at its offsets")
    return problems
