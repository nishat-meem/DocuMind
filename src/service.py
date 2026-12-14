"""The whole pipeline behind one object, used by the API.

Keeps the store, retriever and LLM alive between requests, and serialises
changes to the index so an upload and a delete can't interleave.
"""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from src.answering import Answer, QuestionAnswerer
from src.config import Settings, settings
from src.embeddings.embedding_model import OllamaEmbedder
from src.generation.llm import OllamaLLM
from src.indexing import index_document
from src.logging_utils import fields
from src.ingestion.document_processor import ingest_file
from src.retrieval.retriever import Embedder, Retriever, build_retriever
from src.retrieval.vector_store import StoredChunk, VectorStore

logger = logging.getLogger(__name__)

_UNSAFE_CHARS = re.compile(r"[^A-Za-z0-9._ -]")
MAX_FILENAME_LENGTH = 120


class UploadError(Exception):
    """A rejected upload. status_code is the HTTP status the API should use."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


class DocumentNotFound(Exception):
    pass


@dataclass(frozen=True)
class DocumentInfo:
    doc_id: str
    filename: str
    chunks: int
    pages: list[int]  # pages that have indexed text


@dataclass(frozen=True)
class AddResult:
    doc_id: str
    filename: str
    page_count: int
    empty_pages: list[int]
    chunks: int
    replaced_chunks: int
    seconds: float


def safe_filename(name: str) -> str:
    """Plain file name for storing an upload: no folders, odd characters replaced."""
    base = Path(name.replace("\\", "/")).name
    base = _UNSAFE_CHARS.sub("_", base).strip(" .")
    if not base.lower().endswith(".pdf") or len(base) <= 4:
        raise UploadError(f"'{name}' is not a .pdf file name", status_code=415)
    if len(base) > MAX_FILENAME_LENGTH:
        base = base[: MAX_FILENAME_LENGTH - 4] + ".pdf"
    return base


def _ollama_reachable(host: str) -> Callable[[], bool]:
    def check() -> bool:
        import ollama

        try:
            ollama.Client(host=host, timeout=3).list()
            return True
        except Exception:
            return False

    return check


class DocuMindService:
    def __init__(
        self,
        store: VectorStore,
        embedder: Embedder,
        retriever: Retriever,
        qa: QuestionAnswerer,
        upload_dir: Path,
        chunk_size: int,
        chunk_overlap: int,
        max_pdf_size_mb: int,
        ollama_check: Callable[[], bool] | None = None,
        models: dict[str, str] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.retriever = retriever
        self.qa = qa
        self.upload_dir = Path(upload_dir)
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.max_pdf_size_mb = max_pdf_size_mb
        self._ollama_check = ollama_check or (lambda: True)
        self.models = models or {}
        self._write_lock = threading.Lock()

    @classmethod
    def from_settings(cls, s: Settings = settings) -> DocuMindService:
        store = VectorStore(s.chroma_dir, s.chroma_collection, s.embedding_model)
        embedder = OllamaEmbedder.from_settings(s)
        retriever = build_retriever(store, embedder, s)
        qa = QuestionAnswerer(retriever, OllamaLLM.from_settings(s), s.retrieval_top_k,
                              s.min_relevance_score, s.source_order)
        return cls(
            store, embedder, retriever, qa,
            upload_dir=s.raw_data_dir,
            chunk_size=s.chunk_size,
            chunk_overlap=s.chunk_overlap,
            max_pdf_size_mb=s.max_pdf_size_mb,
            ollama_check=_ollama_reachable(s.ollama_host),
            models={"llm": s.llm_model, "embedding": s.embedding_model,
                    "reranker": s.reranker_model or "off"},
        )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_pdf_size_mb * 1024 * 1024

    # documents

    def list_documents(self) -> list[DocumentInfo]:
        docs = [
            DocumentInfo(doc_id, info["filename"], info["chunks"], sorted(info["pages"]))
            for doc_id, info in self.store.documents().items()
        ]
        return sorted(docs, key=lambda d: d.filename)

    def add_pdf(self, filename: str, data: bytes) -> AddResult:
        """Validate, index and keep an uploaded PDF. Replaces an earlier file with the same name."""
        name = safe_filename(filename)
        if len(data) > self.max_upload_bytes:
            raise UploadError(f"{name} is larger than the {self.max_pdf_size_mb} MB limit", status_code=413)

        start = time.perf_counter()
        # check and index from a temporary folder; only a file that indexed
        # successfully is kept in the upload folder
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / name
            path.write_bytes(data)
            doc = ingest_file(path, self.max_pdf_size_mb)  # raises PDFLoadError
            with self._write_lock:
                # same content under another name: indexing would replace that document
                existing = self.store.documents().get(doc.doc_id)
                if existing and existing["filename"] != name:
                    raise UploadError(
                        f"{name} has the same content as {existing['filename']}, which is already indexed",
                        status_code=409,
                    )
                added, removed = index_document(doc, self.embedder, self.store,
                                                self.chunk_size, self.chunk_overlap)
                self.upload_dir.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, self.upload_dir / name)
                self.retriever.refresh()

        seconds = time.perf_counter() - start
        logger.info("Added %s (%d chunks, %d replaced)", name, added, removed,
                    extra=fields(event="document_added", filename=name, pages=doc.page_count,
                                 chunks=added, replaced=removed, bytes=len(data), total_ms=seconds * 1000))
        return AddResult(doc.doc_id, name, doc.page_count, list(doc.empty_pages), added, removed, seconds)

    def remove_document(self, filename: str) -> int:
        """Remove a document from the index (and its uploaded file). Returns chunks removed."""
        with self._write_lock:
            removed = self.store.delete_where(filename=filename)
            if removed == 0:
                raise DocumentNotFound(f"'{filename}' is not in the index")
            uploaded = self.upload_dir / Path(filename).name
            if uploaded.is_file():
                uploaded.unlink()
            self.retriever.refresh()
        logger.info("Removed %s (%d chunks)", filename, removed,
                    extra=fields(event="document_removed", filename=filename, chunks=removed))
        return removed

    def _check_filenames(self, filenames: Sequence[str] | None) -> list[str] | None:
        if not filenames:
            return None
        known = {d.filename for d in self.list_documents()}
        unknown = [f for f in filenames if f not in known]
        if unknown:
            raise DocumentNotFound(f"not in the index: {', '.join(unknown)}")
        return list(filenames)

    # questions

    def search(self, question: str, top_k: int, filenames: Sequence[str] | None = None) -> list[StoredChunk]:
        return self.retriever.retrieve(question, top_k, self._check_filenames(filenames))

    def ask(self, question: str, filenames: Sequence[str] | None = None) -> Answer:
        return self.qa.answer(question, self._check_filenames(filenames))

    # status

    def health(self) -> dict:
        docs = self.list_documents()
        return {
            "ollama_reachable": self._ollama_check(),
            "documents": len(docs),
            "chunks": self.store.count(),
            "retrieval": self.retriever.description,
            "models": self.models,
        }
