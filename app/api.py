"""HTTP API for DocuMind.

Run (from the project root):
    .\\.venv\\Scripts\\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000

Interactive docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from app.schemas import (
    AskRequest,
    AskResponse,
    Citation,
    DocumentAdded,
    DocumentOut,
    DocumentRemoved,
    ErrorResponse,
    Health,
    Scores,
    SearchRequest,
    SearchResponse,
    Source,
    Tokens,
)
from src.answering import Answer
from src.embeddings.embedding_model import EmbeddingError
from src.generation.llm import LLMError
from src.ingestion.pdf_loader import PDFLoadError
from src.logging_utils import fields, request_id, setup_logging
from src.retrieval.reranker import RerankerError
from src.retrieval.vector_store import StoredChunk, VectorStoreError
from src.service import DocumentNotFound, DocuMindService, UploadError

logger = logging.getLogger(__name__)

_REQUEST_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")
# polled by the UI on every page refresh
_QUIET_PATHS = {"/health", "/documents"}

ERRORS = {
    400: {"model": ErrorResponse, "description": "Invalid or unreadable PDF"},
    404: {"model": ErrorResponse, "description": "Document not in the index"},
    409: {"model": ErrorResponse, "description": "Same content already indexed under another name"},
    413: {"model": ErrorResponse, "description": "File too large"},
    415: {"model": ErrorResponse, "description": "Not a .pdf file"},
    503: {"model": ErrorResponse, "description": "Ollama or a model is not available"},
}


def _error(status_code: int, message: str) -> JSONResponse:
    return JSONResponse(status_code=status_code, content={"detail": message})


def create_app(service: DocuMindService | None = None) -> FastAPI:
    """Build the app. Tests pass their own service; otherwise it is built from settings at startup."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if getattr(app.state, "service", None) is None:
            setup_logging()
            logger.info("Loading DocuMind service")
            app.state.service = DocuMindService.from_settings()
        yield

    app = FastAPI(
        title="DocuMind API",
        version="0.9.0",
        description="Ask questions about your PDF documents. Answers cite document and page, "
                    "and say so when the documents don't contain the answer. Everything runs locally.",
        lifespan=lifespan,
    )
    app.state.service = service

    def get_service(request: Request) -> DocuMindService:
        return request.app.state.service

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        # reuse the caller's id if it is safe to log, otherwise make one
        incoming = request.headers.get("x-request-id", "")
        rid = incoming if _REQUEST_ID.fullmatch(incoming) else uuid.uuid4().hex[:12]
        token = request_id.set(rid)
        start = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception("Unhandled error", extra=fields(
                event="request", method=request.method, path=request.url.path, status=500,
                duration_ms=(time.perf_counter() - start) * 1000))
            response = _error(500, f"Internal error, see the server log (request id {rid})")
        else:
            duration = (time.perf_counter() - start) * 1000
            code = response.status_code
            level = logging.ERROR if code >= 500 else logging.WARNING if code >= 400 else logging.INFO
            if level == logging.INFO and request.method == "GET" and request.url.path in _QUIET_PATHS:
                level = logging.DEBUG
            logger.log(level, "%s %s -> %d in %.0f ms", request.method, request.url.path, code, duration,
                       extra=fields(event="request", method=request.method, path=request.url.path,
                                    status=code, duration_ms=duration))
        finally:
            request_id.reset(token)
        response.headers["X-Request-ID"] = rid
        return response

    # error mapping

    @app.exception_handler(UploadError)
    async def upload_error(_: Request, exc: UploadError) -> JSONResponse:
        return _error(exc.status_code, str(exc))

    @app.exception_handler(PDFLoadError)
    async def pdf_error(_: Request, exc: PDFLoadError) -> JSONResponse:
        return _error(status.HTTP_400_BAD_REQUEST, str(exc))

    @app.exception_handler(DocumentNotFound)
    async def not_found(_: Request, exc: DocumentNotFound) -> JSONResponse:
        return _error(status.HTTP_404_NOT_FOUND, str(exc))

    @app.exception_handler(EmbeddingError)
    @app.exception_handler(LLMError)
    @app.exception_handler(RerankerError)
    async def model_unavailable(_: Request, exc: Exception) -> JSONResponse:
        logger.error("model error: %s", exc)
        return _error(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc))

    @app.exception_handler(VectorStoreError)
    async def store_error(_: Request, exc: VectorStoreError) -> JSONResponse:
        logger.error("vector store error: %s", exc)
        return _error(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc))

    # routes

    @app.get("/health", response_model=Health, tags=["status"])
    def health(svc: DocuMindService = Depends(get_service)) -> Health:
        info = svc.health()
        return Health(status="ok" if info["ollama_reachable"] else "degraded", **info)

    @app.get("/documents", response_model=list[DocumentOut], tags=["documents"])
    def list_documents(svc: DocuMindService = Depends(get_service)) -> list[DocumentOut]:
        return [DocumentOut(**vars(d)) for d in svc.list_documents()]

    @app.post("/documents", response_model=DocumentAdded, status_code=status.HTTP_201_CREATED,
              tags=["documents"], responses={k: ERRORS[k] for k in (400, 409, 413, 415, 503)})
    async def add_document(file: UploadFile = File(...), svc: DocuMindService = Depends(get_service)):
        """Upload a PDF and index it. A file with the same name replaces the earlier version."""
        # read one byte past the limit so an oversized file is detected without reading it all
        data = await file.read(svc.max_upload_bytes + 1)
        if len(data) > svc.max_upload_bytes:
            raise UploadError(f"{file.filename} is larger than the {svc.max_pdf_size_mb} MB limit", 413)
        result = await run_in_threadpool(svc.add_pdf, file.filename or "", data)
        return DocumentAdded(**vars(result))

    @app.delete("/documents/{filename}", response_model=DocumentRemoved, tags=["documents"],
                responses={404: ERRORS[404]})
    def remove_document(filename: str, svc: DocuMindService = Depends(get_service)) -> DocumentRemoved:
        return DocumentRemoved(filename=filename, removed_chunks=svc.remove_document(filename))

    @app.post("/search", response_model=SearchResponse, tags=["questions"],
              responses={k: ERRORS[k] for k in (404, 503)})
    def search(req: SearchRequest, svc: DocuMindService = Depends(get_service)) -> SearchResponse:
        """Retrieval only: the passages that would be given to the model."""
        results = svc.search(req.question, req.top_k, req.filenames)
        return SearchResponse(
            question=req.question,
            results=[_source(n, c) for n, c in enumerate(results, start=1)],
            timings_ms=svc.retriever.last_timings,
        )

    @app.post("/ask", response_model=AskResponse, tags=["questions"],
              responses={k: ERRORS[k] for k in (404, 503)})
    def ask(req: AskRequest, svc: DocuMindService = Depends(get_service)) -> AskResponse:
        """Answer a question from the indexed documents, with citations. Takes ~30 s on CPU."""
        return _ask_response(svc.ask(req.question, req.filenames))

    return app


def _source(number: int, chunk: StoredChunk) -> Source:
    return Source(
        number=number,
        filename=chunk.filename,
        page=chunk.page_number,
        chunk_id=chunk.chunk_id,
        text=chunk.text,
        scores=Scores(semantic=chunk.semantic_score, keyword=chunk.keyword_score, rerank=chunk.rerank_score),
    )


def _ask_response(answer: Answer) -> AskResponse:
    return AskResponse(
        question=answer.question,
        answer=answer.text,
        abstained=answer.abstained,
        abstain_reason=answer.abstain_reason,
        citations=[Citation(number=c.number, filename=c.filename, page=c.page_number, chunk_id=c.chunk_id)
                   for c in answer.citations],
        sources=[_source(n, c) for n, c in enumerate(answer.sources, start=1)],
        warnings=answer.warnings,
        timings_ms=answer.timings,
        tokens=Tokens(prompt=answer.prompt_tokens, completion=answer.completion_tokens),
    )


app = create_app()
