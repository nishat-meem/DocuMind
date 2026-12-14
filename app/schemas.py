"""Request and response models for the API."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]
Filenames = Annotated[
    list[Annotated[str, StringConstraints(min_length=1, max_length=200)]] | None,
    Field(max_length=50, description="Only search these documents (filenames from GET /documents)."),
]


class AskRequest(BaseModel):
    question: Question
    filenames: Filenames = None


class SearchRequest(BaseModel):
    question: Question
    top_k: int = Field(5, ge=1, le=20)
    filenames: Filenames = None


class Scores(BaseModel):
    semantic: float | None = Field(None, description="Cosine similarity, 0-1")
    keyword: float | None = Field(None, description="BM25 score")
    rerank: float | None = Field(None, description="Cross-encoder score")


class Source(BaseModel):
    number: int = Field(description="The [n] used in the answer")
    filename: str
    page: int
    chunk_id: str
    text: str
    scores: Scores


class Citation(BaseModel):
    number: int
    filename: str
    page: int
    chunk_id: str


class Tokens(BaseModel):
    prompt: int
    completion: int


class AskResponse(BaseModel):
    question: str
    answer: str
    abstained: bool
    abstain_reason: str = ""
    citations: list[Citation]
    sources: list[Source] = Field(description="All passages shown to the model, in prompt order")
    warnings: list[str]
    timings_ms: dict[str, float]
    tokens: Tokens


class SearchResponse(BaseModel):
    question: str
    results: list[Source]
    timings_ms: dict[str, float]


class DocumentOut(BaseModel):
    doc_id: str
    filename: str
    chunks: int
    pages: list[int]


class DocumentAdded(BaseModel):
    doc_id: str
    filename: str
    page_count: int
    empty_pages: list[int]
    chunks: int
    replaced_chunks: int = Field(description="Chunks of an earlier version that were replaced")
    seconds: float


class DocumentRemoved(BaseModel):
    filename: str
    removed_chunks: int


class Health(BaseModel):
    status: str = Field(description="'ok', or 'degraded' when Ollama can't be reached")
    ollama_reachable: bool
    documents: int
    chunks: int
    retrieval: str
    models: dict[str, str]


class ErrorResponse(BaseModel):
    detail: str
