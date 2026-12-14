"""Project settings, read from environment variables or a local .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# existing env vars win over .env
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _resolve_path(env_var: str, default: str) -> Path:
    """Relative paths are resolved from the project root."""
    path = Path(os.getenv(env_var, default))
    return path if path.is_absolute() else PROJECT_ROOT / path


def _optional_int(env_var: str) -> int | None:
    """Unset or empty -> None."""
    value = os.getenv(env_var, "").strip()
    return int(value) if value else None


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    # GPU layers for Ollama; None = Ollama decides, 0 = CPU only
    ollama_num_gpu: int | None
    llm_model: str
    embedding_model: str
    raw_data_dir: Path
    sample_data_dir: Path
    processed_data_dir: Path
    chroma_dir: Path
    chroma_collection: str
    retrieval_top_k: int
    retrieval_mode: str  # semantic, bm25 or hybrid
    retrieval_candidates: int  # per method, before fusion / reranking
    rrf_k: int
    reranker_model: str  # empty = no reranking
    model_cache_dir: Path
    max_pdf_size_mb: int
    chunk_size: int  # characters
    chunk_overlap: int
    embed_batch_size: int
    # nomic-embed-text expects these task prefixes
    embed_document_prefix: str
    embed_query_prefix: str
    llm_temperature: float
    llm_num_ctx: int  # context window in tokens; Ollama cuts longer prompts silently
    llm_max_tokens: int
    llm_timeout_s: float
    # skip the LLM and abstain when the best retrieved chunk scores below this
    min_relevance_score: float
    source_order: str  # order of passages in the prompt: score or document
    api_url: str  # where the UI finds the API

    def ollama_options(self) -> dict:
        """Extra options to send with each Ollama request."""
        return {} if self.ollama_num_gpu is None else {"num_gpu": self.ollama_num_gpu}


def load_settings() -> Settings:
    return Settings(
        # 127.0.0.1, not localhost: on Windows localhost tries IPv6 first and
        # each new connection waited ~2 s before falling back
        ollama_host=os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434"),
        ollama_num_gpu=_optional_int("OLLAMA_NUM_GPU"),
        llm_model=os.getenv("LLM_MODEL", "llama3.2"),
        embedding_model=os.getenv("EMBEDDING_MODEL", "nomic-embed-text"),
        raw_data_dir=_resolve_path("RAW_DATA_DIR", "data/raw"),
        sample_data_dir=_resolve_path("SAMPLE_DATA_DIR", "data/samples"),
        processed_data_dir=_resolve_path("PROCESSED_DATA_DIR", "data/processed"),
        chroma_dir=_resolve_path("CHROMA_DIR", "chroma_db"),
        chroma_collection=os.getenv("CHROMA_COLLECTION", "documind_chunks"),
        retrieval_top_k=int(os.getenv("RETRIEVAL_TOP_K", "5")),
        retrieval_mode=os.getenv("RETRIEVAL_MODE", "hybrid"),
        retrieval_candidates=int(os.getenv("RETRIEVAL_CANDIDATES", "20")),
        rrf_k=int(os.getenv("RRF_K", "60")),
        reranker_model=os.getenv("RERANKER_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2").strip(),
        model_cache_dir=_resolve_path("MODEL_CACHE_DIR", "models"),
        max_pdf_size_mb=int(os.getenv("MAX_PDF_SIZE_MB", "50")),
        chunk_size=int(os.getenv("CHUNK_SIZE", "800")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "150")),
        embed_batch_size=int(os.getenv("EMBED_BATCH_SIZE", "16")),
        embed_document_prefix=os.getenv("EMBED_DOCUMENT_PREFIX", "search_document: "),
        embed_query_prefix=os.getenv("EMBED_QUERY_PREFIX", "search_query: "),
        llm_temperature=float(os.getenv("LLM_TEMPERATURE", "0")),
        llm_num_ctx=int(os.getenv("LLM_NUM_CTX", "4096")),
        llm_max_tokens=int(os.getenv("LLM_MAX_TOKENS", "400")),
        llm_timeout_s=float(os.getenv("LLM_TIMEOUT_S", "300")),
        min_relevance_score=float(os.getenv("MIN_RELEVANCE_SCORE", "0.5")),
        source_order=os.getenv("SOURCE_ORDER", "score"),
        api_url=os.getenv("API_URL", "http://127.0.0.1:8000"),
    )


settings = load_settings()
