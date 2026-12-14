from __future__ import annotations

import pytest

from src.config import settings
from src.embeddings.embedding_model import OllamaEmbedder
from src.indexing import index_directory
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore
from tests.helpers import FakeEmbedder, requires_ollama


@pytest.fixture
def retriever(tmp_path):
    store = VectorStore(tmp_path / "db", "test_chunks", "fake-model")
    embedder = FakeEmbedder()
    index_directory(settings.sample_data_dir, embedder, store, 800, 150)
    return Retriever(embedder, store, top_k=3)


def test_returns_top_k_sorted_by_score(retriever):
    results = retriever.retrieve("passwords characters long")
    assert len(results) == 3
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_top_k_can_be_overridden(retriever):
    assert len(retriever.retrieve("hotel", top_k=1)) == 1


def test_results_carry_citation_metadata(retriever):
    best = retriever.retrieve("Passwords must be at least 14 characters long")[0]
    assert (best.filename, best.page_number) == ("it_security_policy.pdf", 1)
    assert best.chunk_id.startswith(best.doc_id)


def test_timings_are_recorded(retriever):
    retriever.retrieve("hotel")
    assert set(retriever.last_timings) == {"embed_ms", "search_ms"}


def test_empty_question_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


@pytest.mark.ollama
@requires_ollama
def test_real_retrieval_finds_password_page(tmp_path):
    store = VectorStore(tmp_path / "db", "test_chunks", settings.embedding_model)
    embedder = OllamaEmbedder.from_settings()
    index_directory(settings.sample_data_dir, embedder, store, settings.chunk_size, settings.chunk_overlap)

    best = Retriever(embedder, store).retrieve("How long does my password need to be?")[0]
    assert (best.filename, best.page_number) == ("it_security_policy.pdf", 1)
