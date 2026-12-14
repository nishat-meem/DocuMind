from __future__ import annotations

from dataclasses import replace

import pytest

from src.chunking.text_chunker import chunk_document
from src.config import settings
from src.embeddings.embedding_model import OllamaEmbedder
from src.ingestion.document_processor import Page, ProcessedDocument
from src.indexing import index_directory
from src.retrieval.retriever import Retriever, build_retriever
from src.retrieval.vector_store import VectorStore
from tests.helpers import FakeEmbedder, requires_ollama


class NoEmbedder:
    def embed_query(self, text):
        raise AssertionError("bm25 mode should not embed the question")


class ReverseReranker:
    """Reverses the order it is given and records how many chunks it saw."""

    def __init__(self):
        self.seen = 0

    def rerank(self, query, chunks):
        self.seen = len(chunks)
        n = len(chunks)
        return [replace(c, score=float(i), rerank_score=float(i)) for i, c in zip(range(n, 0, -1), reversed(chunks))]


@pytest.fixture
def store(tmp_path):
    store = VectorStore(tmp_path / "db", "test_chunks", "fake-model")
    index_directory(settings.sample_data_dir, FakeEmbedder(), store, 800, 150)
    return store


@pytest.fixture
def retriever(store):
    return Retriever(FakeEmbedder(), store, top_k=3)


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


def test_unknown_mode_rejected(store):
    with pytest.raises(ValueError, match="mode"):
        Retriever(FakeEmbedder(), store, mode="fuzzy")


def test_bm25_mode_finds_exact_term_without_embedding(store):
    retriever = Retriever(NoEmbedder(), store, top_k=3, mode="bm25")
    best = retriever.retrieve("What is KeyVault?")[0]
    assert (best.filename, best.page_number) == ("it_security_policy.pdf", 1)
    assert best.semantic_score is None
    assert set(retriever.last_timings) == {"bm25_ms"}


def test_hybrid_mode_keeps_both_scores(store):
    retriever = Retriever(FakeEmbedder(), store, top_k=5, mode="hybrid")
    results = retriever.retrieve("password manager KeyVault")
    assert len(results) == 5
    assert any(r.semantic_score is not None and r.keyword_score is not None for r in results)
    assert set(retriever.last_timings) == {"embed_ms", "search_ms", "bm25_ms"}


@pytest.mark.parametrize("mode", ["semantic", "bm25", "hybrid"])
def test_filter_limits_results_to_given_files(store, mode):
    retriever = Retriever(FakeEmbedder(), store, top_k=5, mode=mode)
    results = retriever.retrieve("password", filenames=["travel_policy.pdf"])
    assert results
    assert {r.filename for r in results} == {"travel_policy.pdf"}


def test_reranker_sees_candidate_pool_and_sets_order(store):
    reranker = ReverseReranker()
    retriever = Retriever(FakeEmbedder(), store, top_k=3, mode="semantic", candidates=10, reranker=reranker)
    plain = Retriever(FakeEmbedder(), store, top_k=10).retrieve("hotel rate")
    results = retriever.retrieve("hotel rate")

    assert reranker.seen == 10
    assert [r.chunk_id for r in results] == [c.chunk_id for c in reversed(plain)][:3]
    assert results[0].rerank_score == 10.0
    assert "rerank_ms" in retriever.last_timings
    assert retriever.description == "semantic + rerank"


def test_refresh_picks_up_new_chunks(store):
    retriever = Retriever(NoEmbedder(), store, mode="bm25")
    assert retriever.retrieve("zebracorn") == []

    doc = ProcessedDocument("z-id", "zoo.pdf", 1, [Page("z-id", "zoo.pdf", 1, "The zebracorn lives here.")])
    chunks = chunk_document(doc, 800, 150)
    store.add_chunks(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]))
    retriever.refresh()
    assert retriever.retrieve("zebracorn")[0].filename == "zoo.pdf"


def test_build_retriever_uses_overrides(store):
    retriever = build_retriever(store, FakeEmbedder(), mode="bm25", rerank=False, top_k=2)
    assert (retriever.mode, retriever.reranker, retriever.top_k) == ("bm25", None, 2)


def _reranker_cached() -> bool:
    name = "models--" + settings.reranker_model.replace("/", "--")
    return bool(settings.reranker_model) and (settings.model_cache_dir / name).exists()


@pytest.mark.skipif(not _reranker_cached(), reason="reranker model not downloaded yet")
def test_real_reranker_prefers_the_answering_chunk(store):
    from src.retrieval.reranker import CrossEncoderReranker

    reranker = CrossEncoderReranker(settings.reranker_model, settings.model_cache_dir)
    retriever = Retriever(NoEmbedder(), store, top_k=3, mode="bm25", reranker=reranker)
    best = retriever.retrieve("What is the maximum hotel rate in Munich?")[0]
    assert (best.filename, best.page_number) == ("travel_policy.pdf", 2)
    assert best.rerank_score is not None


@pytest.mark.ollama
@requires_ollama
def test_real_retrieval_finds_password_page(tmp_path):
    store = VectorStore(tmp_path / "db", "test_chunks", settings.embedding_model)
    embedder = OllamaEmbedder.from_settings()
    index_directory(settings.sample_data_dir, embedder, store, settings.chunk_size, settings.chunk_overlap)

    best = Retriever(embedder, store).retrieve("How long does my password need to be?")[0]
    assert (best.filename, best.page_number) == ("it_security_policy.pdf", 1)
