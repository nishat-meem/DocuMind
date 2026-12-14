from __future__ import annotations

from dataclasses import replace

import pytest

from src.config import settings
from src.embeddings.embedding_model import EmbeddingError
from src.indexing import index_directory, verify_index
from src.ingestion.document_processor import ingest_directory
from src.retrieval.vector_store import VectorStore
from tests.helpers import FakeEmbedder


class FailingEmbedder(FakeEmbedder):
    def embed_documents(self, texts):
        raise EmbeddingError("Ollama is down")


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "db", "test_chunks", "fake-model")


def _index(directory, store, embedder=None):
    return index_directory(directory, embedder or FakeEmbedder(), store, chunk_size=800, overlap=150)


def test_sample_corpus_is_indexed_and_consistent(store):
    report = _index(settings.sample_data_dir, store)

    assert set(report.indexed) == {"employee_handbook.pdf", "it_security_policy.pdf", "travel_policy.pdf"}
    assert store.count() == report.total_chunks
    assert verify_index(store, ingest_directory(settings.sample_data_dir).documents) == []


def test_reindexing_does_not_duplicate(store):
    first = _index(settings.sample_data_dir, store)
    second = _index(settings.sample_data_dir, store)

    assert store.count() == first.total_chunks
    assert second.replaced_chunks == first.total_chunks


def test_changed_file_replaces_old_version(make_pdf, tmp_path, store):
    make_pdf("policy.pdf", ["Old rule: 20 days of leave."])
    _index(tmp_path, store)
    make_pdf("policy.pdf", ["New rule: 28 days of leave."])
    _index(tmp_path, store)

    texts = [c.text for c in store.all_chunks()]
    assert texts == ["New rule: 28 days of leave."]


def test_failed_embedding_keeps_existing_index(make_pdf, tmp_path, store):
    make_pdf("policy.pdf", ["Original text."])
    _index(tmp_path, store)
    make_pdf("policy.pdf", ["Updated text."])

    with pytest.raises(EmbeddingError):
        _index(tmp_path, store, FailingEmbedder())
    assert [c.text for c in store.all_chunks()] == ["Original text."]


def test_bad_files_are_reported_not_raised(make_pdf, tmp_path, store):
    make_pdf("good.pdf", ["Valid text."])
    (tmp_path / "broken.pdf").write_text("not a pdf")

    report = _index(tmp_path, store)
    assert list(report.indexed) == ["good.pdf"]
    assert "broken.pdf" in report.failures


def test_verify_index_detects_wrong_text(make_pdf, tmp_path, store):
    make_pdf("policy.pdf", ["Employees get 28 days of leave."])
    _index(tmp_path, store)

    docs = ingest_directory(tmp_path).documents
    tampered_page = replace(docs[0].pages[0], text="Something else entirely.")
    docs[0].pages[0] = tampered_page

    problems = verify_index(store, docs)
    assert len(problems) == 1
    assert "does not match" in problems[0]
