from __future__ import annotations

import pytest

from src.chunking.text_chunker import chunk_document
from src.ingestion.document_processor import Page, ProcessedDocument
from src.retrieval.vector_store import VectorStore, VectorStoreError
from tests.helpers import FakeEmbedder

TEXTS = {
    "handbook.pdf": ["Employees get 28 days of annual leave.", "Remote work is allowed two days per week."],
    "security.pdf": ["Passwords must be at least 14 characters long."],
}


def _doc(filename: str, pages: list[str]) -> ProcessedDocument:
    doc_id = filename.split(".")[0] + "-id"
    return ProcessedDocument(
        doc_id=doc_id,
        filename=filename,
        page_count=len(pages),
        pages=[Page(doc_id, filename, n, t) for n, t in enumerate(pages, start=1)],
    )


@pytest.fixture
def store(tmp_path):
    return VectorStore(tmp_path / "db", "test_chunks", "fake-model")


@pytest.fixture
def filled_store(store):
    embedder = FakeEmbedder()
    for filename, pages in TEXTS.items():
        chunks = chunk_document(_doc(filename, pages), 800, 150)
        store.add_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    return store


def test_add_and_count(filled_store):
    assert filled_store.count() == 3


def test_search_returns_best_match_with_metadata(filled_store):
    results = filled_store.search(FakeEmbedder().embed_query("password characters"), top_k=2)

    assert len(results) == 2
    best = results[0]
    assert (best.filename, best.page_number, best.doc_id) == ("security.pdf", 1, "security-id")
    assert best.text == TEXTS["security.pdf"][0]
    assert results[0].score >= results[1].score


def test_identical_vector_scores_close_to_one(filled_store):
    results = filled_store.search(FakeEmbedder().embed_query(TEXTS["security.pdf"][0]), top_k=1)
    assert results[0].score == pytest.approx(1.0, abs=1e-4)


def test_top_k_larger_than_collection(filled_store):
    assert len(filled_store.search(FakeEmbedder().embed_query("leave"), top_k=50)) == 3


def test_search_on_empty_store(store):
    assert store.search([0.1] * 128, top_k=5) == []


def test_upsert_is_idempotent(filled_store):
    chunks = chunk_document(_doc("security.pdf", TEXTS["security.pdf"]), 800, 150)
    filled_store.add_chunks(chunks, FakeEmbedder().embed_documents([c.text for c in chunks]))
    assert filled_store.count() == 3


def test_delete_where_only_removes_matching_chunks(filled_store):
    assert filled_store.delete_where(doc_id="handbook-id") == 2
    assert filled_store.count() == 1
    assert filled_store.delete_where(filename="not-there.pdf") == 0


def test_documents_summary(filled_store):
    summary = filled_store.documents()
    assert summary["handbook-id"] == {"filename": "handbook.pdf", "chunks": 2, "pages": {1, 2}}
    assert summary["security-id"]["chunks"] == 1


def test_data_persists_across_instances(filled_store, tmp_path):
    reopened = VectorStore(tmp_path / "db", "test_chunks", "fake-model")
    assert reopened.count() == 3


def test_refuses_to_open_with_a_different_embedding_model(filled_store, tmp_path):
    with pytest.raises(VectorStoreError, match="fake-model"):
        VectorStore(tmp_path / "db", "test_chunks", "other-model")


def test_reset_empties_the_collection(filled_store):
    filled_store.reset()
    assert filled_store.count() == 0


def test_mismatched_lengths_rejected(store):
    chunks = chunk_document(_doc("a.pdf", ["text"]), 800, 150)
    with pytest.raises(ValueError):
        store.add_chunks(chunks, [])


def test_search_can_be_limited_to_files(filled_store):
    query = FakeEmbedder().embed_query("Passwords must be at least 14 characters long")
    results = filled_store.search(query, 5, filenames=["handbook.pdf"])
    assert results
    assert {r.filename for r in results} == {"handbook.pdf"}
    assert all(r.semantic_score == r.score for r in results)


def test_filenames_lists_indexed_files(filled_store):
    assert filled_store.filenames() == ["handbook.pdf", "security.pdf"]
