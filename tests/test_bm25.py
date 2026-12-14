from __future__ import annotations

import pytest

from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.vector_store import StoredChunk


def _chunk(cid: str, text: str, filename: str = "a.pdf") -> StoredChunk:
    return StoredChunk(cid, "d", filename, 1, 0, 0, len(text), text)


CHUNKS = [
    _chunk("c1", "The approved password manager is KeyVault.", "it.pdf"),
    _chunk("c2", "Passwords must be at least 14 characters long.", "it.pdf"),
    _chunk("c3", "If you forgot your TripDesk password, contact the Travel Desk.", "travel.pdf"),
    _chunk("c4", "Hotels are booked through TripDesk. The maximum rate is EUR 150.", "travel.pdf"),
    _chunk("c5", "Employees get 28 days of annual leave per year.", "hb.pdf"),
]


@pytest.fixture
def index():
    return BM25Index(CHUNKS)


def test_tokenize_lowercases_and_drops_stopwords():
    assert tokenize("What is the KeyVault?") == ["keyvault"]


def test_tokenize_strips_plurals():
    assert tokenize("passwords policies days access status") == ["password", "policy", "day", "access", "status"]


def test_exact_term_ranks_first(index):
    assert index.search("What is KeyVault?")[0].chunk_id == "c1"


def test_rare_term_outweighs_common_term(index):
    # "password" is in three chunks, "tripdesk" in two, "forgot" in one
    assert index.search("forgot TripDesk password")[0].chunk_id == "c3"


def test_plural_in_query_matches_singular_in_text(index):
    assert index.search("hotel")[0].chunk_id == "c4"


def test_no_shared_word_returns_nothing(index):
    assert index.search("pension plan") == []


def test_results_carry_keyword_score_only(index):
    best = index.search("annual leave")[0]
    assert best.keyword_score is not None and best.keyword_score > 0
    assert best.score == best.keyword_score
    assert best.semantic_score is None


def test_scores_descend_and_top_k_applies(index):
    results = index.search("password TripDesk", top_k=2)
    assert len(results) == 2
    assert results[0].score >= results[1].score


def test_filter_by_filename(index):
    results = index.search("password", filenames=["travel.pdf"])
    assert [r.chunk_id for r in results] == ["c3"]


def test_empty_index():
    assert BM25Index([]).search("anything") == []


def test_invalid_top_k(index):
    with pytest.raises(ValueError):
        index.search("password", top_k=0)
