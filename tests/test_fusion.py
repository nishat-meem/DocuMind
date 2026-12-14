from __future__ import annotations

import pytest

from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.vector_store import StoredChunk


def _c(cid: str, **scores) -> StoredChunk:
    return StoredChunk(cid, "d", "a.pdf", 1, 0, 0, 1, "x", **scores)


def test_chunk_ranked_well_by_both_wins():
    semantic = [_c("a"), _c("b"), _c("c")]
    keyword = [_c("d"), _c("b"), _c("e")]
    fused = reciprocal_rank_fusion([semantic, keyword], k=60)
    # b: 1/62 + 1/62 beats a and d, which each have only 1/61
    assert [c.chunk_id for c in fused][:3] == ["b", "a", "d"]


def test_fused_score_formula():
    fused = reciprocal_rank_fusion([[_c("a")], [_c("x"), _c("a")]], k=60)
    a = next(c for c in fused if c.chunk_id == "a")
    assert a.score == pytest.approx(1 / 61 + 1 / 62)


def test_scores_from_each_method_are_kept():
    fused = reciprocal_rank_fusion([[_c("a", semantic_score=0.8)], [_c("a", keyword_score=3.5)]])
    assert (fused[0].semantic_score, fused[0].keyword_score) == (0.8, 3.5)


def test_ties_are_broken_by_chunk_id():
    fused = reciprocal_rank_fusion([[_c("b")], [_c("a")]])
    assert [c.chunk_id for c in fused] == ["a", "b"]


def test_empty_rankings():
    assert reciprocal_rank_fusion([[], []]) == []
