"""Combine several rankings of the same chunks into one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from src.retrieval.vector_store import StoredChunk

_SCORE_FIELDS = ("semantic_score", "keyword_score", "rerank_score")


def reciprocal_rank_fusion(rankings: Sequence[Sequence[StoredChunk]], k: int = 60) -> list[StoredChunk]:
    """Reciprocal rank fusion: each chunk scores sum(1 / (k + rank)) over the rankings.

    Only ranks are used, so cosine and BM25 scores don't need to be on the same
    scale. k=60 is the value from the original paper (Cormack et al., 2009).
    """
    fused: dict[str, float] = {}
    chunks: dict[str, StoredChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            known = chunks.get(chunk.chunk_id)
            if known is None:
                chunks[chunk.chunk_id] = chunk
            else:
                # keep each method's own score from whichever ranking had it
                updates = {
                    f: getattr(chunk, f)
                    for f in _SCORE_FIELDS
                    if getattr(known, f) is None and getattr(chunk, f) is not None
                }
                if updates:
                    chunks[chunk.chunk_id] = replace(known, **updates)

    order = sorted(fused, key=lambda cid: (-fused[cid], cid))
    return [replace(chunks[cid], score=fused[cid]) for cid in order]
