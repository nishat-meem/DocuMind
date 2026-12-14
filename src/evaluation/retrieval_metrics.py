"""Retrieval metrics at page level, against a labelled question set.

A result counts as relevant if it comes from a labelled page, since answers
are cited by document and page. Several chunks of one page can be retrieved.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

Page = tuple[str, int]


BEHAVIOURS = ("answer", "abstain", "conflict", "partial", "clarify")


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    category: str
    question: str
    relevant: frozenset[Page]
    behaviour: str = "answer"
    reference: str = ""
    # each inner tuple lists alternatives; one of them must appear in the answer
    facts: tuple[tuple[str, ...], ...] = ()

    @property
    def answerable(self) -> bool:
        return bool(self.relevant)


def load_questions(path: str | Path) -> list[EvalQuestion]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    questions = [
        EvalQuestion(
            id=q["id"],
            category=q["category"],
            question=q["question"],
            relevant=frozenset((f, int(p)) for f, p in q["relevant"]),
            behaviour=q.get("behaviour", "answer" if q["relevant"] else "abstain"),
            reference=q.get("reference", ""),
            facts=tuple(tuple(alternatives) for alternatives in q.get("facts", [])),
        )
        for q in data["questions"]
    ]
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids in {path}")
    for q in questions:
        if q.behaviour not in BEHAVIOURS:
            raise ValueError(f"{q.id}: unknown behaviour '{q.behaviour}'")
        if (q.behaviour == "abstain") == q.answerable:
            raise ValueError(f"{q.id}: 'abstain' questions must have no relevant pages, and only those")
    return questions


@dataclass(frozen=True)
class QuestionResult:
    question: EvalQuestion
    pages: tuple[Page, ...]  # page of each retrieved chunk, best first
    best_similarity: float | None  # highest cosine similarity among results, if known
    latency_ms: float

    @property
    def first_relevant_rank(self) -> int | None:
        return next((i for i, p in enumerate(self.pages, start=1) if p in self.question.relevant), None)

    def hit_at(self, n: int) -> bool:
        rank = self.first_relevant_rank
        return rank is not None and rank <= n

    @property
    def all_relevant_found(self) -> bool:
        return self.question.relevant <= set(self.pages)


@dataclass(frozen=True)
class Summary:
    questions: int  # answerable questions scored
    hit_at_1: float
    hit_at_k: float
    all_relevant_at_k: float  # every labelled page retrieved
    mrr: float
    median_latency_ms: float


def summarize(results: Sequence[QuestionResult]) -> Summary:
    scored = [r for r in results if r.question.answerable]
    if not scored:
        raise ValueError("no answerable questions to score")
    n = len(scored)
    return Summary(
        questions=n,
        hit_at_1=sum(r.hit_at(1) for r in scored) / n,
        hit_at_k=sum(r.first_relevant_rank is not None for r in scored) / n,
        all_relevant_at_k=sum(r.all_relevant_found for r in scored) / n,
        mrr=sum(1 / r.first_relevant_rank for r in scored if r.first_relevant_rank) / n,
        median_latency_ms=statistics.median(r.latency_ms for r in results),
    )
