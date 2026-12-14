"""Automatic checks on generated answers.

The checks are plain string and page comparisons, so every verdict can be
explained. They can't judge wording or completeness: ambiguous questions are
left for a human ("review"), and the results should be read together with
the answers.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.evaluation.retrieval_metrics import EvalQuestion, Page


@dataclass(frozen=True)
class AnswerResult:
    question: EvalQuestion
    answer_text: str
    abstained: bool
    cited_pages: tuple[Page, ...]
    source_pages: tuple[Page, ...]  # pages of the passages shown to the model
    warnings: tuple[str, ...] = ()
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    abstain_reason: str = ""
    model_text: str = ""

    @property
    def facts_found(self) -> list[bool]:
        text = self.answer_text.lower()
        return [any(alt.lower() in text for alt in alternatives) for alternatives in self.question.facts]

    @property
    def fact_recall(self) -> float | None:
        found = self.facts_found
        if not found:
            return None
        return 0.0 if self.abstained else sum(found) / len(found)

    @property
    def citation_precision(self) -> float | None:
        """Share of cited pages that are relevant. None if nothing was cited."""
        cited = set(self.cited_pages)
        if not cited:
            return None
        return len(cited & self.question.relevant) / len(cited)

    @property
    def citation_recall(self) -> float | None:
        """Share of relevant pages that were cited. None for unanswerable questions."""
        if not self.question.answerable:
            return None
        return len(set(self.cited_pages) & self.question.relevant) / len(self.question.relevant)

    @property
    def evidence_shown(self) -> bool:
        """At least one relevant page reached the model."""
        return bool(set(self.source_pages) & self.question.relevant)

    @property
    def all_evidence_shown(self) -> bool:
        return self.question.relevant <= set(self.source_pages)

    @property
    def problems(self) -> list[str]:
        """Why the answer fails the automatic checks (empty = pass)."""
        q = self.question
        if q.behaviour == "abstain":
            return [] if self.abstained else ["answered a question the documents don't cover"]
        if self.abstained:
            return [f"abstained although the documents answer it ({self.abstain_reason})"]
        if q.behaviour == "clarify":
            return []
        problems = [
            "missing fact: " + " / ".join(alternatives)
            for alternatives, found in zip(q.facts, self.facts_found)
            if not found
        ]
        if not set(self.cited_pages) & q.relevant:
            problems.append("no citation of a relevant page")
        if q.behaviour == "conflict" and (self.citation_recall or 0) < 1:
            problems.append("did not cite both conflicting documents")
        problems.extend(w for w in self.warnings if w.startswith("citation check"))
        return problems

    @property
    def verdict(self) -> str:
        if self.question.behaviour == "clarify" and not self.abstained:
            return "review"
        return "fail" if self.problems else "pass"

    @property
    def failure_stage(self) -> str | None:
        """'retrieval' if the needed pages never reached the model, otherwise 'generation'."""
        if self.verdict != "fail":
            return None
        q = self.question
        if q.answerable and not self.evidence_shown:
            return "retrieval"
        if q.behaviour == "conflict" and not self.all_evidence_shown:
            return "retrieval"
        return "generation"


@dataclass(frozen=True)
class AnswerSummary:
    questions: int
    passed: int
    failed: int
    review: int
    accuracy: float  # passed / (passed + failed)
    fact_recall: float  # mean over questions with facts; abstentions count as 0
    false_abstentions: int  # answerable questions the system refused
    answerable: int
    correct_abstentions: int
    out_of_scope: int
    citation_precision: float | None  # mean over answers with citations
    citation_recall: float | None  # mean over answered, answerable questions
    answers_with_citation_warnings: int
    failure_stages: dict[str, int] = field(default_factory=dict)
    median_latency_ms: float = 0.0
    median_prompt_tokens: float = 0.0


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def summarize_answers(results: Sequence[AnswerResult]) -> AnswerSummary:
    if not results:
        raise ValueError("no results")
    verdicts = [r.verdict for r in results]
    passed, failed = verdicts.count("pass"), verdicts.count("fail")
    answerable = [r for r in results if r.question.answerable]
    out_of_scope = [r for r in results if not r.question.answerable]
    answered = [r for r in answerable if not r.abstained]
    stages: dict[str, int] = {}
    for r in results:
        if r.failure_stage:
            stages[r.failure_stage] = stages.get(r.failure_stage, 0) + 1
    with_facts = [r.fact_recall for r in results if r.fact_recall is not None]
    return AnswerSummary(
        questions=len(results),
        passed=passed,
        failed=failed,
        review=verdicts.count("review"),
        accuracy=passed / (passed + failed) if passed + failed else 0.0,
        fact_recall=_mean(with_facts) or 0.0,
        false_abstentions=sum(r.abstained for r in answerable),
        answerable=len(answerable),
        correct_abstentions=sum(r.abstained for r in out_of_scope),
        out_of_scope=len(out_of_scope),
        citation_precision=_mean([p for r in results if (p := r.citation_precision) is not None]),
        citation_recall=_mean([r.citation_recall for r in answered if r.citation_recall is not None]),
        answers_with_citation_warnings=sum(
            any(w.startswith("citation check") for w in r.warnings) for r in results
        ),
        failure_stages=stages,
        median_latency_ms=statistics.median(r.latency_ms for r in results),
        median_prompt_tokens=statistics.median(r.prompt_tokens for r in results),
    )
