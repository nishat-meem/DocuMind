from __future__ import annotations

import pytest

from src.evaluation.answer_metrics import AnswerResult, summarize_answers
from src.evaluation.retrieval_metrics import EvalQuestion

HB2 = ("employee_handbook.pdf", 2)
HB3 = ("employee_handbook.pdf", 3)
IT3 = ("it_security_policy.pdf", 3)
TR3 = ("travel_policy.pdf", 3)

LEAVE = EvalQuestion("q1", "single", "Leave?", frozenset({HB2}), "answer", "28 days.", (("28",),))
CONFLICT = EvalQuestion("q2", "conflict", "Report?", frozenset({HB3, IT3}), "conflict", "",
                        (("one hour", "1 hour"), ("48",)))
OUT = EvalQuestion("q3", "out of scope", "Pension?", frozenset(), "abstain")
AMBIG = EvalQuestion("q4", "ambiguous", "Deadline?", frozenset({HB2, TR3}), "clarify")


def _r(question, text="", abstained=False, cited=(), shown=(), warnings=(), reason=""):
    return AnswerResult(question, text, abstained, tuple(cited), tuple(shown), tuple(warnings),
                        latency_ms=1000.0, prompt_tokens=900, abstain_reason=reason)


def test_correct_answer_passes():
    r = _r(LEAVE, "You get 28 days [1].", cited=[HB2], shown=[HB2, TR3])
    assert r.verdict == "pass"
    assert r.fact_recall == 1.0
    assert (r.citation_precision, r.citation_recall) == (1.0, 1.0)


def test_fact_matching_ignores_case():
    r = _r(CONFLICT, "Within ONE HOUR [1], or 48 hours [2].", cited=[IT3, HB3], shown=[IT3, HB3])
    assert r.facts_found == [True, True]
    assert r.verdict == "pass"


def test_missing_fact_fails_as_generation_when_evidence_was_shown():
    r = _r(LEAVE, "You get some days [1].", cited=[HB2], shown=[HB2])
    assert r.verdict == "fail"
    assert r.problems == ["missing fact: 28"]
    assert r.failure_stage == "generation"


def test_failure_without_evidence_is_a_retrieval_failure():
    r = _r(LEAVE, "Unclear [1].", cited=[TR3], shown=[TR3])
    assert r.failure_stage == "retrieval"
    assert "no citation of a relevant page" in r.problems


def test_conflict_needs_both_documents_cited():
    r = _r(CONFLICT, "Within one hour, or 48 hours [1].", cited=[IT3], shown=[IT3, HB3])
    assert "did not cite both conflicting documents" in r.problems
    assert r.citation_recall == 0.5
    assert r.failure_stage == "generation"


def test_conflict_with_one_side_missing_from_context_is_retrieval():
    r = _r(CONFLICT, "Within one hour [1].", cited=[IT3], shown=[IT3])
    assert r.failure_stage == "retrieval"


def test_wrong_citation_warning_fails():
    warning = "citation check: 28 not on the page cited by [1]: ..."
    r = _r(LEAVE, "28 days [1].", cited=[HB2], shown=[HB2], warnings=[warning, "answer was cut off"])
    assert r.problems == [warning]


def test_abstaining_on_out_of_scope_passes_and_answering_fails():
    assert _r(OUT, "not found", abstained=True).verdict == "pass"
    answered = _r(OUT, "The pension is great [1].", cited=[HB2])
    assert answered.verdict == "fail"
    assert answered.failure_stage == "generation"
    assert answered.citation_recall is None


def test_false_abstention_fails():
    r = _r(LEAVE, "not found", abstained=True, shown=[HB2], reason="no citations")
    assert r.verdict == "fail"
    assert r.fact_recall == 0.0
    assert "abstained although" in r.problems[0]


def test_ambiguous_answer_goes_to_review():
    assert _r(AMBIG, "It depends [1].", cited=[HB2], shown=[HB2]).verdict == "review"
    assert _r(AMBIG, "not found", abstained=True).verdict == "fail"


def test_summary_counts():
    results = [
        _r(LEAVE, "28 days [1].", cited=[HB2], shown=[HB2]),  # pass
        _r(LEAVE, "not found", abstained=True, shown=[HB2]),  # false abstention
        _r(CONFLICT, "one hour [1]", cited=[IT3, TR3], shown=[IT3]),  # fail, retrieval
        _r(OUT, "not found", abstained=True),  # pass
        _r(AMBIG, "Depends [1].", cited=[HB2], shown=[HB2]),  # review
    ]
    s = summarize_answers(results)
    assert (s.passed, s.failed, s.review) == (2, 2, 1)
    assert s.accuracy == 0.5
    assert (s.false_abstentions, s.answerable) == (1, 4)
    assert (s.correct_abstentions, s.out_of_scope) == (1, 1)
    assert s.failure_stages == {"generation": 1, "retrieval": 1}
    # fact recall over questions with facts: 1.0, 0.0 (abstained), 0.5
    assert s.fact_recall == pytest.approx(0.5)
    # citation precision over answers with citations: 1.0, 0.5, 1.0
    assert s.citation_precision == pytest.approx(2.5 / 3)
