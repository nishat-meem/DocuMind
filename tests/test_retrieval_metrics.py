from __future__ import annotations

import json

import pymupdf
import pytest

from scripts.compare_retrieval import QUESTIONS_FILE
from src.config import settings
from src.evaluation.retrieval_metrics import EvalQuestion, QuestionResult, load_questions, summarize


def _q(relevant, qid="q"):
    return EvalQuestion(qid, "single", "?", frozenset(relevant))


def _r(relevant, pages):
    return QuestionResult(_q(relevant), tuple(pages), None, 10.0)


def test_question_file_labels_point_at_real_pages():
    questions = load_questions(QUESTIONS_FILE)
    assert len(questions) >= 20
    page_counts = {}
    for path in settings.sample_data_dir.glob("*.pdf"):
        with pymupdf.open(path) as doc:
            page_counts[path.name] = doc.page_count
    for q in questions:
        for filename, page in q.relevant:
            assert filename in page_counts, (q.id, filename)
            assert 1 <= page <= page_counts[filename], (q.id, page)
    assert any(not q.answerable for q in questions)


def test_scored_questions_have_facts_and_references():
    for q in load_questions(QUESTIONS_FILE):
        assert q.reference, q.id
        if q.behaviour in ("answer", "conflict", "partial"):
            assert q.facts, q.id
        if q.behaviour == "conflict":
            assert len(q.relevant) >= 2, q.id


@pytest.mark.parametrize(
    "item, message",
    [
        ({"id": "q1", "category": "c", "question": "?", "relevant": [], "behaviour": "guess"}, "unknown behaviour"),
        ({"id": "q1", "category": "c", "question": "?", "relevant": [["a.pdf", 1]], "behaviour": "abstain"},
         "abstain"),
        ({"id": "q1", "category": "c", "question": "?", "relevant": [], "behaviour": "answer"}, "abstain"),
    ],
)
def test_inconsistent_questions_are_rejected(tmp_path, item, message):
    path = tmp_path / "q.json"
    path.write_text(json.dumps({"questions": [item]}), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load_questions(path)


def test_duplicate_ids_are_rejected(tmp_path):
    path = tmp_path / "q.json"
    item = {"id": "q1", "category": "c", "question": "?", "relevant": []}
    path.write_text(json.dumps({"questions": [item, item]}), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)


def test_rank_and_hits():
    r = _r({("a.pdf", 2)}, [("a.pdf", 1), ("a.pdf", 2), ("b.pdf", 1)])
    assert r.first_relevant_rank == 2
    assert not r.hit_at(1)
    assert r.hit_at(2)


def test_all_relevant_needs_every_page():
    relevant = {("a.pdf", 1), ("b.pdf", 3)}
    assert not _r(relevant, [("a.pdf", 1), ("a.pdf", 1)]).all_relevant_found
    assert _r(relevant, [("b.pdf", 3), ("a.pdf", 1)]).all_relevant_found


def test_summary_ignores_unanswerable_questions():
    results = [
        _r({("a.pdf", 1)}, [("a.pdf", 1)]),  # rank 1
        _r({("a.pdf", 1)}, [("b.pdf", 1), ("a.pdf", 1)]),  # rank 2
        _r({("a.pdf", 1)}, [("b.pdf", 1)]),  # missed
        _r(set(), [("b.pdf", 1)]),  # out of scope, not scored
    ]
    s = summarize(results)
    assert s.questions == 3
    assert s.hit_at_1 == pytest.approx(1 / 3)
    assert s.hit_at_k == pytest.approx(2 / 3)
    assert s.mrr == pytest.approx((1 + 0.5 + 0) / 3)
