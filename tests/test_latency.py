from __future__ import annotations

import json

import pytest

from src.evaluation.latency import (
    Stats,
    format_table,
    median,
    percentile,
    read_log,
    stage_stats,
    stats,
    summarize_log,
)


def test_percentile_is_nearest_rank():
    values = list(range(1, 21))  # 1..20
    assert percentile(values, 95) == 19
    assert percentile(values, 100) == 20
    assert percentile(values, 50) == 10
    assert percentile([7.0], 95) == 7.0


@pytest.mark.parametrize("q", [0, 101])
def test_percentile_rejects_bad_q(q):
    with pytest.raises(ValueError):
        percentile([1, 2], q)


def test_empty_values_raise():
    with pytest.raises(ValueError):
        median([])
    with pytest.raises(ValueError):
        percentile([], 50)


def test_median_even_and_odd():
    assert median([3, 1, 2]) == 2
    assert median([4, 1, 3, 2]) == 2.5


def test_stats():
    assert stats([10, 30, 20]) == Stats(count=3, median=20, p95=30, max=30)


def test_stage_stats_orders_stages_and_skips_missing():
    samples = [
        {"total_ms": 100, "embed_ms": 10, "llm_ms": 80},
        {"total_ms": 200, "embed_ms": 20},  # abstained, no LLM call
    ]
    result = stage_stats(samples)
    assert list(result) == ["embed_ms", "llm_ms", "total_ms"]
    assert result["llm_ms"].count == 1
    assert result["total_ms"].median == 150


def write_log(path, entries):
    lines = [json.dumps(e) for e in entries] + ["not json", "[1, 2]"]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def test_read_log_skips_lines_that_are_not_objects(tmp_path):
    path = write_log(tmp_path / "x.log", [{"message": "a"}, {"message": "b"}])
    assert [e["message"] for e in read_log(path)] == ["a", "b"]


def test_summarize_log(tmp_path):
    entries = [
        {"event": "request", "method": "POST", "path": "/ask", "status": 200, "duration_ms": 30000},
        {"event": "request", "method": "POST", "path": "/ask", "status": 200, "duration_ms": 20000},
        {"event": "request", "method": "POST", "path": "/ask", "status": 404, "duration_ms": 5},
        {"event": "request", "method": "DELETE", "path": "/documents/a.pdf", "status": 200, "duration_ms": 50},
        {"event": "request", "method": "DELETE", "path": "/documents/b.pdf", "status": 404, "duration_ms": 10},
        {"event": "answer", "total_ms": 29000, "timings_ms": {"embed_ms": 40, "llm_ms": 28000}},
        {"event": "retrieve", "total_ms": 300, "timings_ms": {"embed_ms": 40, "rerank_ms": 200}},
        {"event": "abstain", "total_ms": 300},
        {"message": "something without an event"},
    ]
    summary = summarize_log(read_log(write_log(tmp_path / "x.log", entries)))
    assert summary.requests["POST /ask"].count == 3
    assert summary.requests["POST /ask"].max == 30000
    assert summary.request_status["POST /ask"] == {200: 2, 404: 1}
    assert summary.request_status["DELETE /documents/{filename}"] == {200: 1, 404: 1}
    assert summary.answer_stages["llm_ms"].median == 28000
    assert summary.retrieval_stages["rerank_ms"].median == 200
    assert summary.abstained_without_llm == 1


def test_format_table_switches_to_seconds():
    table = format_table({"llm_ms": Stats(2, 950.0, 28000.0, 28000.0)})
    row = table.splitlines()[1]
    assert "950.0 ms" in row
    assert "28.00 s" in row


def test_format_table_without_unit():
    row = format_table({"tokens": Stats(1, 1046.0, 1046.0, 1046.0)}, unit="").splitlines()[1]
    assert row.split()[-1] == "1046.0"
