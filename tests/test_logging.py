from __future__ import annotations

import io
import json
import logging
import sys

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from src.logging_utils import JsonFormatter, TextFormatter, _RequestIdFilter, fields, request_id, setup_logging
from tests.test_api import HANDBOOK, make_service, upload

SECRET_QUESTION = "How many days of annual leave do staff get?"


def make_record(msg="hello", extra=None, level=logging.INFO):
    record = logging.getLogger("documind.test").makeRecord(
        "documind.test", level, __file__, 1, msg, (), None, extra=extra
    )
    _RequestIdFilter().filter(record)
    return record


@pytest.fixture
def json_log():
    """Capture everything logged during the test as parsed JSON lines."""
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(_RequestIdFilter())
    root = logging.getLogger()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.DEBUG)
    lines: list[dict] = []

    def read() -> list[dict]:
        lines[:] = [json.loads(line) for line in stream.getvalue().splitlines()]
        return lines

    yield read
    root.removeHandler(handler)
    root.setLevel(old_level)


# formatters


def test_json_formatter_adds_fields_and_rounds_floats():
    record = make_record("done", fields(event="answer", total_ms=1234.5678, timings_ms={"embed_ms": 1.23456}))
    entry = json.loads(JsonFormatter().format(record))
    assert entry["message"] == "done"
    assert entry["level"] == "INFO"
    assert entry["event"] == "answer"
    assert entry["total_ms"] == 1234.6
    assert entry["timings_ms"] == {"embed_ms": 1.2}
    assert "request_id" not in entry


def test_json_formatter_includes_request_id_from_context():
    token = request_id.set("abc123")
    try:
        entry = json.loads(JsonFormatter().format(make_record()))
    finally:
        request_id.reset(token)
    assert entry["request_id"] == "abc123"


def test_json_formatter_keeps_plain_extra_keys():
    entry = json.loads(JsonFormatter().format(make_record(extra={"color_message": "x", "port": 8000})))
    assert entry["color_message"] == "x"
    assert entry["port"] == 8000


def test_json_formatter_includes_exception():
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.getLogger("t").makeRecord("t", logging.ERROR, __file__, 1, "failed", (),
                                                    exc_info=sys.exc_info())
    entry = json.loads(JsonFormatter().format(record))
    assert "ValueError: boom" in entry["exception"]


def test_text_formatter_appends_key_values():
    line = TextFormatter().format(make_record("done", fields(event="answer", total_ms=12.345)))
    assert line.endswith("done | event=answer total_ms=12.3")


def test_setup_logging_rejects_unknown_format():
    with pytest.raises(ValueError):
        setup_logging(fmt="xml")


def test_setup_logging_writes_json_file(tmp_path):
    log_file = tmp_path / "logs" / "app.log"
    root = logging.getLogger()
    saved = root.handlers[:], root.level
    try:
        setup_logging("INFO", "text", log_file)
        logging.getLogger("documind.test").info("written", extra=fields(event="x"))
        for h in root.handlers:
            h.flush()
        entry = json.loads(log_file.read_text(encoding="utf-8").splitlines()[-1])
    finally:
        for h in root.handlers:
            h.close()
        root.handlers[:], _ = saved
        root.setLevel(saved[1])
    assert (entry["message"], entry["event"]) == ("written", "x")


# API


@pytest.fixture
def client(tmp_path):
    return TestClient(create_app(make_service(tmp_path)))


def test_every_response_has_a_request_id(client):
    rid = client.get("/health").headers["X-Request-ID"]
    assert len(rid) == 12


def test_safe_incoming_request_id_is_reused(client):
    assert client.get("/health", headers={"X-Request-ID": "trace-42"}).headers["X-Request-ID"] == "trace-42"


def test_unsafe_incoming_request_id_is_replaced(client):
    rid = client.get("/health", headers={"X-Request-ID": "bad id\nwith newline"}).headers["X-Request-ID"]
    assert rid != "bad id\nwith newline"
    assert len(rid) == 12


def test_request_and_pipeline_events_share_the_request_id(client, json_log):
    upload(client, HANDBOOK)
    resp = client.post("/ask", json={"question": SECRET_QUESTION}, headers={"X-Request-ID": "ask-1"})
    assert resp.status_code == 200
    events = {e.get("event"): e for e in json_log() if e.get("request_id") == "ask-1"}
    # the retriever and the answerer run in a worker thread, the request log in the event loop
    assert {"retrieve", "answer", "request"} <= set(events)
    assert events["request"]["status"] == 200
    assert events["request"]["path"] == "/ask"
    answer = events["answer"]
    assert answer["citations"] == 1
    assert answer["question_chars"] == len(SECRET_QUESTION)
    assert {"embed_ms", "search_ms", "bm25_ms", "llm_ms"} <= set(answer["timings_ms"])


def test_question_and_answer_text_are_not_logged(client, json_log):
    upload(client, HANDBOOK)
    client.post("/ask", json={"question": SECRET_QUESTION})
    client.post("/search", json={"question": SECRET_QUESTION})
    text = json.dumps(json_log())
    assert "annual leave" not in text
    assert "28 days" not in text


def test_client_errors_are_logged_as_warnings(client, json_log):
    client.post("/ask", json={"question": "x", "filenames": ["missing.pdf"]})
    request = [e for e in json_log() if e.get("event") == "request"][-1]
    assert (request["status"], request["level"]) == (404, "WARNING")


def test_unhandled_error_returns_500_with_request_id(tmp_path, json_log):
    service = make_service(tmp_path)

    def broken(*args, **kwargs):
        raise RuntimeError("something unexpected")

    service.list_documents = broken
    client = TestClient(create_app(service))
    resp = client.get("/documents", headers={"X-Request-ID": "err-1"})
    assert resp.status_code == 500
    assert "err-1" in resp.json()["detail"]
    assert "something unexpected" not in resp.json()["detail"]
    logged = [e for e in json_log() if e.get("request_id") == "err-1"]
    assert logged[-1]["level"] == "ERROR"
    assert "RuntimeError: something unexpected" in logged[-1]["exception"]
