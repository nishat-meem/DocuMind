"""The HTTP client and the Streamlit page, against the real API app with fakes behind it."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from app.api import create_app
from app.client import ApiError, DocuMindClient
from src.config import PROJECT_ROOT
from tests.test_api import HANDBOOK, make_service

UI = str(PROJECT_ROOT / "app" / "ui.py")


@pytest.fixture
def api(tmp_path):
    return DocuMindClient(http=TestClient(create_app(make_service(tmp_path))))


def test_client_round_trip(api):
    added = api.upload(HANDBOOK.name, HANDBOOK.read_bytes())
    assert added["chunks"] > 0
    assert [d["filename"] for d in api.documents()] == [HANDBOOK.name]
    answer = api.ask("How many days of leave?", [HANDBOOK.name])
    assert answer["citations"][0]["filename"] == HANDBOOK.name
    assert api.search("leave", top_k=2)["results"]
    assert api.delete(HANDBOOK.name)["removed_chunks"] == added["chunks"]


def test_client_raises_api_error_with_detail(api):
    with pytest.raises(ApiError) as exc:
        api.delete("missing.pdf")
    assert exc.value.status_code == 404
    assert "missing.pdf" in exc.value.detail


def test_client_flattens_validation_errors(api):
    with pytest.raises(ApiError) as exc:
        api.ask("   ")
    assert exc.value.status_code == 422
    assert isinstance(exc.value.detail, str) and exc.value.detail


def test_client_reports_unreachable_api():
    with pytest.raises(ApiError) as exc:
        DocuMindClient("http://127.0.0.1:9").health()
    assert exc.value.status_code == 0
    assert "cannot reach" in exc.value.detail


def test_ui_shows_error_when_api_is_down():
    at = AppTest.from_file(UI, default_timeout=30)
    at.session_state["api_url"] = "http://127.0.0.1:9"
    at.run()
    assert not at.exception
    assert any("cannot reach" in e.value for e in at.error)


def test_ui_lists_documents_and_answers_a_question(api):
    api.upload(HANDBOOK.name, HANDBOOK.read_bytes())
    at = AppTest.from_file(UI, default_timeout=30)
    at.session_state["api_url"] = "test"
    at.session_state["_client_url"] = "test"
    at.session_state["_client"] = api
    at.run()
    assert not at.exception
    assert any(HANDBOOK.name in m.value for m in at.sidebar.markdown)

    at.text_area[0].input("How many days of leave?")
    next(b for b in at.button if b.label == "Ask").click()
    at.run()
    assert not at.exception
    assert any("Leave is 28 days [1]." in m.value for m in at.markdown)
    assert any(f"{HANDBOOK.name}, page" in m.value for m in at.markdown)
