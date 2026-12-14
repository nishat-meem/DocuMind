from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from src.answering import QuestionAnswerer
from src.config import settings
from src.embeddings.embedding_model import EmbeddingError
from src.generation.llm import LLMError
from src.generation.prompts import NOT_FOUND
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore
from src.service import DocuMindService, safe_filename, UploadError
from tests.helpers import FakeEmbedder, FakeLLM

HANDBOOK = settings.sample_data_dir / "employee_handbook.pdf"
TRAVEL = settings.sample_data_dir / "travel_policy.pdf"


class FailingEmbedder(FakeEmbedder):
    def embed_query(self, text):
        raise EmbeddingError("cannot reach Ollama at http://127.0.0.1:11434; is it running?")


def make_service(tmp_path, reply: str = "Leave is 28 days [1].", ollama_up: bool = True, max_mb: int = 1):
    store = VectorStore(tmp_path / "db", "api_chunks", "fake-model")
    embedder = FakeEmbedder()
    retriever = Retriever(embedder, store, top_k=5, mode="hybrid")
    qa = QuestionAnswerer(retriever, FakeLLM(reply), top_k=5, min_score=0.0)
    return DocuMindService(store, embedder, retriever, qa, tmp_path / "uploads", 800, 150, max_mb,
                           ollama_check=lambda: ollama_up, models={"llm": "fake-llm"})


@pytest.fixture
def service(tmp_path):
    return make_service(tmp_path)


@pytest.fixture
def client(service):
    return TestClient(create_app(service))


def upload(client, path, name=None):
    return client.post("/documents", files={"file": (name or path.name, path.read_bytes(), "application/pdf")})


@pytest.fixture
def indexed(client):
    assert upload(client, HANDBOOK).status_code == 201
    assert upload(client, TRAVEL).status_code == 201
    return client


# status


def test_health_ok(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert (body["documents"], body["chunks"]) == (0, 0)
    assert body["retrieval"] == "hybrid"


def test_health_degraded_without_ollama(tmp_path):
    client = TestClient(create_app(make_service(tmp_path, ollama_up=False)))
    assert client.get("/health").json()["status"] == "degraded"


def test_openapi_schema_is_served(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/documents", "/documents/{filename}", "/ask", "/search"} <= set(paths)


# documents


def test_upload_indexes_and_lists_document(client, service):
    resp = upload(client, HANDBOOK)
    assert resp.status_code == 201
    body = resp.json()
    assert body["filename"] == "employee_handbook.pdf"
    assert body["page_count"] == 3
    assert body["chunks"] > 0 and body["replaced_chunks"] == 0
    assert (service.upload_dir / "employee_handbook.pdf").is_file()

    docs = client.get("/documents").json()
    assert [d["filename"] for d in docs] == ["employee_handbook.pdf"]
    assert docs[0]["pages"] == [1, 2, 3]


def test_uploading_again_replaces_instead_of_duplicating(client):
    first = upload(client, HANDBOOK).json()
    second = upload(client, HANDBOOK).json()
    assert second["replaced_chunks"] == first["chunks"]
    assert client.get("/health").json()["chunks"] == first["chunks"]


def test_renamed_copy_of_indexed_document_is_rejected(client, service):
    upload(client, HANDBOOK)
    resp = upload(client, HANDBOOK, name="handbook_copy.pdf")
    assert resp.status_code == 409
    assert "same content as employee_handbook.pdf" in resp.json()["detail"]
    assert [d["filename"] for d in client.get("/documents").json()] == ["employee_handbook.pdf"]
    assert not (service.upload_dir / "handbook_copy.pdf").exists()


def test_non_pdf_name_is_rejected(client):
    resp = client.post("/documents", files={"file": ("notes.txt", b"hello", "text/plain")})
    assert resp.status_code == 415
    assert "not a .pdf" in resp.json()["detail"]


def test_file_that_is_not_a_pdf_is_rejected(client, service):
    resp = client.post("/documents", files={"file": ("fake.pdf", b"just text", "application/pdf")})
    assert resp.status_code == 400
    assert "not a PDF" in resp.json()["detail"]
    assert not (service.upload_dir / "fake.pdf").exists()


def test_empty_file_is_rejected(client):
    resp = client.post("/documents", files={"file": ("empty.pdf", b"", "application/pdf")})
    assert resp.status_code == 400
    assert "empty" in resp.json()["detail"]


def test_too_large_file_is_rejected(client):
    data = b"%PDF-1.7\n" + b"0" * (1024 * 1024)
    resp = client.post("/documents", files={"file": ("big.pdf", data, "application/pdf")})
    assert resp.status_code == 413


def test_pdf_without_text_is_rejected_and_not_kept(client, service, make_pdf):
    resp = upload(client, make_pdf("scan.pdf", ["", ""]))
    assert resp.status_code == 400
    assert "no extractable text" in resp.json()["detail"]
    assert not (service.upload_dir / "scan.pdf").exists()
    assert client.get("/documents").json() == []


def test_upload_name_cannot_escape_the_upload_folder(client, service, make_pdf):
    resp = upload(client, make_pdf("x.pdf", ["Some policy text."]), name="../../evil.pdf")
    assert resp.status_code == 201
    assert resp.json()["filename"] == "evil.pdf"
    assert (service.upload_dir / "evil.pdf").is_file()


@pytest.mark.parametrize("name, expected", [
    ("report.pdf", "report.pdf"),
    ("C:\\Users\\me\\Q3 report.PDF", "Q3 report.PDF"),
    ("../a/b/../plan.pdf", "plan.pdf"),
    ("weird<name>?.pdf", "weird_name__.pdf"),
])
def test_safe_filename(name, expected):
    assert safe_filename(name) == expected


@pytest.mark.parametrize("name", ["", ".pdf", "notes.txt", "pdf", "../"])
def test_safe_filename_rejects(name):
    with pytest.raises(UploadError):
        safe_filename(name)


def test_delete_removes_chunks_and_file(indexed, service):
    resp = indexed.delete("/documents/employee_handbook.pdf")
    assert resp.status_code == 200
    assert resp.json()["removed_chunks"] > 0
    assert not (service.upload_dir / "employee_handbook.pdf").exists()
    assert [d["filename"] for d in indexed.get("/documents").json()] == ["travel_policy.pdf"]
    assert indexed.delete("/documents/employee_handbook.pdf").status_code == 404


def test_deleted_document_is_gone_from_keyword_search(indexed):
    indexed.delete("/documents/travel_policy.pdf")
    results = indexed.post("/search", json={"question": "TripDesk hotel"}).json()["results"]
    assert all(r["filename"] != "travel_policy.pdf" for r in results)


# questions


def test_ask_returns_answer_citations_and_sources(indexed):
    resp = indexed.post("/ask", json={"question": "  How many days of annual leave?  "})
    assert resp.status_code == 200
    body = resp.json()
    assert body["question"] == "How many days of annual leave?"
    assert body["answer"] == "Leave is 28 days [1]."
    assert not body["abstained"]
    first = body["sources"][0]
    assert body["citations"] == [{"number": 1, "filename": first["filename"], "page": first["page"],
                                  "chunk_id": first["chunk_id"]}]
    assert first["scores"]["semantic"] is not None
    assert body["tokens"] == {"prompt": 500, "completion": 20}
    assert "llm_ms" in body["timings_ms"]


def test_ask_can_abstain(tmp_path):
    client = TestClient(create_app(make_service(tmp_path, reply=NOT_FOUND)))
    upload(client, HANDBOOK)
    body = client.post("/ask", json={"question": "What is the pension plan?"}).json()
    assert body["abstained"]
    assert body["citations"] == []
    assert body["abstain_reason"]


def test_ask_filter_limits_sources(indexed):
    body = indexed.post("/ask", json={"question": "password", "filenames": ["travel_policy.pdf"]}).json()
    assert {s["filename"] for s in body["sources"]} == {"travel_policy.pdf"}


def test_ask_with_unknown_file_is_404(indexed):
    resp = indexed.post("/ask", json={"question": "leave", "filenames": ["nope.pdf"]})
    assert resp.status_code == 404
    assert "nope.pdf" in resp.json()["detail"]


@pytest.mark.parametrize("payload", [
    {"question": "   "},
    {"question": "x" * 1001},
    {},
    {"question": "ok", "filenames": "not-a-list"},
])
def test_invalid_questions_are_422(indexed, payload):
    assert indexed.post("/ask", json=payload).status_code == 422


def test_ollama_down_gives_503(indexed, service):
    failing = FailingEmbedder()
    service.retriever.embedder = failing
    resp = indexed.post("/ask", json={"question": "leave"})
    assert resp.status_code == 503
    assert "is it running" in resp.json()["detail"]


def test_llm_error_gives_503(indexed, service):
    service.qa.llm = FakeLLM("", error=LLMError("LLM 'llama3.2' not found, run: ollama pull llama3.2"))
    resp = indexed.post("/ask", json={"question": "leave"})
    assert resp.status_code == 503
    assert "ollama pull" in resp.json()["detail"]


def test_search_returns_scored_passages(indexed):
    body = indexed.post("/search", json={"question": "hotel rate Munich", "top_k": 3}).json()
    assert len(body["results"]) == 3
    assert [r["number"] for r in body["results"]] == [1, 2, 3]
    assert "bm25_ms" in body["timings_ms"]


@pytest.mark.parametrize("top_k", [0, 21])
def test_search_top_k_is_bounded(indexed, top_k):
    assert indexed.post("/search", json={"question": "hotel", "top_k": top_k}).status_code == 422
