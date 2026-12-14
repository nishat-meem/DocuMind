from __future__ import annotations

import math
from types import SimpleNamespace

import httpx
import ollama
import pytest

from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder, dot
from tests.test_environment import requires_ollama


class FakeClient:
    """Stands in for ollama.Client and records what it was asked to embed."""

    def __init__(self, dim: int = 4, error: Exception | None = None, drop_one: bool = False):
        self.dim = dim
        self.error = error
        self.drop_one = drop_one
        self.calls: list[list[str]] = []

    def embed(self, model, input, truncate=None, options=None):
        if self.error:
            raise self.error
        self.calls.append(list(input))
        vectors = [[float(len(t))] * self.dim for t in input]
        if self.drop_one:
            vectors = vectors[:-1]
        return SimpleNamespace(embeddings=vectors, prompt_eval_count=10 * len(input))


def _embedder(client: FakeClient, **kwargs) -> OllamaEmbedder:
    embedder = OllamaEmbedder(model="test-model", host="http://localhost:11434", **kwargs)
    embedder._client = client
    return embedder


def test_documents_are_sent_in_batches():
    client = FakeClient()
    vectors = _embedder(client, batch_size=2).embed_documents(["a", "b", "c", "d", "e"])

    assert len(vectors) == 5
    assert [len(c) for c in client.calls] == [2, 2, 1]


def test_prefixes_are_added():
    client = FakeClient()
    embedder = _embedder(client, document_prefix="doc: ", query_prefix="q: ")
    embedder.embed_documents(["policy text"])
    embedder.embed_query("question")

    assert client.calls == [["doc: policy text"], ["q: question"]]


def test_token_usage_is_tracked():
    embedder = _embedder(FakeClient(), batch_size=2)
    embedder.embed_documents(["a", "b", "c"])
    assert embedder.tokens_used == 30


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        _embedder(FakeClient()).embed_documents(["fine", "   "])


def test_wrong_number_of_vectors_raises():
    with pytest.raises(EmbeddingError, match="expected 2"):
        _embedder(FakeClient(drop_one=True)).embed_documents(["a", "b"])


def test_missing_model_gives_pull_hint():
    client = FakeClient(error=ollama.ResponseError("model not found", status_code=404))
    with pytest.raises(EmbeddingError, match="ollama pull test-model"):
        _embedder(client).embed_query("hi")


def test_unreachable_server_gives_clear_message():
    client = FakeClient(error=httpx.ConnectError("refused"))
    with pytest.raises(EmbeddingError, match="is it running"):
        _embedder(client).embed_query("hi")


def test_dot_of_unit_vectors():
    assert dot([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert dot([1.0, 0.0], [0.0, 1.0]) == 0.0


# real model


@pytest.mark.ollama
@requires_ollama
def test_real_embeddings_are_normalised_and_meaningful():
    embedder = OllamaEmbedder.from_settings()
    leave, password = embedder.embed_documents([
        "Full-time employees are entitled to 28 working days of paid annual leave.",
        "Passwords must be at least 14 characters long.",
    ])
    query = embedder.embed_query("How many vacation days do I get?")

    assert len(leave) == 768
    assert math.isclose(math.sqrt(dot(leave, leave)), 1.0, abs_tol=1e-3)
    assert dot(query, leave) > dot(query, password)
