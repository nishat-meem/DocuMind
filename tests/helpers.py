"""Test doubles and markers shared across test modules."""

from __future__ import annotations

import hashlib
import math
import re

import pytest

from src.config import load_settings
from src.generation.llm import LLMResponse


def _ollama_available() -> bool:
    try:
        import ollama

        ollama.Client(host=load_settings().ollama_host).list()
        return True
    except Exception:
        return False


requires_ollama = pytest.mark.skipif(not _ollama_available(), reason="Ollama server not reachable")


class FakeEmbedder:
    """Bag-of-words vectors via feature hashing. Deterministic and offline.

    Texts that share words get similar vectors, which is enough to test
    storage and ranking without a real model.
    """

    def __init__(self, dim: int = 128) -> None:
        self.dim = dim
        self.tokens_used = 0

    def _vector(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        words = re.findall(r"\w+", text.lower())
        for word in words:
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        self.tokens_used += len(words)
        norm = math.sqrt(sum(x * x for x in vec)) or 1.0
        return [x / norm for x in vec]

    def embed_documents(self, texts):
        return [self._vector(t) for t in texts]

    def embed_query(self, text):
        return self._vector(text)


class FakeLLM:
    """Returns a fixed reply (or raises `error`) and records the prompts it was given."""

    def __init__(self, reply: str, truncated: bool = False, error: Exception | None = None):
        self.reply = reply
        self.truncated = truncated
        self.error = error
        self.prompts: list[str] = []

    def chat(self, system: str, user: str) -> LLMResponse:
        if self.error:
            raise self.error
        self.prompts.append(user)
        return LLMResponse(self.reply, prompt_tokens=500, completion_tokens=20,
                           duration_ms=10.0, truncated=self.truncated)

    def unload(self) -> None:
        pass
