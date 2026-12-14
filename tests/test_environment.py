"""Smoke tests for config and the core libraries.

Ollama tests are skipped if the server isn't running.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import check_environment as env
from src.config import PROJECT_ROOT, load_settings


def _ollama_available() -> bool:
    try:
        import ollama

        ollama.Client(host=load_settings().ollama_host).list()
        return True
    except Exception:
        return False


requires_ollama = pytest.mark.skipif(not _ollama_available(), reason="Ollama server not reachable")


def test_settings_paths_are_absolute_and_inside_project():
    s = load_settings()
    for path in (s.raw_data_dir, s.sample_data_dir, s.processed_data_dir, s.chroma_dir):
        assert isinstance(path, Path)
        assert path.is_absolute()
        assert PROJECT_ROOT in path.parents


def test_settings_read_environment_variables(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "some-other-model")
    assert load_settings().llm_model == "some-other-model"


def test_num_gpu_option(monkeypatch):
    monkeypatch.setenv("OLLAMA_NUM_GPU", "0")
    assert load_settings().ollama_options() == {"num_gpu": 0}
    monkeypatch.setenv("OLLAMA_NUM_GPU", "")
    assert load_settings().ollama_options() == {}


def test_pymupdf_round_trip():
    assert "re-read" in env.check_pymupdf()


def test_chromadb_round_trip():
    assert "queried" in env.check_chromadb()


@pytest.mark.ollama
@requires_ollama
def test_ollama_models_installed():
    env.check_ollama_models()


@pytest.mark.ollama
@requires_ollama
def test_embedding_returns_vector():
    assert "vector dimension" in env.check_embedding()
