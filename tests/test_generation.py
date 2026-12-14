from __future__ import annotations

import logging
from types import SimpleNamespace

import httpx
import ollama
import pytest

from src.generation.citation_check import cited_sentences, unsupported_numbers
from src.generation.llm import LLMError, OllamaLLM
from src.generation.prompts import (
    NOT_FOUND,
    build_user_prompt,
    extract_citations,
    format_sources,
    is_not_found,
)
from src.retrieval.vector_store import StoredChunk


def _chunk(text: str, filename: str = "a.pdf", page: int = 1) -> StoredChunk:
    return StoredChunk(f"x-p{page}-c0", "x", filename, page, 0, 0, len(text), text, 0.7)


# prompt building


def test_sources_are_numbered_with_file_and_page():
    text = format_sources([_chunk("Leave is 28 days.", "hb.pdf", 2), _chunk("VPN is required.", "it.pdf", 3)])
    assert text.startswith("[1] hb.pdf, page 2\nLeave is 28 days.")
    assert "[2] it.pdf, page 3\nVPN is required." in text


def test_user_prompt_ends_with_question_and_source_range():
    prompt = build_user_prompt("  How many days?  ", [_chunk("a"), _chunk("b"), _chunk("c")])
    assert "Question: How many days?\n" in prompt
    assert prompt.rstrip().endswith("[1] to [3] above, with a citation after each fact.")


# citation parsing


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Leave is 28 days [1].", [1]),
        ("See [1, 3] and [2,3].", [1, 3, 2]),
        ("Twice [2] and again [2].", [2]),
        ("As [Source 4] says.", [4]),
        ("Both [Sources 1 and 2].", [1, 2]),
        ("Section [2.1] is not a citation, nor is [a].", []),
        ("No citations here.", []),
    ],
)
def test_extract_citations(text, expected):
    assert extract_citations(text) == expected


def test_not_found_ignores_case_and_punctuation():
    assert is_not_found(NOT_FOUND)
    assert is_not_found('"i could NOT find the answer in the provided documents"')
    assert not is_not_found("Leave is 28 days [1].")


# citation check


def test_citation_after_full_stop_belongs_to_previous_sentence():
    assert cited_sentences("Leave is 28 days. [1]\nAsk HR [2]. Then rest. [2, 3]") == [
        ("Leave is 28 days. [1]", [1]),
        ("Ask HR [2].", [2]),
        ("Then rest. [2, 3]", [2, 3]),
    ]


def test_number_from_the_cited_source_passes():
    sources = [_chunk("2.1 Password requirements. Passwords must be at least 14 characters long.")]
    assert unsupported_numbers("According to [1] 2.1, passwords need 14 characters.", sources) == []


def test_number_cited_to_the_wrong_source_is_flagged():
    # from a real llama3.2 answer: 60 days is in the handbook [1], not in [2]
    sources = [
        _chunk("Expenses must be submitted within 60 days.", "employee_handbook.pdf", 3),
        _chunk("Book through TripDesk 14 days in advance.", "travel_policy.pdf", 1),
    ]
    problems = unsupported_numbers("[2] states expenses must be submitted within 60 days.", sources)
    assert len(problems) == 1
    assert problems[0].startswith("60 not on the page cited by [2]")


def test_number_elsewhere_on_the_cited_page_passes():
    sources = [
        _chunk("2. Passwords and Authentication", "it.pdf", 1),
        _chunk("Passwords must be at least 14 characters long.", "it.pdf", 1),
        _chunk("Use 14 days notice.", "other.pdf", 1),
    ]
    assert unsupported_numbers("Passwords need 14 characters [1].", sources) == []
    assert unsupported_numbers("Passwords need 99 characters [1].", sources) != []


def test_sentence_without_citation_is_not_checked():
    assert unsupported_numbers("There are 99 problems.", [_chunk("nothing")]) == []


def test_number_in_any_of_several_cited_sources_passes():
    sources = [_chunk("one hour"), _chunk("within 48 hours")]
    assert unsupported_numbers("Report within 48 hours [1, 2].", sources) == []


# Ollama chat client


class FakeChatClient:
    def __init__(self, text="ok [1]", error=None, prompt_tokens=100, done_reason="stop"):
        self.text = text
        self.error = error
        self.prompt_tokens = prompt_tokens
        self.done_reason = done_reason
        self.calls = []

    def chat(self, model, messages, options=None):
        if self.error:
            raise self.error
        self.calls.append({"model": model, "messages": messages, "options": options})
        return SimpleNamespace(
            message=SimpleNamespace(content=f"  {self.text}\n"),
            prompt_eval_count=self.prompt_tokens,
            eval_count=7,
            prompt_eval_duration=2_000_000_000,  # nanoseconds
            eval_duration=500_000_000,
            done_reason=self.done_reason,
        )


    def generate(self, model, keep_alive=None):
        if self.error:
            raise self.error
        self.calls.append({"model": model, "keep_alive": keep_alive})


def _llm(client: FakeChatClient, **kwargs) -> OllamaLLM:
    llm = OllamaLLM(model="test-llm", host="http://127.0.0.1:11434", options={"num_gpu": 0}, **kwargs)
    llm._client = client
    return llm


def test_chat_sends_system_and_user_messages_with_options():
    client = FakeChatClient()
    resp = _llm(client, temperature=0, num_ctx=2048, max_tokens=50).chat("rules", "question")

    call = client.calls[0]
    assert [m["role"] for m in call["messages"]] == ["system", "user"]
    assert call["options"]["num_gpu"] == 0
    assert call["options"]["num_ctx"] == 2048
    assert call["options"]["num_predict"] == 50
    assert call["options"]["temperature"] == 0
    assert resp.text == "ok [1]"
    assert (resp.prompt_tokens, resp.completion_tokens) == (100, 7)
    assert (resp.prompt_ms, resp.generation_ms) == (2000.0, 500.0)
    assert not resp.truncated


def test_unload_sets_keep_alive_zero():
    client = FakeChatClient()
    _llm(client).unload()
    assert client.calls == [{"model": "test-llm", "keep_alive": 0}]


def test_unload_failure_is_not_fatal():
    _llm(FakeChatClient(error=httpx.ConnectError("refused"))).unload()


def test_hitting_max_tokens_marks_reply_truncated():
    assert _llm(FakeChatClient(done_reason="length")).chat("s", "u").truncated


def test_full_context_window_logs_warning(caplog):
    with caplog.at_level(logging.WARNING):
        _llm(FakeChatClient(prompt_tokens=4096), num_ctx=4096).chat("s", "u")
    assert "probably cut" in caplog.text


@pytest.mark.parametrize(
    "error, message",
    [
        (ollama.ResponseError("model not found", status_code=404), "ollama pull test-llm"),
        (httpx.ConnectError("refused"), "is it running"),
        (httpx.ReadTimeout("slow"), "timeout"),
    ],
)
def test_chat_errors_become_llm_errors(error, message):
    with pytest.raises(LLMError, match=message):
        _llm(FakeChatClient(error=error)).chat("s", "u")
