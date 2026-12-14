from __future__ import annotations

import pytest

from src.answering import QuestionAnswerer
from src.config import settings
from src.embeddings.embedding_model import OllamaEmbedder
from src.generation.llm import LLMResponse, OllamaLLM
from src.generation.prompts import NOT_FOUND
from src.indexing import index_directory
from src.retrieval.retriever import Retriever, build_retriever
from src.retrieval.vector_store import VectorStore
from tests.helpers import FakeEmbedder, requires_ollama


class FakeLLM:
    """Returns a fixed reply and records the prompts it was given."""

    def __init__(self, reply: str, truncated: bool = False):
        self.reply = reply
        self.truncated = truncated
        self.prompts: list[str] = []

    def chat(self, system: str, user: str) -> LLMResponse:
        self.prompts.append(user)
        return LLMResponse(self.reply, prompt_tokens=500, completion_tokens=20,
                           duration_ms=10.0, truncated=self.truncated)


@pytest.fixture
def retriever(tmp_path):
    store = VectorStore(tmp_path / "db", "test_chunks", "fake-model")
    embedder = FakeEmbedder()
    index_directory(settings.sample_data_dir, embedder, store, 800, 150)
    return Retriever(embedder, store)


def _qa(retriever, reply: str, min_score: float = 0.0, **llm_kwargs):
    llm = FakeLLM(reply, **llm_kwargs)
    return QuestionAnswerer(retriever, llm, top_k=3, min_score=min_score), llm


QUESTION = "How many days of annual leave do full-time employees get?"


def test_citations_map_to_the_sources_shown(retriever):
    qa, llm = _qa(retriever, "First fact [1]. Second fact [3].")
    answer = qa.answer(QUESTION)

    assert not answer.abstained
    assert [c.number for c in answer.citations] == [1, 3]
    for c in answer.citations:
        source = answer.sources[c.number - 1]
        assert (c.filename, c.page_number, c.chunk_id) == (source.filename, source.page_number, source.chunk_id)
    assert len(llm.prompts) == 1
    assert answer.sources[0].text in llm.prompts[0]
    assert set(answer.timings) == {"embed_ms", "search_ms", "llm_ms", "llm_prompt_ms", "llm_generation_ms"}
    assert answer.total_ms == sum(answer.timings[k] for k in ("embed_ms", "search_ms", "llm_ms"))
    assert (answer.prompt_tokens, answer.completion_tokens) == (500, 20)


def test_low_retrieval_score_abstains_without_calling_llm(retriever):
    qa, llm = _qa(retriever, "should not be used [1]", min_score=0.99)
    answer = qa.answer(QUESTION)

    assert answer.abstained
    assert answer.text == NOT_FOUND
    assert "below the 0.99 threshold" in answer.abstain_reason
    assert "similarity" in answer.abstain_reason
    assert llm.prompts == []
    assert answer.sources  # still returned, so a caller can show what was found


def test_empty_index_abstains(tmp_path):
    store = VectorStore(tmp_path / "db", "empty_chunks", "fake-model")
    qa = QuestionAnswerer(Retriever(FakeEmbedder(), store), FakeLLM("x [1]"))
    answer = qa.answer(QUESTION)
    assert answer.abstained
    assert "no passages" in answer.abstain_reason


def test_not_found_reply_is_an_abstention(retriever):
    answer = _qa(retriever, NOT_FOUND)[0].answer(QUESTION)
    assert answer.abstained
    assert answer.citations == []
    assert answer.abstain_reason == "the model found no answer in the sources"


def test_uncited_reply_is_not_shown_as_an_answer(retriever):
    reply = "There is no mention of a dress code in the provided documents."
    answer = _qa(retriever, reply)[0].answer("Is there a dress code?")

    assert answer.abstained
    assert answer.text == NOT_FOUND
    assert answer.model_text == reply
    assert "no valid citations" in answer.abstain_reason


def test_citation_to_unknown_source_is_reported(retriever):
    answer = _qa(retriever, "Fact [1]. Made up [7].")[0].answer(QUESTION)
    assert [c.number for c in answer.citations] == [1]
    assert any("cites [7]" in w for w in answer.warnings)


def test_only_unknown_citations_means_abstain(retriever):
    answer = _qa(retriever, "Made up [7].")[0].answer(QUESTION)
    assert answer.abstained


def test_trailing_not_found_sentence_is_removed_from_real_answer(retriever):
    answer = _qa(retriever, f"Rule one [1].\n\n{NOT_FOUND}")[0].answer(QUESTION)
    assert not answer.abstained
    assert answer.text == "Rule one [1]."
    assert NOT_FOUND in answer.model_text


def test_number_missing_from_cited_source_gives_warning(retriever):
    answer = _qa(retriever, "You get 987654 days of leave [1].")[0].answer(QUESTION)
    assert any(w.startswith("citation check: 987654 not on the page cited by [1]") for w in answer.warnings)


def test_truncated_reply_gives_warning(retriever):
    answer = _qa(retriever, "Fact [1].", truncated=True)[0].answer(QUESTION)
    assert "answer was cut off at the token limit" in answer.warnings


def test_document_order_groups_sources_and_keeps_citations_consistent(retriever):
    llm = FakeLLM("Fact [1].")
    qa = QuestionAnswerer(retriever, llm, top_k=5, min_score=0.0, source_order="document")
    answer = qa.answer("password hotel leave")

    keys = [(s.filename, s.page_number, s.chunk_index) for s in answer.sources]
    assert keys == sorted(keys)
    # [1] in the prompt is the first source in the new order
    assert llm.prompts[0].index(answer.sources[0].text) < llm.prompts[0].index(answer.sources[1].text)
    assert answer.citations[0].chunk_id == answer.sources[0].chunk_id


def test_unknown_source_order_rejected(retriever):
    with pytest.raises(ValueError):
        QuestionAnswerer(retriever, FakeLLM("x"), source_order="random")


def test_cited_pages_are_unique_and_ordered(retriever):
    answer = _qa(retriever, "A [2]. B [1]. C [2].")[0].answer(QUESTION)
    expected = []
    for n in (2, 1):
        page = (answer.sources[n - 1].filename, answer.sources[n - 1].page_number)
        if page not in expected:
            expected.append(page)
    assert answer.cited_pages == expected


# real models (slow on CPU: about 25 s per question)


@pytest.fixture(scope="module")
def real_qa(tmp_path_factory):
    store = VectorStore(tmp_path_factory.mktemp("db"), "test_chunks", settings.embedding_model)
    embedder = OllamaEmbedder.from_settings()
    index_directory(settings.sample_data_dir, embedder, store, settings.chunk_size, settings.chunk_overlap)
    retriever = build_retriever(store, embedder)  # the configured default, e.g. hybrid + rerank
    return QuestionAnswerer(retriever, OllamaLLM.from_settings(), settings.retrieval_top_k,
                            settings.min_relevance_score)


@pytest.mark.ollama
@requires_ollama
def test_real_answer_cites_the_right_page(real_qa):
    answer = real_qa.answer(QUESTION)
    assert not answer.abstained
    assert "28" in answer.text
    assert ("employee_handbook.pdf", 2) in answer.cited_pages


@pytest.mark.ollama
@requires_ollama
def test_real_out_of_scope_question_abstains(real_qa):
    assert real_qa.answer("What is the capital of France?").abstained
