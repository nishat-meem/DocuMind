"""Question answering: retrieve passages, ask the LLM, check the citations."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from src.generation.citation_check import unsupported_numbers
from src.generation.llm import OllamaLLM
from src.generation.prompts import (
    NOT_FOUND,
    SYSTEM_PROMPT,
    build_user_prompt,
    extract_citations,
    is_not_found,
)
from src.logging_utils import fields
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import StoredChunk

logger = logging.getLogger(__name__)

SOURCE_ORDERS = ("score", "document")


@dataclass(frozen=True)
class Citation:
    number: int  # the [n] used in the answer text
    filename: str
    page_number: int
    chunk_id: str


@dataclass
class Answer:
    question: str
    text: str
    citations: list[Citation]
    sources: list[StoredChunk]  # everything shown to the model, cited or not
    abstained: bool
    abstain_reason: str = ""
    warnings: list[str] = field(default_factory=list)
    timings: dict[str, float] = field(default_factory=dict)  # milliseconds
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model_text: str = ""  # the LLM's raw reply, kept even when it is not used

    @property
    def total_ms(self) -> float:
        # llm_prompt_ms and llm_generation_ms are parts of llm_ms
        return sum(v for k, v in self.timings.items() if k not in ("llm_prompt_ms", "llm_generation_ms"))

    @property
    def cited_pages(self) -> list[tuple[str, int]]:
        pages: list[tuple[str, int]] = []
        for c in self.citations:
            if (c.filename, c.page_number) not in pages:
                pages.append((c.filename, c.page_number))
        return pages


class QuestionAnswerer:
    def __init__(
        self,
        retriever: Retriever,
        llm: OllamaLLM,
        top_k: int = 5,
        min_score: float = 0.5,
        source_order: str = "score",
    ) -> None:
        if source_order not in SOURCE_ORDERS:
            raise ValueError(f"source_order must be one of {SOURCE_ORDERS}")
        self.retriever = retriever
        self.llm = llm
        self.top_k = top_k
        self.min_score = min_score
        # "score": best passage first. "document": grouped by file, then page order.
        self.source_order = source_order

    def answer(self, question: str, filenames: Sequence[str] | None = None) -> Answer:
        sources = self.retriever.retrieve(question, self.top_k, filenames)
        timings = dict(self.retriever.last_timings)

        if not sources:
            return self._abstain(question, sources, timings, "the index returned no passages")
        # the threshold is on cosine similarity; BM25-only results have none, so no check
        similarities = [s.semantic_score for s in sources if s.semantic_score is not None]
        if similarities and max(similarities) < self.min_score:
            reason = (f"best passage similarity {max(similarities):.2f}, "
                      f"below the {self.min_score:.2f} threshold")
            return self._abstain(question, sources, timings, reason)

        if self.source_order == "document":
            sources = sorted(sources, key=lambda s: (s.filename, s.page_number, s.chunk_index))
        resp = self.llm.chat(SYSTEM_PROMPT, build_user_prompt(question, sources))
        timings["llm_ms"] = resp.duration_ms
        timings["llm_prompt_ms"] = resp.prompt_ms  # parts of llm_ms, not extra time
        timings["llm_generation_ms"] = resp.generation_ms

        warnings: list[str] = []
        citations: list[Citation] = []
        for n in extract_citations(resp.text):
            if 1 <= n <= len(sources):
                s = sources[n - 1]
                citations.append(Citation(n, s.filename, s.page_number, s.chunk_id))
            else:
                warnings.append(f"answer cites [{n}], but only {len(sources)} sources were given")

        text, reason = resp.text, ""
        if not citations:
            # an uncited reply can't be checked against the documents, so it isn't shown as an answer
            reason = (
                "the model found no answer in the sources"
                if is_not_found(resp.text)
                else "the model's reply had no valid citations"
            )
            text = NOT_FOUND
        else:
            # llama3.2 sometimes adds the not-found sentence after a real answer
            text = re.sub(re.escape(NOT_FOUND), "", text, flags=re.IGNORECASE).strip()
            warnings.extend(f"citation check: {p}" for p in unsupported_numbers(text, sources))
        if resp.truncated:
            warnings.append("answer was cut off at the token limit")
        abstained = bool(reason)

        answer = Answer(
            question=question,
            text=text,
            citations=citations,
            sources=sources,
            abstained=abstained,
            abstain_reason=reason,
            warnings=warnings,
            timings=timings,
            prompt_tokens=resp.prompt_tokens,
            completion_tokens=resp.completion_tokens,
            model_text=resp.text,
        )
        # question and answer text are not logged
        logger.info(
            "Answered in %.0f ms (%d prompt + %d completion tokens), %d citations, abstained=%s",
            answer.total_ms, resp.prompt_tokens, resp.completion_tokens,
            len(citations), abstained,
            extra=fields(event="answer", question_chars=len(question), sources=len(sources),
                         citations=len(citations), abstained=abstained, warnings=len(warnings),
                         prompt_tokens=resp.prompt_tokens, completion_tokens=resp.completion_tokens,
                         total_ms=answer.total_ms, timings_ms=timings),
        )
        for w in warnings:
            logger.warning(w)
        return answer

    def _abstain(
        self, question: str, sources: list[StoredChunk], timings: dict[str, float], reason: str
    ) -> Answer:
        logger.info(
            "Abstaining without calling the LLM: %s", reason,
            extra=fields(event="abstain", question_chars=len(question), sources=len(sources),
                         total_ms=sum(timings.values()), timings_ms=timings),
        )
        return Answer(
            question=question,
            text=NOT_FOUND,
            citations=[],
            sources=sources,
            abstained=True,
            abstain_reason=reason,
            timings=timings,
        )
