"""Prompt text for grounded answers, and parsing of the model's reply."""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.retrieval.vector_store import StoredChunk

NOT_FOUND = "I could not find the answer in the provided documents."

SYSTEM_PROMPT = f"""You answer questions about company documents. You may only use the numbered sources given with the question.

Rules:
1. Use only facts stated in the sources. Do not use outside knowledge and do not guess.
2. Put the source number in square brackets after each fact, for example [2]. Only cite a source that states that fact.
3. If the sources do not answer the question, reply with exactly this sentence and nothing else: {NOT_FOUND}
4. The sources come from different documents, and two documents sometimes set different rules for the same thing, such as different deadlines. In that case give the rule from each document with its citation and say that the documents differ.
5. If the sources answer only part of the question, answer that part and say which part is not covered.
6. Keep the answer short, at most four sentences."""

# [1]  [1, 3]  [1,3]  [Source 2]  [Sources 1 and 2]
CITATION_RE = re.compile(r"\[(?:sources?\s*)?(\d+(?:\s*(?:,|and)\s*\d+)*)\]", re.IGNORECASE)


def format_sources(chunks: Sequence[StoredChunk]) -> str:
    blocks = [
        f"[{n}] {c.filename}, page {c.page_number}\n{c.text}"
        for n, c in enumerate(chunks, start=1)
    ]
    return "\n\n".join(blocks)


def build_user_prompt(question: str, chunks: Sequence[StoredChunk]) -> str:
    # question and instruction go last; small models follow them better there
    n = len(chunks)
    return (
        f"Sources:\n\n{format_sources(chunks)}\n\n"
        f"Question: {question.strip()}\n\n"
        f"Answer using only sources [1] to [{n}] above, with a citation after each fact."
    )


def extract_citations(text: str) -> list[int]:
    """Source numbers cited in the text, in order of first appearance."""
    numbers: list[int] = []
    for match in CITATION_RE.finditer(text):
        for part in re.split(r"\s*(?:,|and)\s*", match.group(1)):
            n = int(part)
            if n not in numbers:
                numbers.append(n)
    return numbers


def _normalise(text: str) -> str:
    text = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip()


def is_not_found(text: str) -> bool:
    """True if the reply contains the not-found sentence (ignoring case and punctuation)."""
    return _normalise(NOT_FOUND) in _normalise(text)
