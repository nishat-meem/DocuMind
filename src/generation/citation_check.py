"""Cheap checks that an answer's citations fit the sources they point to.

This does not prove an answer is right. It catches one common failure of
small models: quoting a number from one source but citing another.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from src.generation.prompts import CITATION_RE, extract_citations
from src.retrieval.vector_store import StoredChunk

_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")
_NUMBER = re.compile(r"\d+")


def cited_sentences(text: str) -> list[tuple[str, list[int]]]:
    """Split an answer into sentences, each with the source numbers it cites.

    A citation written after the full stop ("... per year. [1]") belongs to
    the sentence before it.
    """
    sentences: list[tuple[str, list[int]]] = []
    for part in _SENTENCE_END.split(text):
        part = part.strip()
        if not part:
            continue
        numbers = extract_citations(part)
        only_citations = not re.search(r"\w", CITATION_RE.sub("", part))
        if only_citations and sentences:
            prev_text, prev_numbers = sentences[-1]
            sentences[-1] = (f"{prev_text} {part}", prev_numbers + [n for n in numbers if n not in prev_numbers])
        else:
            sentences.append((part, numbers))
    return sentences


def unsupported_numbers(text: str, sources: Sequence[StoredChunk]) -> list[str]:
    """Describe each cited sentence that has a number missing from the cited pages.

    Users see citations as document + page, so a number counts as supported if
    it appears in any source shown from the same page, not just the cited chunk.
    """
    problems = []
    for sentence, numbers in cited_sentences(text):
        cited = [n for n in numbers if 1 <= n <= len(sources)]
        if not cited:
            continue
        pages = {(sources[n - 1].filename, sources[n - 1].page_number) for n in cited}
        available = set().union(
            *(_NUMBER.findall(s.text) for s in sources if (s.filename, s.page_number) in pages)
        )
        claimed = set(_NUMBER.findall(CITATION_RE.sub(" ", sentence)))
        missing = sorted(claimed - available, key=int)
        if missing:
            refs = ", ".join(f"[{n}]" for n in cited)
            short = sentence if len(sentence) <= 70 else sentence[:67] + "..."
            problems.append(f"{', '.join(missing)} not on the page cited by {refs}: \"{short}\"")
    return problems
