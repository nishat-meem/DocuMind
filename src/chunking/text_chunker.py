"""Split page text into overlapping fixed-size chunks.

Chunks never cross a page boundary, so each chunk has exactly one page number.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass

from src.ingestion.document_processor import ProcessedDocument

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    filename: str
    page_number: int
    chunk_index: int  # position within the document
    text: str
    start_char: int  # offsets into the cleaned page text
    end_char: int

    def metadata(self) -> dict[str, str | int]:
        """Flat metadata dict (ChromaDB only accepts scalar values)."""
        return {
            "doc_id": self.doc_id,
            "filename": self.filename,
            "page_number": self.page_number,
            "chunk_index": self.chunk_index,
            "start_char": self.start_char,
            "end_char": self.end_char,
        }


def split_text(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int]]:
    """Return (start, end) spans of at most chunk_size characters.

    Cuts are moved back to the nearest whitespace so words stay whole. A single
    word longer than chunk_size gets a hard cut.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not 0 <= overlap < chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    spans: list[tuple[int, int]] = []
    n = len(text)
    start = 0
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # last whitespace in text[start:end+1]; cutting there keeps words intact
            cut = max(text.rfind(" ", start, end + 1), text.rfind("\n", start, end + 1))
            if cut > start:
                end = cut

        s, e = _strip_span(text, start, end)
        if s < e:
            spans.append((s, e))
        if end >= n:
            break

        next_start = end - overlap
        # don't start the next chunk in the middle of a word
        while start < next_start < end and not text[next_start - 1].isspace():
            next_start += 1
        start = next_start if next_start > start else end
    return spans


def _strip_span(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def chunk_document(doc: ProcessedDocument, chunk_size: int, overlap: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in doc.pages:
        for start, end in split_text(page.text, chunk_size, overlap):
            index = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}-p{page.page_number}-c{index}",
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    page_number=page.page_number,
                    chunk_index=index,
                    text=page.text[start:end],
                    start_char=start,
                    end_char=end,
                )
            )
    logger.info("Chunked %s: %d pages -> %d chunks", doc.filename, len(doc.pages), len(chunks))
    return chunks


def chunk_documents(docs: Iterable[ProcessedDocument], chunk_size: int, overlap: int) -> list[Chunk]:
    return [chunk for doc in docs for chunk in chunk_document(doc, chunk_size, overlap)]
