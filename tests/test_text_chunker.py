from __future__ import annotations

import pytest

from src.chunking.text_chunker import chunk_document, chunk_documents, split_text
from src.config import settings
from src.ingestion.document_processor import Page, ProcessedDocument, ingest_directory

LOREM = " ".join(f"word{i}" for i in range(400))  # ~3,000 chars, no punctuation


def _doc(*page_texts: str, doc_id: str = "abc123") -> ProcessedDocument:
    pages = [Page(doc_id, "test.pdf", n, t) for n, t in enumerate(page_texts, start=1)]
    return ProcessedDocument(doc_id=doc_id, filename="test.pdf", page_count=len(pages), pages=pages)


# split_text


def test_short_text_is_one_chunk():
    assert split_text("Just a short page.", 800, 150) == [(0, 18)]


def test_chunks_respect_max_size():
    spans = split_text(LOREM, 200, 50)
    assert len(spans) > 1
    assert all(e - s <= 200 for s, e in spans)


def test_words_are_not_cut():
    for s, e in split_text(LOREM, 200, 50):
        assert s == 0 or LOREM[s - 1] == " "
        assert e == len(LOREM) or LOREM[e] == " "


def test_consecutive_chunks_overlap():
    spans = split_text(LOREM, 200, 50)
    for (s1, e1), (s2, _) in zip(spans, spans[1:]):
        assert s2 < e1, "next chunk should start inside the previous one"
        assert e1 - s2 <= 50


def test_zero_overlap_gives_no_shared_text():
    spans = split_text(LOREM, 200, 0)
    for (_, e1), (s2, _) in zip(spans, spans[1:]):
        assert s2 >= e1


def test_every_word_is_covered():
    spans = split_text(LOREM, 200, 50)
    covered = " ".join(LOREM[s:e] for s, e in spans).split()
    assert set(covered) == set(LOREM.split())


def test_word_longer_than_chunk_gets_hard_cut():
    spans = split_text("x" * 500, 200, 50)
    assert all(e - s <= 200 for s, e in spans)
    assert spans[-1][1] == 500


def test_surrounding_whitespace_is_trimmed():
    text = "   first part   \n\n   second part   "
    for s, e in split_text(text, 15, 0):
        assert text[s:e] == text[s:e].strip()


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_parameters(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


# chunk_document


def test_chunks_keep_page_metadata_and_offsets():
    doc = _doc("Page one text.", LOREM)
    chunks = chunk_document(doc, 200, 50)

    assert chunks[0].page_number == 1
    assert {c.page_number for c in chunks[1:]} == {2}
    for c in chunks:
        assert c.doc_id == "abc123"
        assert c.filename == "test.pdf"
        assert doc.pages[c.page_number - 1].text[c.start_char : c.end_char] == c.text


def test_chunks_do_not_cross_pages():
    chunks = chunk_document(_doc("alpha " * 50, "beta " * 50), 120, 20)
    for c in chunks:
        words = set(c.text.split())
        assert words == {"alpha"} or words == {"beta"}


def test_chunk_ids_are_unique_and_stable():
    doc = _doc(LOREM, LOREM)
    first = [c.chunk_id for c in chunk_document(doc, 200, 50)]
    second = [c.chunk_id for c in chunk_document(doc, 200, 50)]
    assert first == second
    assert len(set(first)) == len(first)
    assert first[0] == "abc123-p1-c0"


def test_chunk_index_runs_across_the_whole_document():
    chunks = chunk_document(_doc(LOREM, LOREM), 200, 50)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_metadata_has_only_scalar_values():
    chunk = chunk_document(_doc("Some text."), 800, 150)[0]
    assert all(isinstance(v, (str, int, float, bool)) for v in chunk.metadata().values())


# sample corpus


def test_sample_corpus_chunks():
    if not settings.sample_data_dir.is_dir():
        pytest.skip("sample corpus missing")
    docs = ingest_directory(settings.sample_data_dir).documents
    chunks = chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)

    assert len(chunks) >= len(docs)
    assert all(len(c.text) <= settings.chunk_size for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    # every page of every document produced at least one chunk
    assert {(c.filename, c.page_number) for c in chunks} == {
        (d.filename, p.page_number) for d in docs for p in d.pages
    }
