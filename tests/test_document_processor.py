from __future__ import annotations

import shutil

import pytest

from src.ingestion.document_processor import (
    DocumentProcessingError,
    clean_text,
    ingest_directory,
    ingest_file,
)

# clean_text


def test_clean_text_replaces_ligatures_and_nonbreaking_spaces():
    assert clean_text("country-speciﬁc rates") == "country-specific rates"


def test_clean_text_normalises_whitespace_but_keeps_line_breaks():
    raw = "  Line one   with\tspaces  \r\nLine two\n\n\n\n\nLine three\x0c  "
    assert clean_text(raw) == "Line one with spaces\nLine two\n\nLine three"


def test_clean_text_keeps_content_and_punctuation():
    text = "Max. EUR 150 per night (Munich: EUR 180); see section 4.2 - remote work."
    assert clean_text(text) == text


def test_clean_text_is_idempotent():
    raw = "aﬁ  b\n\n\n\nc"
    assert clean_text(clean_text(raw)) == clean_text(raw)


# ingest_file


def test_pages_carry_provenance(make_pdf):
    doc = ingest_file(make_pdf("handbook.pdf", ["Leave rules", "Remote work rules"]))

    assert doc.filename == "handbook.pdf"
    for page in doc.pages:
        assert page.doc_id == doc.doc_id
        assert page.filename == "handbook.pdf"
    assert [(p.page_number, p.text) for p in doc.pages] == [(1, "Leave rules"), (2, "Remote work rules")]


def test_blank_page_is_recorded_and_original_numbering_kept(make_pdf):
    doc = ingest_file(make_pdf("gap.pdf", ["Page one", "", "Page three"]))

    assert doc.page_count == 3
    assert doc.empty_pages == [2]
    # page 3 has to stay page 3, otherwise citations are wrong
    assert [p.page_number for p in doc.pages] == [1, 3]


def test_document_without_any_text_is_rejected(make_pdf):
    with pytest.raises(DocumentProcessingError, match="no extractable text"):
        ingest_file(make_pdf("scan.pdf", ["", ""]))


# ingest_directory


def test_directory_ingestion_continues_past_failures(make_pdf, tmp_path):
    good = make_pdf("good.pdf", ["Valid policy text"])
    shutil.copy(good, tmp_path / "good_copy.pdf")
    make_pdf("blank.pdf", [""])
    (tmp_path / "fake.pdf").write_text("not a pdf")
    (tmp_path / "readme.txt").write_text("should be ignored")

    report = ingest_directory(tmp_path)

    assert [d.filename for d in report.documents] == ["good.pdf"]
    assert set(report.failures) == {"blank.pdf", "fake.pdf"}
    assert report.duplicates == {"good_copy.pdf": "good.pdf"}


def test_missing_directory_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        ingest_directory(tmp_path / "does_not_exist")
