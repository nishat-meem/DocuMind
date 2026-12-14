from __future__ import annotations

import shutil

import pytest

from src.ingestion.pdf_loader import PDFLoadError, compute_doc_id, load_pdf


def test_extracts_every_page_with_one_based_numbers(make_pdf):
    path = make_pdf("policy.pdf", ["First page text", "Second page text", "Third page text"])
    raw = load_pdf(path)

    assert raw.filename == "policy.pdf"
    assert raw.page_count == 3
    assert [p.page_number for p in raw.pages] == [1, 2, 3]
    assert "Second page text" in raw.pages[1].text
    assert len(raw.doc_id) == 16


def test_doc_id_depends_on_content_not_filename(make_pdf, tmp_path):
    original = make_pdf("a.pdf", ["same content"])
    renamed = shutil.copy(original, tmp_path / "renamed.pdf")
    different = make_pdf("b.pdf", ["different content"])

    assert compute_doc_id(original) == compute_doc_id(renamed)
    assert compute_doc_id(original) != compute_doc_id(different)


def test_missing_file(tmp_path):
    with pytest.raises(PDFLoadError, match="does not exist"):
        load_pdf(tmp_path / "nope.pdf")


def test_wrong_extension(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(PDFLoadError, match="expected a .pdf"):
        load_pdf(path)


def test_empty_file(tmp_path):
    path = tmp_path / "empty.pdf"
    path.write_bytes(b"")
    with pytest.raises(PDFLoadError, match="empty"):
        load_pdf(path)


def test_non_pdf_content_with_pdf_extension(tmp_path):
    path = tmp_path / "fake.pdf"
    path.write_text("This is a plain text file pretending to be a PDF.")
    with pytest.raises(PDFLoadError, match="missing %PDF- header"):
        load_pdf(path)


def test_corrupt_pdf(tmp_path):
    path = tmp_path / "corrupt.pdf"
    path.write_bytes(b"%PDF-1.7\n" + b"\x00garbage\xff" * 200)
    with pytest.raises(PDFLoadError):
        load_pdf(path)


def test_password_protected_pdf(make_pdf):
    path = make_pdf("locked.pdf", ["secret text"], password="pw")
    with pytest.raises(PDFLoadError, match="password-protected"):
        load_pdf(path)


def test_file_over_size_limit(make_pdf):
    path = make_pdf("big.pdf", ["text"])
    with pytest.raises(PDFLoadError, match="limit is 0 MB"):
        load_pdf(path, max_size_mb=0)
