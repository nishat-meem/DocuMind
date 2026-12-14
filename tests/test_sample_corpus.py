"""Ingestion checks against the sample PDFs in data/samples."""

from __future__ import annotations

import re

import pytest

from scripts.generate_sample_pdfs import DOCUMENTS, build_pdf
from src.config import settings
from src.ingestion.document_processor import ingest_directory

SAMPLE_FILES = {"employee_handbook.pdf", "it_security_policy.pdf", "travel_policy.pdf"}

# (file, page, phrase)
KNOWN_FACTS = [
    ("employee_handbook.pdf", 1, "Core hours are 10:00 to 15:00"),
    ("employee_handbook.pdf", 2, "28 working days of paid annual leave"),
    ("employee_handbook.pdf", 3, "up to two days per week"),
    ("employee_handbook.pdf", 3, "within 48 hours"),
    ("employee_handbook.pdf", 3, "within 60 days"),
    ("it_security_policy.pdf", 1, "at least 14 characters long"),
    ("it_security_policy.pdf", 2, "every quarter"),
    ("it_security_policy.pdf", 3, "within one hour of discovery"),
    ("travel_policy.pdf", 1, "EUR 0.30 per kilometre"),
    ("travel_policy.pdf", 2, "EUR 180 per night"),
    ("travel_policy.pdf", 3, "within 30 days after the end of the trip"),
]


@pytest.fixture(scope="module")
def corpus():
    if not settings.sample_data_dir.is_dir():
        pytest.skip("sample corpus missing; run: python -m scripts.generate_sample_pdfs")
    report = ingest_directory(settings.sample_data_dir)
    return {doc.filename: doc for doc in report.documents}, report


def _flatten(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_all_samples_ingested_without_errors(corpus):
    docs, report = corpus
    assert set(docs) == SAMPLE_FILES
    assert report.failures == {}
    for doc in docs.values():
        assert doc.page_count == 3
        assert doc.empty_pages == []


def test_each_page_footer_matches_its_page_number(corpus):
    """Footer says 'Page N of 3', so it should match the page number we stored."""
    docs, _ = corpus
    for doc in docs.values():
        for page in doc.pages:
            assert f"Page {page.page_number} of {doc.page_count}" in page.text


@pytest.mark.parametrize(("filename", "page_number", "phrase"), KNOWN_FACTS)
def test_known_fact_is_on_expected_page(corpus, filename, page_number, phrase):
    docs, _ = corpus
    pages = {p.page_number: _flatten(p.text) for p in docs[filename].pages}
    assert phrase in pages[page_number]
    assert all(phrase not in text for n, text in pages.items() if n != page_number)


def test_cleaned_corpus_has_no_ligatures(corpus):
    docs, _ = corpus
    assert all("ﬁ" not in p.text for d in docs.values() for p in d.pages)


def test_committed_samples_match_generator(tmp_path):
    """Catches PDFs that weren't regenerated after editing the generator."""
    for spec in DOCUMENTS:
        committed = settings.sample_data_dir / spec["filename"]
        assert build_pdf(spec, tmp_path).read_bytes() == committed.read_bytes(), (
            f"{spec['filename']} is out of date; run: python -m scripts.generate_sample_pdfs"
        )
