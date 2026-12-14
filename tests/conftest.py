"""Fixtures that build small test PDFs on the fly."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest


def write_pdf(path: Path, pages: list[str], password: str | None = None) -> Path:
    """One page per string. Empty string = blank page."""
    doc = pymupdf.open()
    for text in pages:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    if password:
        doc.save(path, encryption=pymupdf.PDF_ENCRYPT_AES_256, owner_pw="owner-" + password, user_pw=password)
    else:
        doc.save(path)
    doc.close()
    return path


@pytest.fixture
def make_pdf(tmp_path):
    """Usage: make_pdf("name.pdf", ["page 1 text", "", ...])"""

    def _make(name: str, pages: list[str], password: str | None = None) -> Path:
        return write_pdf(tmp_path / name, pages, password)

    return _make
