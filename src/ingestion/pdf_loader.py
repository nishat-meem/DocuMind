"""Validate PDF files and extract raw text page by page.

Text cleaning is done separately in document_processor.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"


class PDFLoadError(Exception):
    """Raised when a file can't be loaded as a PDF."""


@dataclass(frozen=True)
class RawPage:
    page_number: int  # 1-based
    text: str


@dataclass(frozen=True)
class RawDocument:
    doc_id: str
    filename: str
    source_path: Path
    page_count: int
    pages: list[RawPage]
    pdf_metadata: dict[str, str] = field(default_factory=dict)


def compute_doc_id(path: Path) -> str:
    """Short SHA-256 of the file contents.

    Based on content, not filename, so a renamed copy gets the same ID.
    """
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


def validate_pdf(path: Path, max_size_mb: int = 50) -> None:
    """Basic checks before handing the file to PyMuPDF."""
    if not path.exists():
        raise PDFLoadError(f"{path.name}: file does not exist")
    if not path.is_file():
        raise PDFLoadError(f"{path.name}: not a regular file")
    if path.suffix.lower() != ".pdf":
        raise PDFLoadError(f"{path.name}: expected a .pdf file, got '{path.suffix or 'no extension'}'")
    size = path.stat().st_size
    if size == 0:
        raise PDFLoadError(f"{path.name}: file is empty (0 bytes)")
    if size > max_size_mb * 1024 * 1024:
        raise PDFLoadError(f"{path.name}: file is {size / 1024 / 1024:.1f} MB, limit is {max_size_mb} MB")
    with path.open("rb") as fh:
        header = fh.read(1024)
    # some PDFs have junk bytes before the header
    if PDF_MAGIC not in header:
        raise PDFLoadError(f"{path.name}: not a PDF (missing %PDF- header)")


def load_pdf(path: str | Path, max_size_mb: int = 50) -> RawDocument:
    """Extract raw text from every page.

    If a single page fails, it's kept with empty text and a warning is logged.
    """
    path = Path(path)
    validate_pdf(path, max_size_mb)

    try:
        doc = pymupdf.open(path)
    except Exception as exc:  # PyMuPDF raises different types for broken files
        raise PDFLoadError(f"{path.name}: cannot be opened as a PDF ({exc})") from exc

    try:
        if doc.needs_pass:
            raise PDFLoadError(f"{path.name}: PDF is password-protected")
        if doc.page_count == 0:
            raise PDFLoadError(f"{path.name}: PDF has no pages (possibly corrupt)")

        pages: list[RawPage] = []
        for index in range(doc.page_count):
            page_number = index + 1
            try:
                # sort=True: reading order (top-to-bottom, left-to-right)
                text = doc[index].get_text("text", sort=True)
            except Exception as exc:
                logger.warning("%s page %d: text extraction failed (%s)", path.name, page_number, exc)
                text = ""
            pages.append(RawPage(page_number=page_number, text=text))

        metadata = {k: v for k, v in (doc.metadata or {}).items() if isinstance(v, str) and v}
        raw = RawDocument(
            doc_id=compute_doc_id(path),
            filename=path.name,
            source_path=path.resolve(),
            page_count=doc.page_count,
            pages=pages,
            pdf_metadata=metadata,
        )
    finally:
        doc.close()

    logger.info("Loaded %s: %d pages, doc_id=%s", raw.filename, raw.page_count, raw.doc_id)
    return raw
