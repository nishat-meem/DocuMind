"""Clean extracted text and keep track of where each page came from.

Each Page keeps doc_id, filename and page_number so answers can cite it.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.ingestion.pdf_loader import PDFLoadError, RawDocument, load_pdf

logger = logging.getLogger(__name__)

# control chars except \n and \t
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")
_HORIZONTAL_SPACE = re.compile(r"[ \t]+")
_EXCESS_NEWLINES = re.compile(r"\n{3,}")


class DocumentProcessingError(PDFLoadError):
    """The PDF opened but has no usable text."""


@dataclass(frozen=True)
class Page:
    doc_id: str
    filename: str
    page_number: int
    text: str


@dataclass
class ProcessedDocument:
    doc_id: str
    filename: str
    page_count: int
    pages: list[Page]  # non-empty pages only
    empty_pages: list[int] = field(default_factory=list)
    title: str | None = None

    @property
    def char_count(self) -> int:
        return sum(len(p.text) for p in self.pages)

    def to_dict(self) -> dict:
        return asdict(self) | {"char_count": self.char_count}


@dataclass
class IngestionReport:
    documents: list[ProcessedDocument] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)  # filename -> reason
    duplicates: dict[str, str] = field(default_factory=dict)  # filename -> original filename


def clean_text(text: str) -> str:
    """Normalise unicode and whitespace.

    Headers/footers and hyphenation are left as they are for now.
    """
    # NFKC fixes ligatures like 'ﬁ' and non-breaking spaces
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _CONTROL_CHARS.sub("", text)
    text = _HORIZONTAL_SPACE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _EXCESS_NEWLINES.sub("\n\n", text)
    return text.strip()


def process_document(raw: RawDocument) -> ProcessedDocument:
    """Clean each page and drop the empty ones. Raises if nothing is left."""
    pages: list[Page] = []
    empty: list[int] = []
    for raw_page in raw.pages:
        text = clean_text(raw_page.text)
        if text:
            pages.append(Page(raw.doc_id, raw.filename, raw_page.page_number, text))
        else:
            empty.append(raw_page.page_number)

    if empty:
        logger.warning(
            "%s: %d of %d pages have no extractable text: %s",
            raw.filename, len(empty), raw.page_count, empty,
        )
    if not pages:
        raise DocumentProcessingError(
            f"{raw.filename}: no extractable text on any page "
            "(it may be a scanned document; OCR is not supported yet)"
        )

    return ProcessedDocument(
        doc_id=raw.doc_id,
        filename=raw.filename,
        page_count=raw.page_count,
        pages=pages,
        empty_pages=empty,
        title=raw.pdf_metadata.get("title"),
    )


def ingest_file(path: str | Path, max_size_mb: int = 50) -> ProcessedDocument:
    """Load and clean one PDF. Raises PDFLoadError on failure."""
    return process_document(load_pdf(path, max_size_mb))


def ingest_directory(directory: str | Path, max_size_mb: int = 50) -> IngestionReport:
    """Ingest all PDFs in a folder.

    Failed files are collected in the report instead of stopping the run.
    Files with the same content are only ingested once.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Not a directory: {directory}")

    report = IngestionReport()
    seen: dict[str, str] = {}  # doc_id -> first filename
    files = sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() == ".pdf")
    logger.info("Found %d PDF file(s) in %s", len(files), directory)

    for path in files:
        try:
            document = ingest_file(path, max_size_mb)
        except PDFLoadError as exc:
            logger.error("Skipped %s", exc)
            report.failures[path.name] = str(exc)
            continue
        if document.doc_id in seen:
            logger.warning("Skipped %s: same content as %s", path.name, seen[document.doc_id])
            report.duplicates[path.name] = seen[document.doc_id]
            continue
        seen[document.doc_id] = path.name
        report.documents.append(document)

    logger.info(
        "Ingestion finished: %d ingested, %d failed, %d duplicate(s)",
        len(report.documents), len(report.failures), len(report.duplicates),
    )
    return report
