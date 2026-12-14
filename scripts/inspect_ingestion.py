"""Ingest a folder of PDFs and print what was extracted.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_ingestion                 # data/samples
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_ingestion data\\raw        # another folder
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_ingestion --save          # also write JSON
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_ingestion --full          # full page text

--save writes one JSON file per document to data/processed/.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from src.config import settings
from src.ingestion.document_processor import ProcessedDocument, ingest_directory
from src.logging_utils import setup_logging

PREVIEW_CHARS = 240


def print_document(doc: ProcessedDocument, full: bool) -> None:
    print("=" * 78)
    print(f"{doc.filename}   (doc_id={doc.doc_id}, title={doc.title!r})")
    print(f"pages: {doc.page_count}   with text: {len(doc.pages)}   empty: {doc.empty_pages or 'none'}"
          f"   characters: {doc.char_count:,}")
    for page in doc.pages:
        body = page.text if full else page.text[:PREVIEW_CHARS].replace("\n", " ") + " ..."
        print(f"\n  --- page {page.page_number}  ({len(page.text):,} chars) ---")
        print(textwrap.indent(body if full else textwrap.fill(body, 74), "  "))


def save_document(doc: ProcessedDocument, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{Path(doc.filename).stem}.json"
    out_path.write_text(json.dumps(doc.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", type=Path, default=settings.sample_data_dir)
    parser.add_argument("--save", action="store_true", help="write JSON to the processed-data folder")
    parser.add_argument("--full", action="store_true", help="print full page text, not a preview")
    args = parser.parse_args()

    setup_logging()
    report = ingest_directory(args.directory, settings.max_pdf_size_mb)

    for doc in report.documents:
        print_document(doc, args.full)
        if args.save:
            print(f"\n  saved -> {save_document(doc, settings.processed_data_dir)}")

    print("=" * 78)
    print(f"Ingested: {len(report.documents)}   Failed: {len(report.failures)}"
          f"   Duplicates: {len(report.duplicates)}")
    for name, reason in report.failures.items():
        print(f"  [FAIL] {reason}")
    for name, original in report.duplicates.items():
        print(f"  [DUP ] {name} has the same content as {original}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
