"""Index a folder of PDFs into the persistent ChromaDB store.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.build_index                 # data/samples
    .\\.venv\\Scripts\\python.exe -m scripts.build_index data\\raw
    .\\.venv\\Scripts\\python.exe -m scripts.build_index --reset         # start from an empty index

After indexing, every stored chunk is checked against its source page.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder
from src.indexing import index_directory, verify_index
from src.ingestion.document_processor import ingest_directory
from src.logging_utils import setup_logging
from src.retrieval.vector_store import VectorStore, VectorStoreError


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", type=Path, default=settings.sample_data_dir)
    parser.add_argument("--reset", action="store_true", help="delete the existing index first")
    args = parser.parse_args()

    setup_logging()
    try:
        store = VectorStore(settings.chroma_dir, settings.chroma_collection, settings.embedding_model)
    except VectorStoreError as exc:
        print(f"[FAIL] {exc}")
        return 1
    if args.reset:
        print(f"Resetting index ({store.count()} chunks)")
        store.reset()

    embedder = OllamaEmbedder.from_settings()
    try:
        report = index_directory(
            args.directory, embedder, store,
            settings.chunk_size, settings.chunk_overlap, settings.max_pdf_size_mb,
        )
    except EmbeddingError as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"\nIndexed {len(report.indexed)} document(s), {report.total_chunks} chunks, "
          f"{report.tokens:,} tokens in {report.seconds:.1f}s")
    if report.replaced_chunks:
        print(f"Replaced {report.replaced_chunks} chunks from earlier runs")
    for name, reason in report.failures.items():
        print(f"  [FAIL] {name}: {reason}")
    for name, original in report.duplicates.items():
        print(f"  [DUP ] {name} has the same content as {original}")

    print(f"\nIndex at {settings.chroma_dir} (collection '{settings.chroma_collection}'):")
    for doc_id, info in sorted(store.documents().items(), key=lambda x: x[1]["filename"]):
        print(f"  {info['filename']:<26} {doc_id}  {info['chunks']:>3} chunks  pages {sorted(info['pages'])}")
    print(f"  total: {store.count()} chunks")

    problems = verify_index(store, ingest_directory(args.directory, settings.max_pdf_size_mb).documents)
    if problems:
        print(f"\n[FAIL] {len(problems)} stored chunk(s) don't match a source page in {args.directory}:")
        for p in problems[:20]:
            print(f"  {p}")
        return 1
    print(f"\n[OK] all {store.count()} stored chunks match their source document, page and text")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
