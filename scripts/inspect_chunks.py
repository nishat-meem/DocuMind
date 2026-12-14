"""Chunk a folder of PDFs, print stats, and optionally embed the chunks.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_chunks                    # chunk stats only
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_chunks --show 5           # print 5 chunks
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_chunks --size 500 --overlap 100
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_chunks --embed            # embed + sanity check
    .\\.venv\\Scripts\\python.exe -m scripts.inspect_chunks --embed --compare-prefixes

The sanity check embeds a few paraphrased questions and shows which chunks
come out closest. It's a quick smoke test, not an evaluation.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

from src.chunking.text_chunker import Chunk, chunk_documents
from src.config import settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder, dot
from src.ingestion.document_processor import ingest_directory
from src.logging_utils import setup_logging

# question -> acceptable (filename, page) answers
SANITY_QUESTIONS: dict[str, set[tuple[str, int]]] = {
    "How many vacation days do I get per year?": {("employee_handbook.pdf", 2)},
    "Am I allowed to work from home?": {("employee_handbook.pdf", 3)},
    "How long does my password need to be?": {("it_security_policy.pdf", 1)},
    "What should I do if my laptop is stolen?": {
        ("it_security_policy.pdf", 3),
        ("employee_handbook.pdf", 3),
    },
    "How much can I spend on a hotel in Munich?": {("travel_policy.pdf", 2)},
    "Can I book a business class flight?": {("travel_policy.pdf", 1)},
    "What is the deadline for handing in travel receipts?": {
        ("travel_policy.pdf", 3),
        ("employee_handbook.pdf", 3),
    },
}


def print_stats(chunks: list[Chunk]) -> None:
    by_file: dict[str, list[Chunk]] = {}
    for c in chunks:
        by_file.setdefault(c.filename, []).append(c)
    print(f"\n{'file':<26}{'chunks':>7}{'min':>7}{'avg':>7}{'max':>7}   (chars)")
    for name, items in [*by_file.items(), ("TOTAL", chunks)]:
        sizes = [len(c.text) for c in items]
        print(f"{name:<26}{len(items):>7}{min(sizes):>7}{statistics.mean(sizes):>7.0f}{max(sizes):>7}")


def print_chunks(chunks: list[Chunk], limit: int) -> None:
    for c in chunks[:limit]:
        print(f"\n--- {c.chunk_id}  ({c.filename} p.{c.page_number}, chars {c.start_char}-{c.end_char}) ---")
        print(c.text)


def sanity_check(embedder: OllamaEmbedder, chunks: list[Chunk], label: str) -> int:
    start = time.perf_counter()
    vectors = embedder.embed_documents([c.text for c in chunks])
    elapsed = time.perf_counter() - start
    print(f"\n[{label}] embedded {len(vectors)} chunks, dim {len(vectors[0])}, "
          f"{embedder.tokens_used:,} tokens, {elapsed:.1f}s ({elapsed / len(vectors) * 1000:.0f} ms/chunk)")

    hits = 0
    for question, expected in SANITY_QUESTIONS.items():
        q = embedder.embed_query(question)
        ranked = sorted(zip(chunks, (dot(q, v) for v in vectors)), key=lambda x: x[1], reverse=True)[:3]
        top = ranked[0][0]
        ok = (top.filename, top.page_number) in expected
        hits += ok
        print(f"  [{'OK' if ok else 'MISS':4}] {question}")
        for chunk, score in ranked:
            print(f"         {score:.3f}  {chunk.filename} p.{chunk.page_number}  "
                  f"{chunk.text[:60].replace(chr(10), ' ')}...")
    print(f"  top-1 on expected page: {hits}/{len(SANITY_QUESTIONS)}")
    return hits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", nargs="?", type=Path, default=settings.sample_data_dir)
    parser.add_argument("--size", type=int, default=settings.chunk_size)
    parser.add_argument("--overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--show", type=int, default=0, help="print the first N chunks")
    parser.add_argument("--embed", action="store_true", help="embed chunks and run the sanity check")
    parser.add_argument("--compare-prefixes", action="store_true", help="also run without task prefixes")
    args = parser.parse_args()

    setup_logging()
    report = ingest_directory(args.directory, settings.max_pdf_size_mb)
    chunks = chunk_documents(report.documents, args.size, args.overlap)
    print(f"\nchunk_size={args.size}  overlap={args.overlap}")
    print_stats(chunks)
    print_chunks(chunks, args.show)

    if args.embed:
        embedder = OllamaEmbedder.from_settings()
        try:
            sanity_check(embedder, chunks, f"prefixes {embedder.document_prefix!r} / {embedder.query_prefix!r}")
            if args.compare_prefixes:
                plain = OllamaEmbedder.from_settings(
                    replace(settings, embed_document_prefix="", embed_query_prefix="")
                )
                sanity_check(plain, chunks, "no prefixes")
        except EmbeddingError as exc:
            print(f"\n[FAIL] {exc}")
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
