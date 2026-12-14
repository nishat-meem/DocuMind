"""Search the index and print the retrieved passages.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.query_index "Can I work from home?"
    .\\.venv\\Scripts\\python.exe -m scripts.query_index "..." --top-k 3 --full
    .\\.venv\\Scripts\\python.exe -m scripts.query_index            # run the fixed question set

Build the index first with scripts.build_index.
"""

from __future__ import annotations

import argparse
import statistics
import sys

from scripts.inspect_chunks import SANITY_QUESTIONS
from src.config import settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder
from src.logging_utils import setup_logging
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import StoredChunk, VectorStore, VectorStoreError


def print_results(question: str, results: list[StoredChunk], full: bool) -> None:
    print(f"\nQ: {question}")
    for rank, r in enumerate(results, start=1):
        text = r.text if full else r.text[:150].replace("\n", " ") + "..."
        print(f"  {rank}. [{r.score:.3f}] {r.filename} p.{r.page_number}  ({r.chunk_id})")
        print(f"     {text}")


def run_question_set(retriever: Retriever, top_k: int) -> None:
    top1 = topk = 0
    latencies = []
    for question, expected in SANITY_QUESTIONS.items():
        results = retriever.retrieve(question, top_k)
        latencies.append(sum(retriever.last_timings.values()))
        pages = [(r.filename, r.page_number) for r in results]
        hit1 = pages[0] in expected
        hitk = any(p in expected for p in pages)
        top1 += hit1
        topk += hitk
        rank = next((i for i, p in enumerate(pages, start=1) if p in expected), None)
        print(f"\n[{'OK' if hit1 else 'MISS':4}] {question}   (first expected page at rank {rank})")
        for r in results:
            mark = "*" if (r.filename, r.page_number) in expected else " "
            print(f"   {mark} [{r.score:.3f}] {r.filename} p.{r.page_number}  "
                  f"{r.text[:70].replace(chr(10), ' ')}...")

    n = len(SANITY_QUESTIONS)
    print(f"\nExpected page at rank 1: {top1}/{n}    within top {top_k}: {topk}/{n}")
    print(f"Retrieval latency: median {statistics.median(latencies):.0f} ms, max {max(latencies):.0f} ms "
          "(first query includes connecting to Ollama)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--full", action="store_true", help="print full chunk text")
    args = parser.parse_args()

    setup_logging("WARNING")
    try:
        store = VectorStore(settings.chroma_dir, settings.chroma_collection, settings.embedding_model)
    except VectorStoreError as exc:
        print(f"[FAIL] {exc}")
        return 1
    if store.count() == 0:
        print("The index is empty. Run: .\\.venv\\Scripts\\python.exe -m scripts.build_index")
        return 1

    retriever = Retriever(OllamaEmbedder.from_settings(), store, args.top_k)
    try:
        if args.question:
            print_results(args.question, retriever.retrieve(args.question), args.full)
            print(f"\n({retriever.last_timings['embed_ms']:.0f} ms embed, "
                  f"{retriever.last_timings['search_ms']:.0f} ms search)")
        else:
            run_question_set(retriever, args.top_k)
    except EmbeddingError as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
