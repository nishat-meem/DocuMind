"""Search the index and print the retrieved passages.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.query_index "Can I work from home?"
    .\\.venv\\Scripts\\python.exe -m scripts.query_index "..." --top-k 3 --full
    .\\.venv\\Scripts\\python.exe -m scripts.query_index "..." --mode semantic --no-rerank
    .\\.venv\\Scripts\\python.exe -m scripts.query_index "..." --file travel_policy.pdf
    .\\.venv\\Scripts\\python.exe -m scripts.query_index            # run the fixed question set

Without --mode / --no-rerank the settings from .env are used (RETRIEVAL_MODE, RERANKER_MODEL).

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
from src.retrieval.reranker import RerankerError
from src.retrieval.retriever import MODES, Retriever, build_retriever
from src.retrieval.vector_store import StoredChunk, VectorStore, VectorStoreError


def format_scores(chunk: StoredChunk) -> str:
    parts = []
    if chunk.semantic_score is not None:
        parts.append(f"sim {chunk.semantic_score:.3f}")
    if chunk.keyword_score is not None:
        parts.append(f"bm25 {chunk.keyword_score:.2f}")
    if chunk.rerank_score is not None:
        parts.append(f"rerank {chunk.rerank_score:.2f}")
    return ", ".join(parts)


def print_results(question: str, results: list[StoredChunk], full: bool) -> None:
    print(f"\nQ: {question}")
    for rank, r in enumerate(results, start=1):
        text = r.text if full else r.text[:150].replace("\n", " ") + "..."
        print(f"  {rank}. {r.filename} p.{r.page_number}  ({format_scores(r)})  {r.chunk_id}")
        print(f"     {text}")


def check_filenames(store: VectorStore, filenames: list[str] | None) -> str | None:
    """Error message if a requested file isn't in the index."""
    if not filenames:
        return None
    known = store.filenames()
    unknown = [f for f in filenames if f not in known]
    if unknown:
        return f"not in the index: {', '.join(unknown)}. Indexed files: {', '.join(known)}"
    return None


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
            print(f"   {mark} {r.filename} p.{r.page_number}  ({format_scores(r)})  "
                  f"{r.text[:50].replace(chr(10), ' ')}...")

    n = len(SANITY_QUESTIONS)
    print(f"\nExpected page at rank 1: {top1}/{n}    within top {top_k}: {topk}/{n}")
    print(f"Retrieval latency: median {statistics.median(latencies):.0f} ms, max {max(latencies):.0f} ms "
          "(first query includes connecting to Ollama)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--full", action="store_true", help="print full chunk text")
    parser.add_argument("--mode", choices=MODES, help="override RETRIEVAL_MODE")
    parser.add_argument("--no-rerank", action="store_true", help="turn the reranker off")
    parser.add_argument("--file", action="append", help="only search this file (repeatable)")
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
    if error := check_filenames(store, args.file):
        print(f"[FAIL] {error}")
        return 1

    try:
        retriever = build_retriever(
            store, OllamaEmbedder.from_settings(), mode=args.mode,
            rerank=False if args.no_rerank else None, top_k=args.top_k,
        )
    except RerankerError as exc:
        print(f"[FAIL] {exc}")
        return 1
    print(f"Retrieval: {retriever.description}, top-{args.top_k}")
    try:
        if args.question:
            print_results(args.question, retriever.retrieve(args.question, filenames=args.file), args.full)
            timings = ", ".join(f"{k.removesuffix('_ms')} {v:.0f} ms" for k, v in retriever.last_timings.items())
            print(f"\n({timings})")
        else:
            run_question_set(retriever, args.top_k)
    except EmbeddingError as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
