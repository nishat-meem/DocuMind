"""Compare retrieval methods on the labelled question set.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.compare_retrieval
    .\\.venv\\Scripts\\python.exe -m scripts.compare_retrieval --details     # ranks per question
    .\\.venv\\Scripts\\python.exe -m scripts.compare_retrieval --no-rerank
    .\\.venv\\Scripts\\python.exe -m scripts.compare_retrieval --save data/eval/results/retrieval.json

Uses the index in chroma_db/ (build it with scripts.build_index).
Metrics are page level and only count answerable questions:
  hit@1   a relevant page is ranked first
  hit@k   a relevant page is in the top k
  all@k   every relevant page is in the top k (matters for multi-doc and conflict questions)
  MRR     mean of 1 / rank of the first relevant page
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from src.config import PROJECT_ROOT, settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder
from src.evaluation.retrieval_metrics import QuestionResult, load_questions, summarize
from src.indexing import index_directory
from src.logging_utils import setup_logging
from src.retrieval.reranker import CrossEncoderReranker, RerankerError
from src.retrieval.retriever import Retriever
from src.retrieval.vector_store import VectorStore, VectorStoreError

QUESTIONS_FILE = PROJECT_ROOT / "data" / "eval" / "questions.json"
DEFAULT_RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"  # used when RERANKER_MODEL is empty


def run(retriever: Retriever, questions, top_k: int) -> list[QuestionResult]:
    results = []
    for q in questions:
        start = time.perf_counter()
        chunks = retriever.retrieve(q.question, top_k)
        latency = (time.perf_counter() - start) * 1000
        sims = [c.semantic_score for c in chunks if c.semantic_score is not None]
        results.append(QuestionResult(
            q, tuple((c.filename, c.page_number) for c in chunks), max(sims) if sims else None, latency
        ))
    return results


def short(page) -> str:
    names = {"employee_handbook.pdf": "HB", "it_security_policy.pdf": "IT", "travel_policy.pdf": "TR"}
    return f"{names.get(page[0], page[0])}{page[1]}"


def print_summary(all_results: dict[str, list[QuestionResult]], top_k: int) -> None:
    print(f"\n{'method':<18} {'hit@1':>6} {'hit@' + str(top_k):>6} {'all@' + str(top_k):>6} {'MRR':>6} {'median ms':>10}")
    for name, results in all_results.items():
        s = summarize(results)
        print(f"{name:<18} {s.hit_at_1:>6.0%} {s.hit_at_k:>6.0%} {s.all_relevant_at_k:>6.0%} "
              f"{s.mrr:>6.2f} {s.median_latency_ms:>10.0f}")
    n = summarize(next(iter(all_results.values()))).questions
    print(f"({n} answerable questions; latency is per question and includes embedding it)")


def print_by_category(all_results: dict[str, list[QuestionResult]], top_k: int) -> None:
    print(f"\nBy category: hit@1 / all@{top_k} (questions)")
    categories: dict[str, list[int]] = defaultdict(list)
    first = next(iter(all_results.values()))
    for i, r in enumerate(first):
        if r.question.answerable:
            categories[r.question.category].append(i)
    names = list(all_results)
    print(f"{'category':<14}" + "".join(f"{n:>18}" for n in names))
    for cat, idx in categories.items():
        cells = []
        for name in names:
            rs = [all_results[name][i] for i in idx]
            cells.append(f"{sum(r.hit_at(1) for r in rs)}/{sum(r.all_relevant_found for r in rs)} ({len(rs)})")
        print(f"{cat:<14}" + "".join(f"{c:>18}" for c in cells))


def print_details(all_results: dict[str, list[QuestionResult]]) -> None:
    print("\nRetrieved pages per question (* = relevant)")
    first = next(iter(all_results.values()))
    for i, r in enumerate(first):
        q = r.question
        expected = ", ".join(short(p) for p in sorted(q.relevant)) or "none"
        print(f"\n{q.id} [{q.category}] {q.question}  (relevant: {expected})")
        for name, results in all_results.items():
            res = results[i]
            pages = " ".join(("*" if p in q.relevant else " ") + short(p) for p in res.pages)
            sim = f"{res.best_similarity:.2f}" if res.best_similarity is not None else "  - "
            print(f"   {name:<18} sim {sim}  {pages}")


def print_out_of_scope(all_results: dict[str, list[QuestionResult]]) -> None:
    results = next((rs for rs in all_results.values() if rs[0].best_similarity is not None), None)
    if results is None:
        return
    unanswerable = [r.best_similarity for r in results if not r.question.answerable]
    answerable = [r.best_similarity for r in results if r.question.answerable]
    if unanswerable:
        print("\nBest cosine similarity (for the abstention threshold):")
        print(f"  out-of-scope questions: max {max(unanswerable):.3f}  "
              f"({', '.join(f'{s:.3f}' for s in unanswerable)})")
        print(f"  answerable questions:   min {min(answerable):.3f}, median "
              f"{sorted(answerable)[len(answerable) // 2]:.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--no-rerank", action="store_true", help="skip the reranker methods")
    parser.add_argument("--details", action="store_true", help="show retrieved pages per question")
    parser.add_argument("--save", type=Path, help="write per-question results to this JSON file")
    parser.add_argument("--chunk-size", type=int,
                        help="index the sample PDFs into a temporary store with this chunk size")
    parser.add_argument("--overlap", type=int, help="chunk overlap for the temporary store")
    args = parser.parse_args()

    setup_logging("WARNING")
    questions = load_questions(args.questions)
    embedder = OllamaEmbedder.from_settings()
    temp_dir = None
    try:
        if args.chunk_size or args.overlap is not None:
            size = args.chunk_size or settings.chunk_size
            overlap = settings.chunk_overlap if args.overlap is None else args.overlap
            # throwaway index so chroma_db/ is never touched
            temp_dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
            store = VectorStore(Path(temp_dir.name), "eval_chunks", settings.embedding_model)
            report = index_directory(settings.sample_data_dir, embedder, store, size, overlap,
                                     settings.max_pdf_size_mb)
            print(f"Temporary index: chunk size {size}, overlap {overlap}, {report.total_chunks} chunks")
        else:
            store = VectorStore(settings.chroma_dir, settings.chroma_collection, settings.embedding_model)
    except (VectorStoreError, EmbeddingError, ValueError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    if store.count() == 0:
        print("The index is empty. Run: .\\.venv\\Scripts\\python.exe -m scripts.build_index")
        return 1

    print(f"{len(questions)} questions, {store.count()} chunks, top-{args.top_k}, "
          f"{settings.retrieval_candidates} candidates per method for fusion/reranking")

    methods: dict[str, Retriever] = {
        mode: Retriever(embedder, store, args.top_k, mode, settings.retrieval_candidates, settings.rrf_k)
        for mode in ("semantic", "bm25", "hybrid")
    }
    if not args.no_rerank:
        model = settings.reranker_model or DEFAULT_RERANKER
        try:
            reranker = CrossEncoderReranker(model, settings.model_cache_dir)
            print(f"Reranker: {model}")
            for mode in ("semantic", "bm25", "hybrid"):
                methods[f"{mode}+rerank"] = Retriever(
                    embedder, store, args.top_k, mode, settings.retrieval_candidates, settings.rrf_k, reranker
                )
        except RerankerError as exc:
            print(f"[WARN] {exc}; skipping reranker methods")

    try:
        all_results = {name: run(r, questions, args.top_k) for name, r in methods.items()}
    except EmbeddingError as exc:
        print(f"[FAIL] {exc}")
        return 1

    print_summary(all_results, args.top_k)
    print_by_category(all_results, args.top_k)
    print_out_of_scope(all_results)
    if args.details:
        print_details(all_results)

    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "top_k": args.top_k,
            "candidates": settings.retrieval_candidates,
            "summary": {name: asdict(summarize(rs)) for name, rs in all_results.items()},
            "questions": {
                name: [{"id": r.question.id, "pages": r.pages, "first_relevant_rank": r.first_relevant_rank,
                        "best_similarity": r.best_similarity} for r in rs]
                for name, rs in all_results.items()
            },
        }
        args.save.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nSaved to {args.save}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
