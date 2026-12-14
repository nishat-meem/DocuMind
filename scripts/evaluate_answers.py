"""Run the evaluation questions through the full pipeline and score the answers.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.evaluate_answers                       # current settings
    .\\.venv\\Scripts\\python.exe -m scripts.evaluate_answers --mode semantic --no-rerank --label semantic
    .\\.venv\\Scripts\\python.exe -m scripts.evaluate_answers --order document --label doc-order
    .\\.venv\\Scripts\\python.exe -m scripts.evaluate_answers --ids q18,q19         # a few questions only
    .\\.venv\\Scripts\\python.exe -m scripts.evaluate_answers --compare data/eval/results/answers_*.json

Each run writes data/eval/results/answers_<label>.json and a review sheet
review_<label>.md with every answer next to its reference answer.
On CPU a full run takes roughly 15 minutes.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from scripts.compare_retrieval import QUESTIONS_FILE
from src.answering import SOURCE_ORDERS, QuestionAnswerer
from src.config import PROJECT_ROOT, settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder
from src.evaluation.answer_metrics import AnswerResult, summarize_answers
from src.evaluation.retrieval_metrics import load_questions
from src.generation.llm import LLMError, OllamaLLM
from src.logging_utils import setup_logging
from src.retrieval.reranker import RerankerError
from src.retrieval.retriever import MODES, build_retriever
from src.retrieval.vector_store import VectorStore, VectorStoreError

RESULTS_DIR = PROJECT_ROOT / "data" / "eval" / "results"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def print_summary(label: str, results: list[AnswerResult]) -> None:
    s = summarize_answers(results)
    print(f"\n=== {label} ===")
    print(f"Automatic verdicts: {s.passed} pass, {s.failed} fail, {s.review} for review "
          f"-> accuracy {s.accuracy:.0%} of {s.passed + s.failed} scored")
    print(f"Fact recall: {s.fact_recall:.0%}   false abstentions: {s.false_abstentions}/{s.answerable}   "
          f"correct abstentions: {s.correct_abstentions}/{s.out_of_scope}")
    print(f"Citation precision: {_pct(s.citation_precision)}   citation recall: {_pct(s.citation_recall)}   "
          f"answers with a citation-check warning: {s.answers_with_citation_warnings}")
    stages = ", ".join(f"{k} {v}" for k, v in sorted(s.failure_stages.items())) or "none"
    print(f"Failures by stage: {stages}")
    print(f"Median time per question: {s.median_latency_ms / 1000:.1f} s, "
          f"median prompt: {s.median_prompt_tokens:.0f} tokens")

    by_cat: dict[str, list[str]] = defaultdict(list)
    for r in results:
        by_cat[r.question.category].append(r.verdict)
    print("By category (pass/total):  " + "   ".join(
        f"{cat} {v.count('pass')}/{len(v)}" + (f" ({v.count('review')} review)" if "review" in v else "")
        for cat, v in by_cat.items()
    ))


def print_failures(results: list[AnswerResult]) -> None:
    failures = [r for r in results if r.verdict == "fail"]
    if not failures:
        return
    print("\nFailures:")
    for r in failures:
        print(f"  {r.question.id} [{r.question.category}, {r.failure_stage}] {r.question.question}")
        for p in r.problems:
            print(f"      - {p}")


def write_review_sheet(path: Path, label: str, config: dict, results: list[AnswerResult]) -> None:
    lines = [f"# Answer review: {label}", "", "Configuration: " + ", ".join(f"{k}={v}" for k, v in config.items()),
             "", "Fill in **Reviewer** for each question: correct / partly correct / wrong, plus a note.", ""]
    for r in results:
        q = r.question
        cited = ", ".join(f"{f} p.{p}" for f, p in r.cited_pages) or "none"
        shown = ", ".join(f"{f} p.{p}" for f, p in r.source_pages) or "none"
        lines += [
            f"## {q.id} - {q.category} (expected: {q.behaviour})",
            "",
            f"**Question:** {q.question}",
            "",
            f"**Reference:** {q.reference}",
            "",
            f"**Answer:** {r.answer_text}",
            "",
            f"**Cited:** {cited}  ",
            f"**Shown to the model:** {shown}  ",
            f"**Automatic verdict:** {r.verdict}" + (f" ({'; '.join(r.problems)})" if r.problems else ""),
            "",
        ]
        if r.abstained and r.model_text and r.model_text != r.answer_text:
            lines += [f"**Model reply (not used):** {r.model_text}", ""]
        lines += ["**Reviewer:** ", "", "---", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def result_to_dict(r: AnswerResult) -> dict:
    return {
        "id": r.question.id,
        "answer": r.answer_text,
        "abstained": r.abstained,
        "abstain_reason": r.abstain_reason,
        "model_text": r.model_text,
        "cited_pages": r.cited_pages,
        "source_pages": r.source_pages,
        "warnings": r.warnings,
        "latency_ms": r.latency_ms,
        "prompt_tokens": r.prompt_tokens,
        "completion_tokens": r.completion_tokens,
        "verdict": r.verdict,
        "problems": r.problems,
        "failure_stage": r.failure_stage,
    }


def load_run(path: Path, questions_file: Path) -> tuple[str, dict, list[AnswerResult]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    by_id = {q.id: q for q in load_questions(questions_file)}
    results = [
        AnswerResult(
            question=by_id[d["id"]],
            answer_text=d["answer"],
            abstained=d["abstained"],
            cited_pages=tuple(tuple(p) for p in d["cited_pages"]),
            source_pages=tuple(tuple(p) for p in d["source_pages"]),
            warnings=tuple(d["warnings"]),
            latency_ms=d["latency_ms"],
            prompt_tokens=d["prompt_tokens"],
            completion_tokens=d["completion_tokens"],
            abstain_reason=d["abstain_reason"],
            model_text=d["model_text"],
        )
        for d in data["results"]
    ]
    return data["label"], data["config"], results


def compare_runs(paths: list[Path], questions_file: Path) -> None:
    runs = [load_run(p, questions_file) for p in paths]
    print(f"{'run':<24} {'pass':>5} {'fail':>5} {'acc':>5} {'facts':>6} {'false abst':>10} "
          f"{'cit prec':>8} {'cit rec':>8} {'warn':>5} {'retr/gen fail':>14} {'median s':>9}")
    for label, _, results in runs:
        s = summarize_answers(results)
        stages = f"{s.failure_stages.get('retrieval', 0)}/{s.failure_stages.get('generation', 0)}"
        print(f"{label:<24} {s.passed:>5} {s.failed:>5} {s.accuracy:>5.0%} {s.fact_recall:>6.0%} "
              f"{s.false_abstentions:>10} {_pct(s.citation_precision):>8} {_pct(s.citation_recall):>8} "
              f"{s.answers_with_citation_warnings:>5} {stages:>14} {s.median_latency_ms / 1000:>9.1f}")

    print("\nPer question (P = pass, F = fail, R = review):")
    print(f"{'id':<5}" + "".join(f"{label[:12]:>14}" for label, _, _ in runs))
    for i, r in enumerate(runs[0][2]):
        cells = "".join(f"{run[2][i].verdict[0].upper():>14}" for run in runs)
        print(f"{r.question.id:<5}{cells}   {r.question.category}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=MODES, help="override RETRIEVAL_MODE")
    parser.add_argument("--no-rerank", action="store_true", help="turn the reranker off")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--order", choices=SOURCE_ORDERS, default=settings.source_order,
                        help="order of passages in the prompt")
    parser.add_argument("--ids", help="comma-separated question ids to run")
    parser.add_argument("--label", help="name for the result files (default: from the settings)")
    parser.add_argument("--questions", type=Path, default=QUESTIONS_FILE)
    parser.add_argument("--compare", nargs="+", help="compare saved result files instead of running")
    args = parser.parse_args()

    if args.compare:
        paths = sorted({Path(p) for pattern in args.compare for p in glob.glob(pattern)})
        if not paths:
            print("[FAIL] no result files match")
            return 1
        compare_runs(paths, args.questions)
        return 0

    setup_logging("WARNING")
    questions = load_questions(args.questions)
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
    try:
        store = VectorStore(settings.chroma_dir, settings.chroma_collection, settings.embedding_model)
        retriever = build_retriever(store, OllamaEmbedder.from_settings(), mode=args.mode,
                                    rerank=False if args.no_rerank else None, top_k=args.top_k)
    except (VectorStoreError, RerankerError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    if store.count() == 0:
        print("The index is empty. Run: .\\.venv\\Scripts\\python.exe -m scripts.build_index")
        return 1

    llm = OllamaLLM.from_settings()
    qa = QuestionAnswerer(retriever, llm, args.top_k, settings.min_relevance_score, args.order)
    config = {
        "llm": settings.llm_model,
        "retrieval": retriever.description,
        "top_k": args.top_k,
        "candidates": settings.retrieval_candidates,
        "source_order": args.order,
        "min_similarity": settings.min_relevance_score,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
    }
    label = args.label or f"{retriever.description.replace(' + ', '+')}_{args.order}"
    print(f"Run '{label}': {len(questions)} questions, " + ", ".join(f"{k}={v}" for k, v in config.items()))
    print("Unloading the LLM so cached prompts from earlier runs don't affect timing...")
    llm.unload()

    results: list[AnswerResult] = []
    started = time.perf_counter()
    try:
        for n, q in enumerate(questions, start=1):
            answer = qa.answer(q.question)
            result = AnswerResult(
                question=q,
                answer_text=answer.text,
                abstained=answer.abstained,
                cited_pages=tuple(answer.cited_pages),
                source_pages=tuple(dict.fromkeys((s.filename, s.page_number) for s in answer.sources)),
                warnings=tuple(answer.warnings),
                latency_ms=answer.total_ms,
                prompt_tokens=answer.prompt_tokens,
                completion_tokens=answer.completion_tokens,
                abstain_reason=answer.abstain_reason,
                model_text=answer.model_text,
            )
            results.append(result)
            print(f"  [{n:>2}/{len(questions)}] {q.id} {result.verdict:<6} {answer.total_ms / 1000:5.1f} s  "
                  f"{q.question}", flush=True)
    except (EmbeddingError, LLMError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    print(f"\nFinished in {(time.perf_counter() - started) / 60:.1f} min")
    print_summary(label, results)
    print_failures(results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"answers_{label}.json"
    out.write_text(json.dumps({
        "label": label,
        "config": config,
        "summary": asdict(summarize_answers(results)),
        "results": [result_to_dict(r) for r in results],
    }, indent=2), encoding="utf-8")
    review = RESULTS_DIR / f"review_{label}.md"
    write_review_sheet(review, label, config, results)
    print(f"\nSaved {out.relative_to(PROJECT_ROOT)} and {review.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
