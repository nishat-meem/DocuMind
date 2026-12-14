"""Ask a question and get an answer with citations from the local LLM.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.ask "How many vacation days do I get?"
    .\\.venv\\Scripts\\python.exe -m scripts.ask "..." --show-prompt
    .\\.venv\\Scripts\\python.exe -m scripts.ask            # run the check questions

Build the index first with scripts.build_index.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import textwrap
from dataclasses import dataclass

from src.answering import Answer, QuestionAnswerer
from src.config import settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder
from src.generation.llm import LLMError, OllamaLLM
from src.generation.prompts import SYSTEM_PROMPT, build_user_prompt
from src.logging_utils import setup_logging
from scripts.query_index import check_filenames
from src.retrieval.reranker import RerankerError
from src.retrieval.retriever import MODES, build_retriever
from src.retrieval.vector_store import VectorStore, VectorStoreError

HANDBOOK = "employee_handbook.pdf"
IT = "it_security_policy.pdf"
TRAVEL = "travel_policy.pdf"


@dataclass(frozen=True)
class Check:
    question: str
    kind: str
    pages: tuple[tuple[str, int], ...] = ()  # pages the answer should cite
    # each inner tuple is a set of alternatives, one of which must appear
    contains: tuple[tuple[str, ...], ...] = ()
    abstain: bool = False


CHECKS = [
    Check("How many days of annual leave do full-time employees get?", "single",
          ((HANDBOOK, 2),), (("28",),)),
    Check("How long does a password have to be?", "single",
          ((IT, 1),), (("14",),)),
    Check("What is the most I can spend on a hotel in Munich?", "paraphrased",
          ((TRAVEL, 2),), (("180",),)),
    Check("How often do I have to change my password?", "keyword trap",
          ((IT, 1),), (("expire", "suspicion", "compromised", "disclosed"),)),
    Check("Which security rules apply to my company laptop on a business trip?", "multi-doc",
          ((IT, 3), (TRAVEL, 3)), (("VPN",),)),
    Check("How quickly must I report a lost company laptop?", "conflict",
          ((HANDBOOK, 3), (IT, 3)), (("48",), ("one hour", "1 hour"))),
    Check("What is the deadline for submitting travel expenses?", "conflict",
          ((HANDBOOK, 3), (TRAVEL, 3)), (("60",), ("30",))),
    Check("How many vacation days do I get, and do I get a company car?", "partial",
          ((HANDBOOK, 2),), (("28",),)),
    Check("What does the company pension scheme offer?", "out of scope", abstain=True),
    Check("Is there a dress code in the office?", "out of scope", abstain=True),
    Check("What is the capital of France?", "out of scope", abstain=True),
]


def print_answer(answer: Answer) -> None:
    print(f"\nQ: {answer.question}")
    lines: list[str] = []
    for paragraph in answer.text.splitlines():
        lines.extend(textwrap.wrap(paragraph, 96) or [""])
    print("A: " + "\n   ".join(lines))
    if answer.citations:
        print("Sources:")
        for c in answer.citations:
            print(f"  [{c.number}] {c.filename}, page {c.page_number}")
    if answer.abstained:
        print(f"(abstained: {answer.abstain_reason})")
        if answer.model_text and answer.model_text != answer.text:
            print(f"(model reply, not used: {answer.model_text.replace(chr(10), ' ')[:300]})")
    for w in answer.warnings:
        print(f"[WARN] {w}")
    t = answer.timings
    retrieval_ms = sum(v for k, v in t.items() if not k.startswith("llm"))
    retrieval = f"{retrieval_ms:.0f} ms retrieval"
    if "llm_ms" not in t:
        print(f"({retrieval}, LLM not called)")
        return
    print(f"({retrieval}, LLM {t['llm_ms'] / 1000:.1f} s: "
          f"{answer.prompt_tokens} prompt tokens in {t['llm_prompt_ms'] / 1000:.1f} s, "
          f"{answer.completion_tokens} answer tokens in {t['llm_generation_ms'] / 1000:.1f} s)")


def evaluate(check: Check, answer: Answer) -> list[str]:
    """Return a list of failed expectations (empty means OK)."""
    problems = []
    if check.abstain:
        if not answer.abstained:
            problems.append("expected an abstention")
        return problems
    if answer.abstained:
        return ["abstained, but the documents do answer this"]
    cited = set(answer.cited_pages)
    for page in check.pages:
        if page not in cited:
            problems.append(f"did not cite {page[0]} p.{page[1]}")
    text = answer.text.lower()
    for alternatives in check.contains:
        if not any(a.lower() in text for a in alternatives):
            problems.append(f"answer lacks {' / '.join(alternatives)}")
    if answer.warnings:
        problems.extend(answer.warnings)
    return problems


def run_checks(qa: QuestionAnswerer) -> None:
    # Ollama reuses the cached start of a prompt it has seen before, which makes
    # repeated runs look faster than a first run. Unloading clears that cache.
    print("Unloading the LLM so earlier runs don't affect the timing...")
    qa.llm.unload()

    passed = 0
    llm_seconds = []
    prompt_rates = []
    for check in CHECKS:
        answer = qa.answer(check.question)
        print(f"\n--- {check.kind} ---")
        print_answer(answer)
        problems = evaluate(check, answer)
        passed += not problems
        print("[OK]" if not problems else "[FAIL] " + "; ".join(problems))
        if "llm_ms" in answer.timings:
            llm_seconds.append(answer.timings["llm_ms"] / 1000)
            if answer.timings["llm_prompt_ms"] > 0:
                prompt_rates.append(answer.prompt_tokens / (answer.timings["llm_prompt_ms"] / 1000))

    print(f"\n{passed}/{len(CHECKS)} checks passed")
    if llm_seconds:
        print(f"LLM time: median {statistics.median(llm_seconds):.1f} s, max {max(llm_seconds):.1f} s "
              f"over {len(llm_seconds)} calls (the first includes loading the model)")
        print(f"Prompt processing: median {statistics.median(prompt_rates):.0f} tokens/s")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?")
    parser.add_argument("--top-k", type=int, default=settings.retrieval_top_k)
    parser.add_argument("--show-prompt", action="store_true", help="print the prompt sent to the LLM")
    parser.add_argument("--mode", choices=MODES, help="override RETRIEVAL_MODE")
    parser.add_argument("--no-rerank", action="store_true", help="turn the reranker off")
    parser.add_argument("--file", action="append", help="only use this file (repeatable)")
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
    qa = QuestionAnswerer(retriever, OllamaLLM.from_settings(), args.top_k, settings.min_relevance_score,
                          settings.source_order)
    print(f"LLM: {settings.llm_model}   retrieval: {retriever.description}, top-{args.top_k}   "
          f"min similarity: {settings.min_relevance_score}")
    try:
        if args.question:
            answer = qa.answer(args.question, filenames=args.file)
            if args.show_prompt:
                print("\n===== system =====\n" + SYSTEM_PROMPT)
                print("\n===== user =====\n" + build_user_prompt(args.question, answer.sources))
                print("==================")
            print_answer(answer)
        else:
            run_checks(qa)
    except (EmbeddingError, LLMError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
