"""Measure how long each pipeline stage takes.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.measure_latency                    # retrieval x3 + 5 answers
    .\\.venv\\Scripts\\python.exe -m scripts.measure_latency --answers 0        # retrieval only, ~1 min
    .\\.venv\\Scripts\\python.exe -m scripts.measure_latency --save --label cpu
    .\\.venv\\Scripts\\python.exe -m scripts.measure_latency --log logs/documind.log

The benchmark uses the evaluation questions and the current index and settings.
The first call of each kind loads the models and is reported on its own, not in
the statistics. --log summarises what the API recorded during real use instead.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import platform
import sys
import time
from dataclasses import asdict
from pathlib import Path

import httpx

from scripts.compare_retrieval import QUESTIONS_FILE
from src.answering import QuestionAnswerer
from src.config import PROJECT_ROOT, settings
from src.embeddings.embedding_model import EmbeddingError, OllamaEmbedder
from src.evaluation.latency import Stats, format_table, read_log, stage_stats, stats, summarize_log
from src.evaluation.retrieval_metrics import load_questions
from src.generation.llm import LLMError, OllamaLLM
from src.logging_utils import setup_logging
from src.retrieval.reranker import RerankerError
from src.retrieval.retriever import build_retriever
from src.retrieval.vector_store import VectorStore, VectorStoreError

RESULTS_DIR = PROJECT_ROOT / "data" / "eval" / "results"


def machine_info() -> dict:
    os_name = f"{platform.system()} {platform.release()}"
    # Python reports release "10" on Windows 11 too; builds from 22000 on are Windows 11
    if sys.platform == "win32" and int(platform.version().split(".")[-1]) >= 22000:
        os_name = "Windows 11"
    info = {"os": os_name, "cpu": platform.processor(),
            "logical_cpus": os.cpu_count(), "python": platform.python_version()}
    if sys.platform == "win32":
        try:
            import winreg

            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            mem = MemoryStatus()
            mem.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
                info["ram_gb"] = round(mem.ullTotalPhys / 1024**3, 1)
        except OSError:
            pass
    try:
        info["ollama"] = httpx.get(f"{settings.ollama_host}/api/version", timeout=5).json().get("version")
    except (httpx.HTTPError, ValueError):
        info["ollama"] = "unreachable"
    info["ollama_num_gpu"] = settings.ollama_num_gpu
    return info


def print_log_summary(path: Path) -> int:
    if not path.is_file():
        print(f"[FAIL] {path} not found. Set LOG_FILE in .env and use the API first.")
        return 1
    summary = summarize_log(read_log(path))
    if not summary.requests and not summary.answer_stages:
        print(f"No request or answer events in {path}")
        return 1
    print(f"Log: {path}\n")
    if summary.requests:
        print("API requests (server time, excludes network)")
        print(format_table(summary.requests))
        for key, codes in summary.request_status.items():
            print(f"  {key}: " + ", ".join(f"{code} x{n}" for code, n in codes.items()))
    if summary.answer_stages:
        print("\nAnswers that reached the LLM")
        print(format_table(summary.answer_stages))
    if summary.retrieval_stages:
        print("\nRetrieval (inside /ask and /search)")
        print(format_table(summary.retrieval_stages))
    print(f"\nAbstained before the LLM: {summary.abstained_without_llm}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--retrieval-runs", type=int, default=3, help="passes over all questions (default 3)")
    parser.add_argument("--answers", type=int, default=5, help="answerable questions to answer end to end; 0 = skip")
    parser.add_argument("--questions", default=str(QUESTIONS_FILE))
    parser.add_argument("--save", action="store_true", help="write data/eval/results/latency_<label>.json")
    parser.add_argument("--label", default="latest")
    parser.add_argument("--log", type=Path, help="summarise a JSON log file instead of running the benchmark")
    args = parser.parse_args(argv)

    if args.log:
        return print_log_summary(args.log if args.log.is_absolute() else PROJECT_ROOT / args.log)

    setup_logging("WARNING", log_file="")
    questions = load_questions(args.questions)
    try:
        store = VectorStore(settings.chroma_dir, settings.chroma_collection, settings.embedding_model)
        retriever = build_retriever(store, OllamaEmbedder.from_settings())
    except (VectorStoreError, RerankerError) as exc:
        print(f"[FAIL] {exc}")
        return 1
    if store.count() == 0:
        print("The index is empty. Run: .\\.venv\\Scripts\\python.exe -m scripts.build_index")
        return 1

    machine = machine_info()
    config = {"llm": settings.llm_model, "embedding": settings.embedding_model,
              "retrieval": retriever.description, "top_k": settings.retrieval_top_k,
              "candidates": settings.retrieval_candidates, "chunks": store.count(),
              "llm_num_ctx": settings.llm_num_ctx, "llm_max_tokens": settings.llm_max_tokens}
    print("Machine: " + ", ".join(f"{k}={v}" for k, v in machine.items()))
    print("Config:  " + ", ".join(f"{k}={v}" for k, v in config.items()))
    result: dict = {"label": args.label, "machine": machine, "config": config}

    try:
        # retrieval
        t0 = time.perf_counter()
        retriever.retrieve(questions[0].question)
        cold_retrieval = (time.perf_counter() - t0) * 1000
        samples = []
        for _ in range(args.retrieval_runs):
            for q in questions:
                t0 = time.perf_counter()
                retriever.retrieve(q.question)
                samples.append({**retriever.last_timings, "total_ms": (time.perf_counter() - t0) * 1000})
        retrieval = stage_stats(samples)
        print(f"\nRetrieval: {len(samples)} calls ({args.retrieval_runs} x {len(questions)} questions), "
              f"first call {cold_retrieval:.0f} ms (not counted)")
        print(format_table(retrieval))
        result["retrieval"] = {"first_call_ms": cold_retrieval, "stages": _as_dict(retrieval)}

        # full answers
        if args.answers > 0:
            all_answerable = [q for q in questions if q.answerable]
            answerable = all_answerable[: args.answers]
            # warm up with a question that isn't timed, or its prompt would come from Ollama's cache
            warmup = all_answerable[-1]
            if warmup in answerable:
                print("[WARN] every answerable question is timed; the first one will hit the prompt cache")
            llm = OllamaLLM.from_settings()
            qa = QuestionAnswerer(retriever, llm, settings.retrieval_top_k,
                                  settings.min_relevance_score, settings.source_order)
            print(f"\nAnswering {len(answerable)} questions (about 30 s each on CPU). "
                  "Unloading the LLM first so the first call shows a cold start...", flush=True)
            llm.unload()
            t0 = time.perf_counter()
            qa.answer(warmup.question)
            cold_answer = (time.perf_counter() - t0) * 1000
            print(f"  first call (loads the LLM): {cold_answer / 1000:.1f} s (not counted)", flush=True)

            answer_samples, prompt_rates, gen_rates, prompt_tokens, completion_tokens = [], [], [], [], []
            for n, q in enumerate(answerable, start=1):
                t0 = time.perf_counter()
                answer = qa.answer(q.question)
                wall = (time.perf_counter() - t0) * 1000
                answer_samples.append({**answer.timings, "total_ms": wall})
                if answer.prompt_tokens and answer.timings.get("llm_prompt_ms"):
                    prompt_rates.append(answer.prompt_tokens / answer.timings["llm_prompt_ms"] * 1000)
                    prompt_tokens.append(answer.prompt_tokens)
                if answer.completion_tokens and answer.timings.get("llm_generation_ms"):
                    gen_rates.append(answer.completion_tokens / answer.timings["llm_generation_ms"] * 1000)
                    completion_tokens.append(answer.completion_tokens)
                print(f"  [{n}/{len(answerable)}] {q.id} {wall / 1000:5.1f} s  "
                      f"{answer.prompt_tokens} prompt + {answer.completion_tokens} completion tokens", flush=True)

            answers = stage_stats(answer_samples)
            print("\nFull answers")
            print(format_table(answers))
            tokens = {}
            if prompt_rates:
                tokens["prompt_tokens"] = stats(prompt_tokens)
                tokens["completion_tokens"] = stats(completion_tokens)
                tokens["prompt_tokens_per_s"] = stats(prompt_rates)
                tokens["generation_tokens_per_s"] = stats(gen_rates)
                print()
                print(format_table(tokens, unit=""))
            result["answers"] = {"first_call_ms": cold_answer, "stages": _as_dict(answers),
                                 "tokens": _as_dict(tokens)}
    except (EmbeddingError, LLMError, RerankerError) as exc:
        print(f"[FAIL] {exc}")
        return 1

    if args.save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = RESULTS_DIR / f"latency_{args.label}.json"
        out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved {out.relative_to(PROJECT_ROOT)}")
    return 0


def _as_dict(rows: dict[str, Stats]) -> dict:
    return {k: asdict(v) for k, v in rows.items()}


if __name__ == "__main__":
    sys.exit(main())
