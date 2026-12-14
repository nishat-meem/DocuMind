"""Check that Python, PyMuPDF, ChromaDB and the Ollama models work.

Usage (from the project root):
    .\\.venv\\Scripts\\python.exe -m scripts.check_environment
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

from src.config import settings

results: list[tuple[str, bool]] = []


def check(name: str, fn: Callable[[], str]) -> None:
    """Run a check and print OK/FAIL with timing."""
    start = time.perf_counter()
    try:
        detail = fn()
        ok = True
    except Exception as exc:  # keep going so all failures show up
        detail = f"{type(exc).__name__}: {exc}"
        ok = False
    elapsed = time.perf_counter() - start
    print(f"[{'OK' if ok else 'FAIL':4}] {name:<22} {detail}  ({elapsed:.2f}s)")
    results.append((name, ok))


def check_python() -> str:
    if sys.version_info < (3, 11):
        raise RuntimeError(f"Python 3.11+ required, found {sys.version.split()[0]}")
    return f"{sys.version.split()[0]} at {sys.executable}"


def check_pymupdf() -> str:
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "DocuMind PyMuPDF smoke test")
    pdf_bytes = doc.tobytes()
    doc.close()

    reread = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    text = reread[0].get_text().strip()
    reread.close()
    if "DocuMind" not in text:
        raise RuntimeError(f"unexpected extracted text: {text!r}")
    return f"v{pymupdf.VersionBind} - wrote and re-read a PDF page"


def check_chromadb() -> str:
    import chromadb
    from chromadb.config import Settings as ChromaSettings

    # turn off Chroma's anonymous usage telemetry
    client = chromadb.EphemeralClient(settings=ChromaSettings(anonymized_telemetry=False))
    col = client.create_collection("smoke_test")
    col.add(
        ids=["c1", "c2"],
        embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        documents=["about leave", "about passwords"],
        metadatas=[{"page": 1}, {"page": 2}],
    )
    hit = col.query(query_embeddings=[[0.9, 0.1, 0.0]], n_results=1)
    if hit["ids"][0][0] != "c1" or hit["metadatas"][0][0]["page"] != 1:
        raise RuntimeError(f"unexpected query result: {hit}")
    return f"v{chromadb.__version__} - stored and queried a vector with metadata"


def _with_tag(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


def check_ollama_models() -> str:
    import ollama

    client = ollama.Client(host=settings.ollama_host)
    installed = {m.model for m in client.list().models}
    needed = {_with_tag(settings.llm_model), _with_tag(settings.embedding_model)}
    missing = needed - installed
    if missing:
        raise RuntimeError(
            f"missing models {sorted(missing)}; run: ollama pull <model>"
        )
    return f"{settings.ollama_host} - found {sorted(needed)}"


def check_embedding() -> str:
    import ollama

    client = ollama.Client(host=settings.ollama_host)
    resp = client.embed(
        model=settings.embedding_model,
        input="How many vacation days do employees get?",
        options=settings.ollama_options(),
    )
    vector = resp.embeddings[0]
    if not vector:
        raise RuntimeError("empty embedding returned")
    return f"{settings.embedding_model} - vector dimension {len(vector)}"


def check_llm() -> str:
    import ollama

    client = ollama.Client(host=settings.ollama_host)
    resp = client.generate(
        model=settings.llm_model,
        prompt="Reply with exactly one word: ready",
        options={**settings.ollama_options(), "num_predict": 10, "temperature": 0},
    )
    answer = resp.response.strip()
    if not answer:
        raise RuntimeError("empty completion returned")
    return f"{settings.llm_model} - replied {answer!r}"


def check_reranker() -> str:
    if not settings.reranker_model:
        return "off (RERANKER_MODEL is empty)"
    from src.retrieval.reranker import CrossEncoderReranker
    from src.retrieval.vector_store import StoredChunk

    # downloads the model into MODEL_CACHE_DIR the first time
    reranker = CrossEncoderReranker(settings.reranker_model, settings.model_cache_dir)
    passages = [
        StoredChunk("a", "d", "x.pdf", 1, 0, 0, 0, "Hotels in Munich cost at most EUR 180 per night."),
        StoredChunk("b", "d", "x.pdf", 1, 0, 0, 0, "Passwords must be at least 14 characters long."),
    ]
    best = reranker.rerank("How long must a password be?", passages)[0]
    if best.chunk_id != "b":
        raise RuntimeError("reranker ranked an unrelated passage first")
    return f"{settings.reranker_model} - loaded from {settings.model_cache_dir}"


def main() -> int:
    print("DocuMind environment check")
    print(f"  LLM model:       {settings.llm_model}")
    print(f"  Embedding model: {settings.embedding_model}")
    print(f"  Ollama host:     {settings.ollama_host}")
    gpu = "auto" if settings.ollama_num_gpu is None else settings.ollama_num_gpu
    print(f"  GPU layers:      {gpu}\n")

    check("Python", check_python)
    check("PyMuPDF", check_pymupdf)
    check("ChromaDB", check_chromadb)
    check("Ollama models", check_ollama_models)
    check("Embedding model", check_embedding)
    check("LLM generation", check_llm)
    check("Reranker", check_reranker)

    failed = [name for name, ok in results if not ok]
    print()
    if failed:
        print(f"{len(failed)} check(s) failed: {', '.join(failed)}")
        return 1
    print(f"All {len(results)} checks passed. Environment is ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
