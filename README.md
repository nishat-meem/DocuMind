# DocuMind - Enterprise Document Intelligence Platform

Ask questions about your PDF documents and get answers that cite the document
and page for every statement. When the documents don't contain the answer,
DocuMind says so instead of guessing.

Everything runs locally: PDF parsing, embeddings, vector search, reranking
and the LLM. No document content is sent to an external service.

![Answer with citations in the Streamlit UI](docs/images/ui_answer.png)

## What it does

- **Grounded answers with citations.** Every statement points to `[n]`, a
  passage with a filename and page number.
- **Refuses when the documents don't cover the question.** Without a valid
  citation, no answer is shown.
- **Checks the answer.** Citation numbers that don't exist are removed, and
  numbers in a cited sentence must appear on the cited page.
- **Hybrid retrieval.** Semantic search and BM25 keyword search, merged with
  reciprocal rank fusion and reordered by a cross-encoder.
- **Document filter.** Limit a question to selected files.
- **API and UI.** FastAPI with validation and clear error codes, and a
  Streamlit front end that uses the API.
- **Measured.** A 30-question evaluation set, automatic answer checks with
  failure attribution, and a latency benchmark per pipeline stage.

## Results

Measured on the synthetic sample corpus (3 policy PDFs, 9 pages, 21 chunks)
with `llama3.2` 3B on a laptop CPU. These numbers describe this small corpus
and question set, not general performance. Details:
[docs/EVALUATION.md](docs/EVALUATION.md).

| Measure | Semantic only | Hybrid + rerank (default) |
|---|---|---|
| Retrieval hit@1 / hit@5 (26 answerable questions) | 81% / 96% | 96% / 100% |
| Answers passing automatic checks | 17 of 29 | 21 of 29 |
| Required facts present in answers | 82% | 94% |
| Failures caused by retrieval / generation | 1 / 11 | 0 / 8 |
| Answerable questions wrongly refused | 1 of 26 | 0 of 26 |
| Out-of-scope questions refused | 3 of 4 | 3 of 4 |

Latency, Intel Core i7-8550U (4 cores), 16 GB RAM, CPU only
(`scripts/measure_latency.py`):

| Stage | Median | p95 |
|---|---|---|
| Embed question | 83 ms | 179 ms |
| Vector search + BM25 | 6 ms | 14 ms |
| Rerank 20-40 candidates | 0.74 s | 1.23 s |
| **Retrieval total** (90 calls) | **0.83 s** | **1.39 s** |
| LLM: read prompt (~1,100 tokens, ~40 tokens/s) | 27.2 s | 31.1 s |
| LLM: write answer (~7 tokens/s) | 5.6 s | 10.8 s |
| **Whole question** (5 answers) | **32.6 s** | **41.6 s** |

The first question after Ollama starts takes about 55 s because the model is
loaded first; it is not included above. Only five answers were timed, so
the p95 is the slowest of five. Timings vary by a few seconds between runs
on the same machine.

## How it works

```mermaid
flowchart LR
    pdf[/PDF/] --> ingest["Extract text<br/>per page"] --> chunk["Chunks<br/>800 chars, one page each"]
    chunk --> embed["Embed<br/>nomic-embed-text"] --> chroma[("ChromaDB")]
    q[/Question/] --> sem["Semantic search"] & kw["BM25"]
    chroma --> sem
    sem & kw --> rrf["Rank fusion"] --> rr["Cross-encoder<br/>rerank, top 5"]
    rr --> llm["llama3.2<br/>numbered sources"] --> check["Citation checks<br/>or refusal"] --> a[/Answer + pages/]
```

The UI talks to the FastAPI service, which holds the pipeline; Ollama serves
both models. Component, indexing and request diagrams:
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). The reasons behind each choice:
[docs/DECISIONS.md](docs/DECISIONS.md).

## Quick start (Windows, PowerShell)

Prerequisites: Python 3.11+, [Ollama](https://ollama.com), Git. About 2.5 GB
of disk for the models.

```powershell
# 1. Virtual environment and packages
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Local models
ollama pull llama3.2
ollama pull nomic-embed-text

# 3. Settings (edit if needed)
Copy-Item .env.example .env

# 4. Check the setup (also downloads the ~80 MB reranker into models/)
.\.venv\Scripts\python.exe -m scripts.check_environment

# 5. Index the sample PDFs
.\.venv\Scripts\python.exe -m scripts.build_index
```

Then start the API and the UI in two terminals:

```powershell
# terminal 1: API, interactive docs at http://127.0.0.1:8000/docs
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 127.0.0.1 --port 8000

# terminal 2: UI at http://127.0.0.1:8501
.\.venv\Scripts\python.exe -m streamlit run app/ui.py
```

If Ollama fails with a CUDA error, keep `OLLAMA_NUM_GPU=0` in `.env` to run
on the CPU. On macOS or Linux use `.venv/bin/python` and `cp` instead.

## Using it

### UI

Upload PDFs in the sidebar, ask a question, and optionally limit it to some
documents. The answer shows its sources, any warnings from the citation
check, timings, and the passages the model was given with their scores.

![Passages shown to the model, with similarity, BM25 and rerank scores](docs/images/ui_passages.png)

| Filtered to one document | Refusal for an uncovered topic |
|---|---|
| ![Question limited to the IT security policy](docs/images/ui_filtered.png) | ![Refusal when the documents don't cover the question](docs/images/ui_abstain.png) |

### API

Interactive documentation is served at `/docs`.

![FastAPI interactive documentation](docs/images/api_docs.png)

| Endpoint | Purpose |
|---|---|
| `GET /health` | Ollama reachable, documents and chunks, models in use |
| `GET /documents` | Indexed documents with chunk and page counts |
| `POST /documents` | Upload a PDF (multipart field `file`); indexed immediately |
| `DELETE /documents/{filename}` | Remove a document and its uploaded file |
| `POST /search` | Retrieval only: `{"question", "top_k", "filenames"}` |
| `POST /ask` | Answer with citations: `{"question", "filenames"}` |

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ask -Method Post -ContentType application/json `
  -Body '{"question": "How many days per week can I work remotely?"}'
```

Errors return `{"detail": "..."}`:

| Code | Meaning |
|---|---|
| 400 | Unreadable PDF, or no text in it |
| 404 | Document not in the index |
| 409 | Same content already indexed under another name |
| 413 | File larger than `MAX_PDF_SIZE_MB` |
| 415 | Not a `.pdf` file |
| 422 | Invalid request (empty or too long question, `top_k` out of range) |
| 503 | Ollama or a model is not available |

Every response has an `X-Request-ID` header that matches the server log.

### Command line

```powershell
.\.venv\Scripts\python.exe -m scripts.ask "How many vacation days do I get?"
.\.venv\Scripts\python.exe -m scripts.ask "..." --show-prompt     # also print the prompt
.\.venv\Scripts\python.exe -m scripts.query_index "..." --file travel_policy.pdf   # retrieval only
```

## Evaluation and benchmarks

```powershell
.\.venv\Scripts\python.exe -m scripts.compare_retrieval                     # 6 retrieval methods
.\.venv\Scripts\python.exe -m scripts.evaluate_answers --label my-run       # 30 questions, ~15 min on CPU
.\.venv\Scripts\python.exe -m scripts.evaluate_answers --compare "data/eval/results/answers_*.json"
.\.venv\Scripts\python.exe -m scripts.measure_latency                       # stage timings, ~5 min
.\.venv\Scripts\python.exe -m scripts.measure_latency --log logs/documind.log   # timings from real use
```

`data/eval/questions.json` has 30 questions in 11 categories (single
document, paraphrased, exact term, multi-document, conflict, keyword trap,
out of scope and others), each with the relevant pages, a reference answer,
the facts an answer must contain and the expected behaviour. Each failed
answer is attributed to retrieval or generation, and a review sheet with
every answer next to its reference is written for manual checking.

## Configuration

All settings are in `.env` (see `.env.example` for the full list).

| Setting | Default | Meaning |
|---|---|---|
| `LLM_MODEL`, `EMBEDDING_MODEL` | `llama3.2`, `nomic-embed-text` | Ollama models |
| `OLLAMA_NUM_GPU` | `0` | GPU layers; empty lets Ollama decide |
| `RETRIEVAL_MODE` | `hybrid` | `semantic`, `bm25` or `hybrid` |
| `RERANKER_MODEL` | `Xenova/ms-marco-MiniLM-L-6-v2` | Empty turns reranking off |
| `RETRIEVAL_TOP_K` | `5` | Passages given to the LLM |
| `MIN_RELEVANCE_SCORE` | `0.5` | Refuse without calling the LLM below this similarity |
| `CHUNK_SIZE`, `CHUNK_OVERLAP` | `800`, `150` | Characters |
| `MAX_PDF_SIZE_MB` | `50` | Upload limit |
| `LOG_LEVEL`, `LOG_FORMAT`, `LOG_FILE` | `INFO`, `text`, `logs/documind.log` | Console as text or JSON; the file is JSON lines |

## Privacy

| What | Where it goes |
|---|---|
| Uploaded PDFs | `data/raw/` on this machine (git-ignored) |
| Text and embeddings | `chroma_db/` on this machine (git-ignored) |
| Questions and answers | Ollama on 127.0.0.1; not written to logs |
| Logs | `logs/` (git-ignored): request paths, status, timings, token counts, filenames |
| Network | Only model downloads (`ollama pull`, the reranker from Hugging Face, `pip`) |

ChromaDB telemetry, Hugging Face Hub telemetry and Streamlit usage
statistics are turned off. Both servers listen on 127.0.0.1 only. The PDFs in
`data/samples/` are synthetic documents about a fictional company, generated
by `scripts/generate_sample_pdfs.py`.

## Limitations

- **The 3B model is the weak point.** It sometimes cites the wrong passage
  number, cites numbers that don't exist, or uses one passage when the
  answer needs two. Both conflict questions in the evaluation fail for this
  reason. Retrieval caused no failures in the default configuration.
- **Small evaluation.** 30 questions on 9 pages, written by the same author
  as the corpus, and also used to choose the configuration. The manual
  reading of answers was done with the AI assistant that helped build the
  project and still needs a human review.
- **Slow on CPU.** About 30 s per answer, not streamed. Questions asked at the
  same time wait for each other in Ollama.
- **Text PDFs only.** Scanned pages have no text and are reported, not read.
  Tables are read as plain text.
- **Local, single user.** No authentication. The BM25 index lives in the API
  process, so several workers would each need their own.
- **Score thresholds don't detect off-topic questions reliably.** The
  similarity threshold only catches clearly unrelated questions; the
  citation requirement does the rest.

## Project layout

```
app/
  api.py                FastAPI app, request logging, error mapping
  schemas.py            Pydantic request and response models
  client.py             HTTP client used by the UI
  ui.py                 Streamlit UI
src/
  config.py             Settings from .env
  logging_utils.py      Text / JSON logging with request ids
  service.py            Pipeline behind one object: upload, delete, ask, search, health
  ingestion/            PDF validation, page text extraction and cleaning
  chunking/             Fixed-size chunks with overlap, one page per chunk
  embeddings/           Batched embeddings via Ollama
  retrieval/            ChromaDB store, BM25, rank fusion, reranker, retriever
  generation/           LLM client, prompts, citation parsing and checks
  answering.py          Question -> passages -> LLM -> checked answer
  indexing.py           Ingest -> chunk -> embed -> store, plus verification
  evaluation/           Retrieval metrics, answer checks, latency statistics
scripts/                Build the index, ask, evaluate, benchmark, screenshots
data/samples/           Synthetic sample PDFs
data/eval/              Evaluation questions (results are git-ignored)
docs/                   Architecture, decisions, evaluation, project summary
tests/                  pytest suite (Ollama not needed for most tests)
```

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): components, indexing and question flow
- [docs/EVALUATION.md](docs/EVALUATION.md): question set, results, failure analysis
- [docs/DECISIONS.md](docs/DECISIONS.md): every design decision and what was measured, milestone by milestone
- [docs/PROJECT_SUMMARY.md](docs/PROJECT_SUMMARY.md): short explanation, weak points and next steps

## Development

```powershell
.\.venv\Scripts\python.exe -m pytest -q                 # full suite; Ollama tests skip if it isn't running
.\.venv\Scripts\python.exe -m pytest -q -m "not ollama" # without Ollama
```

Screenshots in `docs/images/` are taken with
`scripts/take_screenshots.py` (needs `requirements-dev.txt`) against an
index of the sample PDFs only.

Built in nine milestones, each tested before the next: environment, PDF
ingestion, chunking and embeddings, vector store, generation with
citations, hybrid retrieval and reranking, evaluation, API and UI, and
portfolio readiness.
