# DocuMind — Enterprise Document Intelligence Platform

A local Retrieval-Augmented Generation (RAG) application: upload business PDFs,
ask questions in natural language, and get answers grounded in the documents
with document and page citations — or a clear statement that the documents do
not contain enough evidence.

All parsing, embedding, storage and inference run **locally**; no document
content is sent to external APIs.

## Status

Proof of concept, built incrementally. Only the items ticked below are
implemented and tested.

- [x] Milestone 1 — Environment and project setup
- [x] Milestone 2 — PDF ingestion
- [x] Milestone 3 — Chunking and embeddings
- [x] Milestone 4 — Vector storage and basic retrieval
- [x] Milestone 5 — LLM generation and citations
- [ ] Milestone 6 — Advanced RAG (BM25, hybrid, reranking)
- [ ] Milestone 7 — Evaluation
- [ ] Milestone 8 — FastAPI and Streamlit
- [ ] Milestone 9 — Portfolio readiness

## Stack

| Concern | Choice |
|---|---|
| Language | Python 3.11 |
| PDF extraction | PyMuPDF |
| Embeddings | `nomic-embed-text` via Ollama (768-dim) |
| LLM | `llama3.2` (3B) via Ollama |
| Vector database | ChromaDB (local, telemetry disabled) |
| Tests | pytest |

## Setup (Windows, PowerShell)

Prerequisites: Python 3.11+, [Ollama](https://ollama.com), Git.

```powershell
# 1. Create and populate the virtual environment
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Pull the local models
ollama pull llama3.2
ollama pull nomic-embed-text

# 3. Create local configuration (edit if needed)
Copy-Item .env.example .env

# 4. Verify the environment
.\.venv\Scripts\python.exe -m scripts.check_environment
.\.venv\Scripts\python.exe -m pytest -v
```

If Ollama fails with a CUDA error, keep `OLLAMA_NUM_GPU=0` in `.env` to run
inference on the CPU.

## Sample corpus

`data/samples/` holds three synthetic policy PDFs for a fictional company
(Employee Handbook, IT Security Policy, Travel Policy, 3 pages each). They are
generated from text in `scripts/generate_sample_pdfs.py` and contain deliberate
cross-references and two conflicts between documents for later evaluation.

```powershell
.\.venv\Scripts\python.exe -m scripts.generate_sample_pdfs     # regenerate (deterministic)
.\.venv\Scripts\python.exe -m scripts.inspect_ingestion --save # ingest + inspect
.\.venv\Scripts\python.exe -m scripts.inspect_chunks --show 3  # chunk + inspect
.\.venv\Scripts\python.exe -m scripts.inspect_chunks --embed   # embed + sanity check
```

## Index and search

```powershell
.\.venv\Scripts\python.exe -m scripts.build_index              # index data/samples into chroma_db/
.\.venv\Scripts\python.exe -m scripts.build_index --reset      # rebuild from scratch
.\.venv\Scripts\python.exe -m scripts.query_index "Can I work from home?"
.\.venv\Scripts\python.exe -m scripts.query_index              # run the fixed question set
```

`chroma_db/` is local and git-ignored. Each build checks every stored chunk
against its source page.

## Ask questions

```powershell
.\.venv\Scripts\python.exe -m scripts.ask "How many vacation days do I get?"
.\.venv\Scripts\python.exe -m scripts.ask "..." --show-prompt   # also print the prompt sent to the LLM
.\.venv\Scripts\python.exe -m scripts.ask                        # run the 11 check questions
```

Answers cite sources as `[n]`, which map to a document and page. If the
documents don't cover the question, or the model's reply has no valid
citation, the answer is "I could not find the answer in the provided
documents." Numbers in a cited sentence are checked against the cited page,
and mismatches are shown as warnings.

On CPU (no GPU used) an answer takes about 20-40 s with `llama3.2`, most of
it spent reading the ~1,100-token prompt. See `docs/DECISIONS.md` for the
measured results and known weaknesses.

## Project layout

```
src/config.py                       Central settings (read from .env)
src/ingestion/pdf_loader.py         PDF validation + raw page-by-page extraction
src/ingestion/document_processor.py Cleaning, provenance-tagged pages, batch ingestion
src/chunking/text_chunker.py        Fixed-size chunks with overlap, one page per chunk
src/embeddings/embedding_model.py   Batched embeddings via Ollama
src/retrieval/vector_store.py       Persistent ChromaDB collection (cosine)
src/retrieval/retriever.py          Question -> top-k chunks with scores and timings
src/indexing.py                     ingest -> chunk -> embed -> store, plus index verification
src/generation/llm.py               Chat calls to the local LLM via Ollama, with token and timing info
src/generation/prompts.py           Grounding prompt, source formatting, citation parsing
src/generation/citation_check.py    Checks numbers in cited sentences against the cited pages
src/answering.py                    question -> retrieve -> LLM -> checked answer with citations
scripts/check_environment.py        Environment verification
scripts/generate_sample_pdfs.py     Builds the synthetic corpus
scripts/inspect_ingestion.py        Prints/saves extracted text for manual review
scripts/inspect_chunks.py           Chunk stats, embedding run and sanity check
scripts/build_index.py              Build/rebuild the vector index
scripts/query_index.py              Search the index from the command line
scripts/ask.py                      Ask questions, or run the check questions
tests/                              pytest suite
docs/DECISIONS.md                   Design decisions and findings
```

Further modules (ingestion, chunking, retrieval, generation) are added as each
milestone is implemented.
