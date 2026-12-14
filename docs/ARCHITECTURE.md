# Architecture

DocuMind is a single Python process for the API plus a Streamlit process for
the UI. Both talk to a local Ollama server. Nothing else runs, and nothing
leaves the machine.

## Components

```mermaid
flowchart LR
    user([User]) --> ui["Streamlit UI<br/>app/ui.py"]
    user -. "HTTP / curl" .-> api
    ui -- "HTTP (app/client.py)" --> api["FastAPI<br/>app/api.py"]
    api --> svc["DocuMindService<br/>src/service.py"]

    subgraph pipeline["Pipeline (src/)"]
        direction TB
        ing["Ingestion<br/>pdf_loader, document_processor"]
        chunk["Chunking<br/>text_chunker"]
        ret["Retriever<br/>semantic + BM25, RRF, rerank"]
        qa["QuestionAnswerer<br/>prompt, citations, abstention"]
    end

    svc --> ing --> chunk
    svc --> ret
    svc --> qa --> ret

    chunk -- "embed chunks" --> ollama
    ret -- "embed question" --> ollama
    qa -- "chat" --> ollama[("Ollama<br/>nomic-embed-text<br/>llama3.2")]
    chunk -- "store" --> chroma[("ChromaDB<br/>chroma_db/")]
    ret -- "search" --> chroma
    ret --> bm25["BM25 index<br/>(in memory)"]
    ret --> rerank["Cross-encoder<br/>fastembed, ONNX on CPU"]
```

| Layer | Responsibility | Why it is separate |
|---|---|---|
| `app/ui.py` | Upload, delete, ask, show answer, citations and passages | Uses only the HTTP API, so the UI can be replaced without touching the pipeline |
| `app/api.py`, `app/schemas.py` | Validation, status codes, request logging | Keeps HTTP concerns out of the pipeline |
| `src/service.py` | Long-lived objects, upload rules, write lock | Same behaviour from the API, scripts and tests; tests inject fakes |
| `src/ingestion`, `src/chunking`, `src/indexing.py` | PDF to verified chunks in the store | Each step can be inspected with its own script |
| `src/retrieval` | Question to the best five passages | Retrieval is evaluated on its own, before any LLM call |
| `src/generation`, `src/answering.py` | Prompt, LLM call, citation parsing and checks | The answer is only shown if it cites the given passages |
| `src/evaluation` | Retrieval metrics, answer checks, latency statistics | Numbers in the docs come from here, not from hand-written tables |

## Indexing a PDF

```mermaid
flowchart LR
    pdf[/PDF upload/] --> v{"Valid?<br/>.pdf, size, %PDF- header,<br/>not encrypted, has text"}
    v -- no --> err["400 / 413 / 415<br/>file not kept"]
    v -- yes --> pages["Text per page<br/>cleaned, page numbers kept"]
    pages --> dup{"Same content under<br/>another name?"}
    dup -- yes --> conflict["409"]
    dup -- no --> chunks["Chunks<br/>800 chars, 150 overlap,<br/>never across pages"]
    chunks --> emb["Embed in batches<br/>nomic-embed-text"]
    emb --> store["Remove old chunks of this file,<br/>write new ones to ChromaDB"]
    store --> keep["Copy PDF to data/raw/,<br/>rebuild BM25"]
```

- The document id is a hash of the file content, so the same file uploaded
  again replaces its chunks instead of adding duplicates.
- Every chunk keeps filename, page number and position, which is what a
  citation points back to.
- Old chunks are removed only after the new embeddings were computed, so a
  failed embedding call leaves the previous version searchable.
- Uploads are processed in a temporary folder; a file that fails any step is
  not kept.
- `scripts/build_index.py` also checks every stored chunk against the text of
  the page it claims to come from.

## Answering a question

```mermaid
sequenceDiagram
    participant C as Client (UI or curl)
    participant A as API
    participant R as Retriever
    participant O as Ollama
    participant Q as QuestionAnswerer

    C->>A: POST /ask {question, filenames?}
    A->>A: validate (1-1000 chars, known files)
    A->>Q: answer(question)
    Q->>R: retrieve(question, top 5)
    R->>O: embed question
    R->>R: Chroma top 20 + BM25 top 20
    R->>R: reciprocal rank fusion
    R->>R: cross-encoder rerank, keep 5
    R-->>Q: passages with scores
    alt best cosine similarity < 0.5
        Q-->>A: abstain, no LLM call
    else
        Q->>O: system rules + numbered passages [1]..[5]
        O-->>Q: reply with [n] citations
        Q->>Q: map [n] to file and page, drop invalid numbers
        Q->>Q: no valid citation: abstain
        Q->>Q: numbers in cited sentences must be on the cited page
    end
    Q-->>A: answer, citations, warnings, timings
    A-->>C: JSON + X-Request-ID
```

The pipeline does not rely on the model to stay within the documents. Three
checks run on every question:

1. **Relevance guard.** If no passage is similar enough to the question, the
   pipeline abstains before calling the LLM.
2. **Citations required.** A reply without a valid `[n]` is replaced by the
   fixed sentence "I could not find the answer in the provided documents."
   The raw reply is kept in `model_text` for debugging.
3. **Number check.** Each number in a cited sentence must appear on the
   cited page; otherwise a warning is returned with the answer.

## Where time goes

Measured with `scripts/measure_latency.py` (numbers in the README). On CPU
the LLM takes about 97% of the time: reading the ~1,100-token prompt is the
largest part, then writing the answer. Retrieval takes about a second, and
the cross-encoder reranker is most of that; embedding the question, the
vector search and BM25 together take around 0.1 s.

## Logging

Every API request gets an id (`X-Request-ID`, reused from the caller if it
is a safe string). The request log line and the pipeline events inside it
(`retrieve`, `answer`, `abstain`, `document_added`, `document_removed`)
carry that id, stage timings and token counts. Console output is text or
JSON (`LOG_FORMAT`); the optional file (`LOG_FILE`) is always JSON lines and
can be summarised with `scripts/measure_latency.py --log`. Question and
answer text are not logged.

## Design choices

The reasons behind each choice, and what was measured before making it, are
in [DECISIONS.md](DECISIONS.md). Evaluation results are in
[EVALUATION.md](EVALUATION.md).
