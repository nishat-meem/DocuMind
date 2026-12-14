# Project summary

A short explanation of DocuMind: what it is, how it works, what was
measured and what is still weak. Details are in
[ARCHITECTURE.md](ARCHITECTURE.md), [DECISIONS.md](DECISIONS.md) and
[EVALUATION.md](EVALUATION.md).

## In one paragraph

DocuMind answers questions about a set of PDFs and cites the document and
page for every statement. When the documents don't contain the answer, it
says so instead of guessing. Everything runs on one laptop: PyMuPDF for
text, ChromaDB for vectors, Ollama for the embedding model and a 3B LLM, a
cross-encoder for reranking, FastAPI and Streamlit on top. The pipeline is
written without a RAG framework so that each step can be tested and
measured on its own. On a 30-question evaluation set the right pages reach
the model for every answerable question, and 21 of 29 scored answers pass
the automatic checks; the remaining failures are in generation, not
retrieval.

## The problem

Company policies are spread across PDFs that contradict each other in
places. A chatbot that answers from general knowledge, or that does not
show where an answer came from, cannot be trusted for this. The
requirements were:

- answers only from the documents, with document and page;
- a clear refusal when the documents don't cover the question;
- no document content sent to an external service.

## How it works

1. **Ingestion.** Validate the PDF, extract text page by page, clean it,
   and keep the page number with every piece of text.
2. **Chunking.** 800-character chunks with 150 characters of overlap. A
   chunk never spans two pages, so every citation points to one page.
3. **Retrieval.** The question goes through semantic search (ChromaDB,
   `nomic-embed-text`) and BM25 keyword search. The two result lists are
   merged with reciprocal rank fusion, and a cross-encoder reorders the
   candidates. The top five passages are kept.
4. **Generation.** The passages are numbered `[1]`..`[5]` in the prompt and
   `llama3.2` must cite them. Temperature is 0.
5. **Checks after generation.** Citations are mapped back to file and page;
   numbers that don't match a passage are dropped. A reply with no valid
   citation becomes a refusal. Numbers in a cited sentence must appear on
   the cited page, otherwise a warning is shown.
6. **Serving.** FastAPI with Pydantic validation and specific error codes;
   a Streamlit UI that only uses the API.

## Decisions backed by measurements

| Question | What was measured | Result |
|---|---|---|
| Semantic, keyword or both? | 6 retrieval methods on 26 answerable questions | Hybrid + rerank: hit@1 96% vs 81% for either method alone |
| Does better retrieval give better answers? | Full runs A (semantic) and B (hybrid + rerank) | 17 → 21 passes, fact recall 82% → 94%, no question got worse |
| Bigger chunks? | 4 chunk sizes on temporary indexes | Same hit@1; 1200-char chunks need ~45% more prompt tokens, and the prompt is the slow part on CPU |
| Group passages by document? | Full run C | 2 more passes but 3 regressions, lower fact recall; not adopted |
| Can a score threshold detect out-of-scope questions? | Score distributions of in- and out-of-scope questions | No clean split for cosine or reranker scores; the threshold only catches clearly unrelated questions, citations do the rest |

## Results

On the synthetic corpus (3 PDFs, 9 pages, 21 chunks), default
configuration:

- retrieval: hit@1 96%, hit@5 100%;
- answers: 21 of 29 pass automatic checks, fact recall 94%;
- refusals: 3 of 4 out-of-scope questions refused (the 4th says the topic
  isn't covered but still cites a passage); 0 of 26 answerable questions
  refused;
- all 8 remaining failures are generation failures by the 3B model;
- about 30 s per answer on CPU, almost all of it in the LLM.

## What is still weak

- The 3B model sometimes cites the wrong passage number, cites numbers that
  don't exist, or uses only one passage when the answer needs two. Conflict
  questions fail for this reason.
- The evaluation set is small, written by the same person as the corpus,
  and was also used to pick the configuration.
- The manual reading of answers was done with the AI assistant that helped
  build the project and still needs a human review.
- No authentication, single process, answers are not streamed.

## What I would do next

1. Try a larger local model on a GPU and rerun the same evaluation; the
   failures are in generation, so this is where most gain is expected.
2. Ask the model to quote the supporting sentence for each citation and
   verify the quote against the passage, instead of checking numbers only.
3. A larger, held-out question set written by someone else.
4. Stream answers to the UI, and move indexing to a background job.
5. OCR for scanned PDFs (pages without text are reported, not read).

## Common questions

**Why no LangChain or LlamaIndex?** The pipeline is about 1,100 lines, not
counting the API and the evaluation code. Writing
it directly made every step testable with fakes, and the evaluation could
attribute each failure to retrieval or generation. A framework would make
sense with more data sources or agents.

**Why BM25 as well as embeddings?** Product names, phone extensions and
other exact terms are found reliably by keywords and less reliably by
embeddings. Fusion gave the best of both.

**How do you stop hallucinations?** It can't be fully prevented with a 3B
model, so the pipeline makes them visible: no citation means no answer,
invalid citation numbers are removed, and numbers are checked against the
cited page. What remains is measured in the evaluation.

**Why are answers so slow?** CPU inference. Reading a ~1,100-token prompt
runs at roughly 40-60 tokens/s on this machine, so most of the time is
spent before the first word of the answer. Retrieval takes about a second,
most of it in the reranker.

**How would this scale?** ChromaDB and BM25 are fine for thousands of
chunks. For more, the keyword index would need to be persistent and shared
(for example a search engine), indexing would move to a queue, and the LLM
to a GPU server.
