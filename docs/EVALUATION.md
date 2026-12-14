# Evaluation

Measured on the synthetic sample corpus (3 policy PDFs, 9 pages, 21 chunks)
with `llama3.2` (3B) on CPU. All numbers come from the scripts named below
and can be reproduced. They describe this small corpus and question set and
should not be read as general performance figures.

## Question set

`data/eval/questions.json`: 30 questions, written before the retrieval
methods were compared (3 were added in Milestone 7).

| Category | Questions | Expected behaviour |
|---|---|---|
| single document | 5 | answer |
| paraphrased (different words than the text) | 5 | answer |
| exact term (product names, phone extension) | 3 | answer |
| precise page | 2 | answer |
| multi-document | 2 | answer from both documents |
| multi-page | 2 | answer from both pages |
| conflict between documents | 2 | state both rules |
| keyword trap (word appears in an irrelevant passage) | 3 | answer from the right page |
| ambiguous | 1 | ask or list the options |
| partial (one half not covered) | 1 | answer one half, say the other is not covered |
| out of scope | 4 | abstain |

Each question lists every page that holds part of the answer, a reference
answer, and the facts an answer must contain (for example `28`, or
`one hour` / `1 hour`).

## How answers are scored

`scripts/evaluate_answers.py` runs every question through the full pipeline
and checks each answer automatically:

- **facts**: every required fact appears in the answer (case-insensitive,
  with alternatives);
- **citations**: at least one cited page is a relevant page; for conflict
  questions both documents must be cited;
- **citation check**: no number in a cited sentence is missing from the
  cited page;
- **abstention**: out-of-scope questions must be refused, answerable ones
  must not;
- **ambiguous** answers are not scored automatically ("review").

Each failure is attributed to a stage: **retrieval** if the relevant pages
never reached the model, otherwise **generation**.

The checks are string and page comparisons, so every verdict can be traced.
An LLM judge was not used: the only local model is the 3B model being
evaluated, and RAGAS would add LangChain, which this project avoids for now.
The checks miss things a reader would catch, so the answers of the default
configuration were also read one by one (see below).

## Retrieval (scored separately from answers)

`scripts/compare_retrieval.py`, top-5, page level, 26 answerable questions.

| Method | hit@1 | hit@5 | all relevant pages @5 | MRR | ms per question |
|---|---|---|---|---|---|
| semantic | 81% | 96% | 92% | 0.86 | 52 |
| bm25 | 81% | 92% | 92% | 0.84 | <1 |
| hybrid (RRF) | 88% | 96% | 92% | 0.91 | 52 |
| semantic + rerank | 96% | 100% | 96% | 0.97 | 628 |
| **hybrid + rerank** (default) | **96%** | **100%** | **96%** | **0.97** | 600-940 |

The one rank-1 miss of hybrid + rerank is the partial question ("How many
vacation days do I get, and do I get a company car?"): the company-car half
pulls travel pages ahead, and the leave page is ranked 5th.

### Chunk size (hybrid + rerank)

Each setting was indexed into a temporary store
(`compare_retrieval --chunk-size N --overlap M`).

| Chunk / overlap (characters) | Chunks | hit@1 | all@5 | Prompt with 5 chunks |
|---|---|---|---|---|
| 400 / 100 | 45 | 96% | 92% | ~600 tokens |
| **800 / 150** (default) | 21 | 96% | 96% | ~1,100 tokens |
| 1200 / 200 | 17 | 96% | 100% | ~1,600 tokens |
| 3000 / 0 (one chunk per page) | 9 | 92% | 100% | ~3,700 tokens |

Larger chunks look better on all@5 partly because five large chunks cover
most of a 9-page corpus. They also make the prompt longer, and reading the
prompt is the slow part on CPU (~45 tokens/s). 800/150 was kept; the
answer-level effect of 1200/200 was not measured.

## Answers

Three configurations, 30 questions each, model unloaded before each run.
`evaluate_answers --compare "data/eval/results/answers_*.json"`.

| Run | Retrieval | Passages in prompt | Pass | Fail | Accuracy* | Fact recall | Citation precision | Citation recall | Failures: retrieval / generation | Median s |
|---|---|---|---|---|---|---|---|---|---|---|
| A | semantic | best first | 17 | 12 | 59% | 82% | 69% | 78% | 1 / 11 | 24.5 |
| **B** (default) | hybrid + rerank | best first | 21 | 8 | 72% | 94% | 83% | 81% | 0 / 8 | 27.6 |
| C | hybrid + rerank | grouped by document | 23 | 6 | 79% | 86% | 78% | 82% | 0 / 6 | 26.5 |

\* pass / (pass + fail); the ambiguous question is left for review in every run.

In all three runs, 3 of 4 out-of-scope questions were refused; the
"company car" question is discussed below. Answers citing a source number
that was never given (e.g. `[7]` with 5 sources): A 1, B 3, C 2.

### What changed between runs

- **A -> B** (better retrieval): 4 questions fixed, none broken. The
  "TripDesk password" question was A's only retrieval failure (the page was
  never retrieved). "What is extension 4444 for?" was refused in A, where the
  relevant passage was 4th; in B it was first and answered.
- **B -> C** (passages grouped by document instead of best first): 5 fixed
  (KeyVault, trip abroad, stolen phone conflict, partial, hotel booking),
  3 broken (doctor's note, meal allowance, expense contact). Grouping helps
  questions that need several passages from the same document; it hurts
  single-fact questions, because the best passage is no longer first.
  One of the broken ones is a refusal of an easy question (meal allowance).

Run B by category: single 5/5, paraphrased 5/5, keyword trap 3/3, precise
page 2/2, exact term 2/3, multi-document 1/2, multi-page 0/2, conflict 0/2,
partial 0/1, out of scope 3/4.

### Manual reading of run B

Every answer of the default configuration was read against its reference.
This reading was done with the AI assistant used to build the project and
should be confirmed by a human reviewer (`data/eval/results/review_*.md`
has a Reviewer field for each question).

| Reading | Questions |
|---|---|
| Correct | 21, of which 5 add confusing extra sentences (e.g. claiming a rule "differs" when nothing conflicts) |
| Partly correct | 8: right content with a wrong page cited (4), incomplete multi-source answer (3), ambiguous question answered without listing the options (1) |
| Wrong | 1: stolen phone conflict, only the 48-hour rule is given and the stricter 1-hour rule is missing |

Where this differs from the automatic verdicts:
- "Am I entitled to a company car?" fails automatically in all runs, but
  the answers say the documents don't mention company cars, which is the
  right outcome. The checker treats any cited answer as "answered".
- "Which policies require me to use the VPN?" passes automatically, but the
  answer wrongly says the travel policy does not mention the VPN and cites
  a source `[8]` that doesn't exist.

## Failure analysis

Recurring problems, mostly in generation:

1. **Wrong source number.** The fact is right but the `[n]` points at
   another passage (KeyVault, expense deadline, vacation days cited to the
   travel policy). The citation check catches it when the fact is a number.
2. **Source numbers that don't exist** (`[6]`, `[7]`, `[8]` with 5 sources).
   Dropped and reported by the pipeline.
3. **Incomplete answers from several passages.** For multi-document,
   multi-page and conflict questions the model often uses one passage and
   ignores another that was in the prompt.
4. **Sensitivity to passage order.** The same passages in a different order
   change which rule of a conflict is reported (runs B and C, stolen phone).
5. **Extra, unsupported remarks** such as "this rule differs from [2]".
6. **Mixed questions** pull retrieval towards one half of the question.

Retrieval caused one failure in run A and none in B and C: in the default
configuration the evidence reached the model for every question, and the
remaining errors come from the 3B model.

## Decisions taken from these results

| Decision | Reason |
|---|---|
| Keep hybrid + rerank | Best retrieval, and better answers than semantic only (21 vs 17 passes, fact recall 94% vs 82%) with no question getting worse. |
| Keep passages ordered best first (`SOURCE_ORDER=score`) | Grouping by document passed 2 more questions, but changed 8 results in both directions, lowered fact recall (86% vs 94%) and refused an easy question. A difference of 2 out of 29 is not reliable. Available as `SOURCE_ORDER=document`. |
| Keep 800 / 150 chunks | Same hit@1 as the alternatives, half the prompt of 1200 / 200. |

## Limitations of this evaluation

- 30 questions on a 9-page corpus written by the same author as the
  questions; one question moves accuracy by ~3.5 points.
- The question set was also used to choose the configuration; there is no
  held-out set.
- Automatic checks are string matches. They miss wrong statements that do
  not contain a checked fact, and they can fail correct answers worded in an
  unexpected way.
- One run per configuration. Temperature is 0, so reruns give the same
  answers, but small changes to the prompt or passage order change answers,
  as runs B and C show.
- CPU only; timings are for this machine.

## Reproduce

```powershell
.\.venv\Scripts\python.exe -m scripts.build_index --reset
.\.venv\Scripts\python.exe -m scripts.compare_retrieval
.\.venv\Scripts\python.exe -m scripts.evaluate_answers --mode semantic --no-rerank --label A_semantic
.\.venv\Scripts\python.exe -m scripts.evaluate_answers --label B_hybrid-rerank
.\.venv\Scripts\python.exe -m scripts.evaluate_answers --order document --label C_hybrid-rerank_doc-order
.\.venv\Scripts\python.exe -m scripts.evaluate_answers --compare "data/eval/results/answers_*.json"
```
