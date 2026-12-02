# Traceable Biomed Agentic RAG · Multi-Agent Decision Traces with Citation Provenance

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-160%20passing-brightgreen.svg)](tests)
[![CI](https://github.com/a2012s/traceable-biomed-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/a2012s/traceable-biomed-agentic-rag/actions)

[中文文档](README.md)

A reference implementation of multi-agent Agentic RAG built on **LangGraph**. Four domain-specific
agents retrieve in parallel; a cross-domain fusion node and a reflective Critic gate the result before
generation, so every claim carries a traceable citation.

> A domain-agnostic skeleton: planning and reflection live in the graph; domain knowledge lives in
> three replaceable modules (corpus, prompts, tools). See [docs/architecture.svg](docs/architecture.svg)
> for the full flow.

![Architecture](docs/architecture.svg)

> ⚠️ **Data notice**: The bundled corpus is fictional teaching data. PMID / NCT identifiers are not
> associated with real records. **Not for any real medical decision.** See [DISCLAIMER.md](DISCLAIMER.md).

---

## 1. Quick Start

```bash
git clone git@github.com:a2012s/traceable-biomed-agentic-rag.git
cd traceable-biomed-agentic-rag

# No API key needed: Mock rule engine + local TF-IDF vectors + in-memory Qdrant, fully offline
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[real-vector]"

python run.py "What is the diagnostic criteria for MS?"
python eval.py                                  # retrieval evaluation, seconds, no tokens burned
python -m unittest discover -s tests -t .       # 160 unit / behavior tests
```

`pip` works too: `pip install -e ".[real-vector]"`.

### Interactive Web Demo

A single page renders the runtime state directly: a decision-chain timeline (parallel fan-out and
reflection loop-back), evidence cards after cross-domain fusion, and clickable inline citations that
jump to the corresponding evidence.

```bash
uv pip install -e ".[web]"
uvicorn web.server:app --host 127.0.0.1 --port 8765
# open http://127.0.0.1:8765
```

The backend forces `LLM_PROVIDER=mock` before importing any business module — even if your local
`.env` holds a real key, the demo page will never trigger a paid call. Only `WEB_ALLOW_REAL_LLM=1`
lifts that guard. On shared deployments the page forwards `sharecode` to API requests.

## 2. Switching to a Real Model

```bash
cp .env.example .env
```

Fill in the key for any OpenAI-compatible provider (`LLM_PROVIDER` selects which one):

| Provider | `LLM_PROVIDER` | Required key |
|---|---|---|
| OpenAI | `openai` | `OPENAI_API_KEY` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` |
| Alibaba Cloud Bailian | `dashscope` | `DASHSCOPE_API_KEY` |

An empty key or `LLM_PROVIDER=mock` falls back to the rule engine; the pipeline still runs.

**Latency tip**: If the main model is a reasoning model (e.g. `qwen4-max-preview`), point
`CHEAP_MODEL` at a non-reasoning one (e.g. `qwen-plus`) — query rewriting uses the cheap tier.
Measured: the rewriting node dropped from 134s to 12s, end-to-end from 265s to 30s.

## 3. What It Actually Solves

The problem with generic RAG isn't "no retrieval" — it's **not knowing when retrieval is wrong**:
single-path recalls miss, relevant hits rank low, retrieved content is off-topic, and generation
fills gaps with invention. This project puts one engineering constraint on each link:

| Stage | Approach | Problem removed |
|---|---|---|
| Query Rewriting | UMLS-style abbreviation sense disambiguation + multi-query expansion | "Wrong phrasing → wrong retrieval" (MS = multiple sclerosis / mass spectrometry) |
| Three-way hybrid recall | BM25 exact match + Qdrant HNSW vectors + KG concept expansion, fused with RRF | Single retriever blind spots: drug/gene names via BM25, semantics via vectors, concepts via KG |
| Cross-domain fusion | Dedupe by `doc_id` → global re-rank by score → drop fragments below 50% of the best | Concatenating each domain's Top-k hides all but the first domain; generic terms pollute citations |
| Critic reflection | Require ≥1 high-level evidence, ≥2 independent sources, ≥2 matched entities; otherwise loop back with an iteration cap | "Generating anyway when evidence is insufficient" |
| Human-in-the-loop checkpoint | When the graph would otherwise retrieve another round, it pauses at `human_review` with a review sheet; the human picks continue / refine with a note / abort and the graph resumes | "The mechanism can't tell whether to continue, so it either burns budget or refuses flatly" |
| Citation validation | Every citation in the answer must exist in the evidence set | Fabricated citations (the most detectable form of hallucination) |
| Out-of-corpus refusal | Score with "original question + abbreviation expansion" only, never the rewritten generic terms | Rewriter-added "systematic review" makes any document look relevant → false grounding |

## 4. Measured Results (offline, reproducible)

A 56-case golden set (44 dev / 12 test) covering four data domains, abbreviation disambiguation,
cross-domain distractors, long-guideline details, and single-document questions. Relevance is graded
on three levels (2 = essential / 1 = supporting), so besides Recall / MRR / Precision we can also
report **nDCG@5** and **essential-evidence recall** — under binary relevance, "essential document at
rank 1" and "at rank 5" score identically, and only nDCG can tell them apart.

Each row below changes exactly one variable, on the same golden set and the same embedding.
Reproduce with `python scripts/ab_eval.py`.

| Configuration | Recall@5 | MRR | nDCG@5 | Essential recall | P@5 | ms/query |
|---|---|---|---|---|---|---|
| RRF straight (no re-rank) | 0.790 | 0.693 | 0.638 | 0.830 | 0.397 | 0.4 |
| **+ built-in re-rank (default)** | **0.818** | **0.797** | **0.749** | **0.893** | 0.412 | 1.0 |
| + chunking 320 | 0.802 | 0.803 | 0.738 | 0.857 | 0.403 | 1.5 |
| hash vectors instead of tfidf | 0.524 | 0.521 | 0.448 | 0.637 | 0.200 | 0.9 |
| entity linking off | 0.827 | 0.807 | 0.758 | 0.911 | 0.415 | 1.0 |

End-to-end (`LLM_PROVIDER=mock python eval.py --full`): Recall 0.821 / MRR 0.783 / nDCG 0.733 /
citation precision 0.454 / citation support rate 0.964 / distractor leakage 0.304 /
evidence sufficiency 0.839.

What this table is really about is not "the default is best" but **every change can be falsified by
metrics**:

1. **Re-ranking is the only large positive**: MRR 0.693 → 0.797, nDCG 0.638 → 0.749. The cost is
   latency, 0.4ms → 1.0ms per query — and that is still only IDF-weighted cosine. Swapping in a real
   cross-encoder moves latency into the tens of milliseconds; that is where the real trade-off lives.
2. **Chunking does not pay off on this corpus, so it is off by default**: Recall 0.818 → 0.802,
   nDCG 0.749 → 0.738. The mechanism is explainable: TF-IDF similarity is driven by "does the query
   term occur", and long documents have no dense-vector problem of topic dilution, so chunking has
   nothing to gain — while small chunks amplify generic-word collisions (`No mass effect` recalled by
   `mass spectrometry`). The implementation is kept complete (`CHUNK_SIZE=320` turns it on) together
   with parent-window backfill centred on the matched sentence.
3. **Hash vectors are half as good** (nDCG 0.448 vs 0.749). "Runs offline" and "is usable" are
   different things: a crc32 projection has no semantics, so synonym queries miss outright. The
   default tfidf backend is the offline-usable floor, not the ceiling.
4. **Entity linking is globally a small negative but genuinely fixes its target failure mode.**
   Globally, recall 0.818 → 0.827 with linking off, i.e. within noise. Restricted to the six
   homograph-collision questions, cross-sense contamination drops 0.233 → 0.088. The price is that
   down-weighting pushes some *correct* documents below the fusion threshold (evidence count 8 → 5),
   so multi-document questions lose recall — "cite one fewer wrong document" traded for "recall one
   fewer right document", deliberately.

> Small-sample caveat: with n=56 the 95% bootstrap interval is still ±0.09 wide; differences of 0.01
> in the table are not signal. The split report agrees: dev (44) recall 0.830 / test (12) 0.778.
> These numbers are for **regression comparison**, not a production-accuracy claim.

### 4.1 Generation side: does it refuse when it should, does the answer stay inside the evidence

Retrieval metrics only answer "were the right documents found". Where RAG actually breaks is on the
generation side, and it breaks in two **opposite** ways:

- **Failing to refuse** (false grounding): an out-of-corpus question gets a confident answer anyway.
  A wrong answer gets caught; false grounding looks well-sourced, so a reader never notices.
- **Overstating the evidence**: every citation is legitimate, but the conclusions are not supported
  by them. Quote validation only proves "the quoted span comes from that document" — not "that span
  is the same claim", and certainly not "there is no second, uncited claim".

Two deterministic metric sets cover this (`src/eval/negative_set.py`, `src/eval/faithfulness.py`).

**Negative set and abstention** (20 out-of-corpus questions in three difficulty tiers —
unrelated / adjacent / edge; per-case verdicts land in `negative_cases.jsonl`):

| Metric | mock | real model |
|---|---|---|
| Abstention rate | 1.000 | 1.000 |
| Clean refusal rate (refused without dragging in noise) | 0.850 | 0.850 |
| Refusal with noise evidence | 0.150 | 0.150 |
| False-grounded cases | 0 | 0 |
| Abstention recall / precision | 1.000 / 0.690 | 1.000 / 0.690 |
| Over-refusal rate (in-corpus but refused) | 0.161 | 0.161 |

> The two columns being identical is not a coincidence: **the refusal decision is made by the
> evidence-sufficiency gate before the generation model runs**, and both evaluations share the same
> retrieval backend — refusal behavior is a pipeline property, not an LLM property.

Confusion matrix TP=20 (correct refusal) / FP=9 (over-refusal) / FN=0 (false grounding) /
TN=47. All four have to be read together: false grounding drags the recall down while the precision
may stay high, so reporting one number alone hides the most dangerous failure. Over-refusal (FP) is
not necessarily a bug — some questions genuinely lack evidence — so the report lists them one by one
for human review instead of scoring them as an error rate.

**Claim-level faithfulness**: the answer is split into claim segments, each segment carries its own
citation tags, and each segment is verified against the evidence it cites
(real-model column: qwen-max full run over 56 cases, recomputed offline under the final definitions —
reproduce with `python scripts/recompute_faithfulness.py eval_runs/20261202T101129Z`):

| Metric | mock | real model |
|---|---|---|
| `citation_coverage` (claims that carry a source) | 1.000 | 0.864 |
| Checkable rate (of the sourced claims) | 1.000 | 0.882 |
| Faithfulness (checkable claims supported by their evidence) | 1.000 | 0.873 |
| Loose variant without the numeric gate | 1.000 | 0.943 |
| Mean term coverage / numeric fidelity | 1.000 / 1.000 | 0.925 / 0.971 |

> **The mock faithfulness numbers are trivial**: the mock answer is assembled from the evidence
> text itself, so citations and coverage always hit. 1.000 proves the evaluation pipeline works,
> not that the system is faithful. The real-model column is the actual measurement.

Five calibration details matter (implementation details and rationale live in the `src/eval/faithfulness.py`
module docstring; each rule's behavior is pinned by a test in `tests/test_faithfulness.py`):

1. **Only cross-lingually comparable content is verified.** The corpus is English abstracts and the
   real model answers in Chinese; whole-token coverage sits around 0.1 on real-model answers — it
   measures the language gap, not hallucination. So only numbers and Latin-script entities
   (L858R / osimertinib / OS) are verified; Chinese content words are excluded from the denominator
   and counted separately as "not surface-verifiable".
2. **Numbers get their own hard gate.** "38.6" and "88.8" differ by 0.2 in token coverage, but the
   number *is* the claim in medical QA. The only tolerated error is the evidence value rounded to
   the claim's own precision (38.6 → 39 hits, 38.6 → 88.8 does not).
3. **Acronyms and layout noise are not evidence.** All-caps abbreviations (NMOSD / DMT / OS) stay
   out of the coverage ratio — the evidence spelling out a term while the answer abbreviates it is
   the norm, not a mismatch. List indexes ("1)"), evidence levels ("level 1") and numbers inside a
   negation scope ("95% CI not provided") are stripped before the numeric gate.
4. **Split sentences even when the Chinese full stop has no trailing space.** 53 of 56 real answers
   are fused runs like "……[NCT04925583]。因此……". Without splitting, several claims collapse into one
   segment — and if the fused segment mentions "not provided" once, the *whole segment* (real claims
   included) gets exempted from the numeric gate as a gap statement. Full-width sentence-end
   punctuation never appears inside decimals, so it splits unconditionally; the ASCII period must
   require trailing whitespace, or "38.6" gets cut in half.
5. **Gap statements belong in no denominator.** "The evidence does not provide 95% CI" honestly
   reports the evidence boundary — it is not a conclusion drawn from evidence, and no citation can
   be attached to what evidence lacks. 47% of the 109 unsourced segments in the real run were such
   statements; without this classification, honesty is punished by `citation_coverage`.

> None of these rules were guessed: they were found by running the metric against real model
> outputs claim by claim — every rule has a test in `tests/test_faithfulness.py` that pins its
> behavior, with the real-output pattern that triggered it documented in the test and module
> docstring. And when the definition changes you don't have to re-run the
> model: per-case details store the answer and the evidence text, so
> `python scripts/recompute_faithfulness.py` recomputes offline.
> The real-model column above is that offline product. The definition fix took three steps:
> fused-sentence era (citation_coverage 0.852) → sentence split only (0.791) →
> plus gap-statement exemption (0.864). Checkable rate moved 0.676 → 0.882 in lockstep, while
> faithfulness itself stayed at 0.873 across all three — it is robust to segmentation and
> denominator choices, which is exactly why it must be reported alongside the other two.

## 5. Code Layout

```
src/
├─ agents/
│  ├─ graph.py        state machine: conditional edges, fan-out / fan-in, reflection, HITL interrupt, checkpointer
│  ├─ nodes.py        orchestrator / rewriter / tool use / domain agents (factory) / fusion / critic / review / refuse / generate
│  ├─ prompts.py      centralized prompts for iteration and evaluation
│  └─ tool_params.py  tool argument extraction: query ∩ corpus vocabulary, no hardcoded domain nouns
├─ rag/
│  ├─ retriever.py    BM25 + vector + KG recall, fused with RRF; parent-document table + window backfill
│  ├─ reranker.py     IDF-weighted cosine scoring (cross-encoder placeholder) + fusion + evidence window
│  ├─ chunking.py     sentence-boundary chunking + parent-child retrieval (off by default, see §4)
│  ├─ embedding.py    pluggable embeddings: hash / tfidf / api (real model)
│  └─ vector_store.py Qdrant local HNSW + numpy fallback behind one interface
├─ tools/biomedical.py  single ToolSpec registry: Pydantic validation, async, error bifurcation, MCP schema
├─ eval/               golden set (56 graded cases), retrieval/generation metrics (nDCG), negative set,
│                     claim-level faithfulness, runner (bootstrap CI, per-case jsonl)
├─ deps.py             lazy dependency container (import does not build an index)
├─ state.py            shared state and reducers (dedup-accumulate / additive metering)
└─ llm.py              real/Mock dual mode, tiered routing, exponential backoff, real token accounting

web/
├─ server.py           FastAPI: /api/ask (with the interrupted contract), /api/ask/resume, SSE, metrics
└─ index.html          single-page demo: decision chain, evidence cards, citation highlight, review panel
```

## 6. Design Decisions and Why

| Decision | Approach | Why |
|---|---|---|
| Split agents by data domain, not by function | literature / clinical / report / kg each own their source and tools | Domains are heterogeneous with different permission boundaries; splitting enables parallel recall, independent scaling, and separate evaluation |
| State machine over prompt chain | `StateGraph` + conditional edges + `MemorySaver` | Reflection is a cyclic graph requiring explicit iteration caps and resumability; a conversational chain can't express rollback |
| Separate recall from scoring | Rewritten query is used for **recall only**; scoring uses "original question + abbreviation expansion" | Widening recall inevitably introduces generic terms; scoring with them makes unrelated topics look "covered" |
| Accumulate evidence with dedupe, not reset | Reducer merges by `doc_id`, keeping higher scores | The earlier "reflection clears evidence" design discarded valid evidence from prior rounds, so more reflection made results worse |
| Pick the sense by context for ambiguous abbreviations | Cue-word table (diagnosis/imaging → disease sense; quantification/chromatography → method sense); keep all senses only with no cue | Expanding every sense makes a "diagnostic criteria" question retrieve and cite mass-spectrometry methodology papers |
| Relative-score cutoff after fusion | Drop fragments below 50% of the best evidence | An accidental single-term hit (`mass effect` colliding with `mass spectrometry`) pollutes citations; absolute thresholds aren't comparable across queries |
| Lazy dependency loading | `lru_cache` in `deps.py` | Building an index at module import makes every import pay the full cost and prevents tests from injecting replacements |
| Error bifurcation | Timeout / 429 → exponential backoff; invalid args / unknown tool → fail immediately | The former is recoverable and worth retrying; the latter only amplifies cost |
| Single registry | `ToolSpec(name, schema, handler, description)` | Handlers and schemas maintained separately meant forgetting one when adding a tool; now MCP schemas export directly |
| LLM-driven tool selection | `tool_use` node runs in parallel with the rewriter; the model picks tools from their schemas and results enter the evidence chain | A fixed tool mapping is trace decoration; measured +0.014 Precision and +0.014 citation precision on the default config |
| Multi-turn passes text, not state | `history` feeds Q/A text to the rewriter for coreference only; the thread's internal state is not reused | Reusing state leaks the previous turn's evidences/reflection_count into a new question — the classic "conversation gets worse over time" bug |
| HITL as an in-graph interrupt, not an external queue | `interrupt()` pauses at `human_review`; `Command(resume=...)` continues from that point | The checkpoint holds the paused state, so a human decision doesn't re-run prior retrieval and reflection; an external queue would have to persist intermediate state itself |
| HITL off by default | `HITL_ENABLED=0`; only the web demo turns it on | `eval.py` and batch jobs are unattended — an interrupt leaves the process waiting for a human and would hang offline evaluation |
| Hold out an evaluation split | 12 cases split 9 dev / 3 test; test is not tuned on; per-case jsonl plus bootstrap CI | Tuning and reporting on the same cases is optimistic; the split report shows dev Recall 1.000 vs test 0.667 |
| Tests forced offline | `tests/__init__.py` sets `LLM_PROVIDER=mock` | Otherwise local test runs hit the paid API in `.env` (happened in practice) |

## 7. What's Real vs. Simulated

Honest labeling beats looking complete — stating real boundaries lets users judge whether the project fits their needs:

| Module | Status |
|---|---|
| LangGraph orchestration, conditional edges, reflection, state reducers | ✅ Real implementation |
| Three-way recall + RRF + re-ranking + evidence window | ✅ Real algorithms (re-ranking is feature scoring, not a neural model) |
| Qdrant local HNSW / numpy fallback / index rebuild on dimension change | ✅ Real implementation |
| TF-IDF embedding | ✅ Real computation (offline, not a semantic model) |
| hash embedding | ⚠️ Fallback, semantically weak; crc32 projection makes it reproducible across processes (not randomized `hash()`) |
| Cross-encoder re-ranking | ⚠️ Simulated with IDF-weighted cosine + priors; swap `score()` for bge-reranker |
| Four biomedical tools | ⚠️ Backed by local corpus; replace `pubmed_search` etc. with real APIs |
| LLM tool selection | ✅ Real call chain (model output → Pydantic validation → dispatch → reranker → evidence); mock mode simulates it with domain rules |
| Multi-turn coreference | ⚠️ Context passing and cache isolation are real; mock mode resolves by vocabulary lookup, a real model does it via prompt |
| 95% confidence intervals | ✅ Bootstrap resampling; but with n=12 the interval is wide, so it expresses uncertainty rather than significance |
| Human-in-the-loop checkpoint | ✅ Real pause/resume through LangGraph `interrupt` + `Command(resume)`, with three distinct exits; how long the pause survives depends on the checkpointer |
| Critic | ⚠️ Rule-based (interpretable, zero cost), not an LLM judge |
| Corpus | ⚠️ Fictional teaching data, identifiers unrelated to real records |

Going production touches only three places: `build_index()` → real data source,
`EMBEDDING_BACKEND=api` → domain embedding, `CrossEncoderReranker.score()` → a real re-ranking model.
The orchestration layer stays untouched.

## 7.5 Production-Oriented Additions

All of the following are **off by default or degrade to original behavior**; the out-of-the-box
offline demo is unaffected. Configuration keys are in `.env.example`.

| Capability | Switch | Implementation and rationale |
|---|---|---|
| Persistent checkpoints | `CHECKPOINTER=sqlite` + `uv pip install -e ".[production]"` | Replaces `MemorySaver` so restarts / multiple workers can resume by `thread_id`; missing dependency falls back to memory with a warning |
| Concurrency and timeouts | `MAX_CONCURRENCY` / `REQUEST_TIMEOUT_S` | Web-layer `Semaphore` + `wait_for` prevent many requests from saturating retrieval threads |
| Observability | On by default | `X-Request-ID` spans headers and body; `/api/metrics` reports request counts, errors, P50/P95/P99, cache hit rate |
| Answer cache | `ANSWER_CACHE_TTL_S` | Key includes corpus digest, embedding/retrieval config, and model tier — a config change can't serve a stale answer |
| Entity linking | `ENTITY_LINKING=1` | `eGFR` (kidney function) and `EGFR` (gene) are homographs; the alternate sense is down-weighted, not hard-deleted. Globally it is a small negative (recall 0.818 → 0.827 with it off), but on the homograph-collision subset cross-sense contamination drops 0.233 → 0.088 |
| External re-ranking | `RERANKER_API_URL` | Batched POST `{query, texts}` → `{scores}` to a real cross-encoder (single `{query, text}` endpoints still supported); failures trip a circuit breaker and fall back to built-in scoring |
| Streaming endpoint | On by default | `POST /api/ask/stream` (SSE); currently one frame per completed pipeline — token-level requires changes to the generate node |
| Feedback loop | `FEEDBACK_ENABLED=1` | `/api/feedback` + `/api/feedback/summary`, transactional SQLite writes, **question hashes only, never raw text** |
| Retrieval robustness | `FUSE_MIN_KEEP` / `RRF_K` / `RERANK_CANDIDATES` | Fusion floor prevents "outlier best score → single evidence → guaranteed refusal"; RRF filters by domain before assigning ranks; re-ranking only sees the top N candidates |
| Cost gate | `MAX_TOKENS_PER_REQUEST` | Beyond the iteration cap, reflection also stops on a token budget or on zero new evidence, so exhausted queries don't spin |
| Re-ranker circuit breaker | `RERANKER_TIMEOUT_S` / `RERANKER_BREAKER_COOLDOWN_S` | Batched request (no per-document HTTP) + instance-level breaker that never mutates global config |
| Human-in-the-loop checkpoint | `HITL_ENABLED=1` | When the Critic finds evidence insufficient and the graph would retrieve again, `POST /api/ask` returns `interrupted=true` plus a review sheet; `POST /api/ask/resume` takes `thread_id` and a decision (see the snippet below) |

The three decisions: `approve` continues generating with the caveat (evidence unchanged, `grounded`
stays false); `refine` folds the human note into `query_focus` and runs one more retrieval round
(counted against `MAX_REFLECTIONS`, so repeated clicks can't bypass the cap); `abort` goes to a
dedicated `refuse` node and **never calls the generation model**.

```bash
# 1) Interrupt: the Critic finds the evidence insufficient, the graph pauses at human_review
curl -s localhost:8765/api/ask -H 'Content-Type: application/json' \
  -d '{"question":"Applications of mass spectrometry in serum protein quantification"}'
# → {"interrupted": true, "thread_id": "web-…", "review": {"critique": "…", "options": [...] }}

# 2) Resume with one of the three decisions, optionally with a note
curl -s localhost:8765/api/ask/resume -H 'Content-Type: application/json' \
  -d '{"thread_id":"web-…","decision":"refine","note":"serum protein quantification only"}'
# → {"interrupted": false, "review_decision": "refine", "reflection_count": 1, "answer": "…"}
```

Resuming a finished thread returns 409 (it never silently re-runs and charges twice); an unknown
`decision` returns 422.

Measured: `python -m unittest discover -s tests -t .` passes 160 tests; `python eval.py` and
`python eval.py --full` show no metric regression.

Still demo-scope and not claimed as done: real corpus and version filtering, token-level streaming,
cross-instance shared checkpoints/metrics/feedback (currently process-local), and rate limiting plus
authentication (currently only a concurrency cap). These need external resources; interfaces are
left in place rather than faked.

## 8. Domain Migration

Only three places bind to the domain: `src/data/corpus.py` (data source and chunking),
`src/agents/prompts.py` (terminology and evidence criteria), and `src/tools/biomedical.py` (external
tools). The state machine, reflection, fusion, citation validation, error bifurcation, and token
accounting are all domain-agnostic.

Moving to codebase Q&A (e.g. AOSP customizations) requires three additional pieces this project does
not claim to support: AST-level chunking (tree-sitter, don't break functions at character boundaries),
symbol indexing and call graphs (LSP / ctags to complete call chains), and a version dimension in
state (evidence tagged with branch/tag, Critic filtering cross-version evidence).

## 9. Known Limitations

- Only 27 documents (incl. 2 long guidelines), so retrieval metrics are optimistic; `retrieve_top_k=50`
  exceeds the corpus size, i.e. candidate filtering does nothing and the re-ranker sees everything
- TF-IDF has no semantics; synonym queries with different wording won't be recalled — switch to `EMBEDDING_BACKEND=api`
- The Critic uses rules, not an LLM judge; complex conflicting evidence is judged imprecisely
- In Mock mode the orchestrator and rewriter are rule engines covering only the sample phrasings
- Streaming emits one frame per completed pipeline, not token-level; the concurrency cap is a
  process-local `Semaphore` with no sharing across workers; the result cache is a process-local TTL
- Entity linking down-weights homograph collisions (cross-sense contamination 0.233 → 0.088 on that
  subset) but is still rule-based, not UMLS entity linking; `eGFR` (kidney function) and `EGFR`
  (gene) can still mis-recall in more complex contexts
- The re-ranker is an IDF-weighted cosine approximation, not a real cross-encoder; semantic
  paraphrase queries still need `EMBEDDING_BACKEND=api`
- Claim-level faithfulness only verifies **cross-lingually comparable** content (numbers,
  Latin-script entities). The semantic part of a Chinese claim ("this drug prolongs survival",
  no number and no English term) cannot be surface-verified and is counted as "not verifiable"
  rather than scored; covering it needs an NLI model or an LLM judge, deliberately not done here
  because it is not reproducible
- The numeric gate is strict about **derived** numbers: if the model derives "14% risk reduction"
  from HR 0.86, the derived value is not in the evidence and the claim is judged unsupported.
  The bias is toward "strict"; the report also gives the loose variant without the numeric gate,
  and the gap between them is the gate's sensitivity
- The negative set is 20 hand-written cases in three difficulty tiers; their distribution differs
  from real user questions, so an abstention rate of 1.000 means "no false grounding on these 20
  cases", not a system-wide abstention ability
- The HITL pause lives in the checkpointer: with `CHECKPOINTER=memory` (default) it is lost on
  restart and not shared across workers — production needs `sqlite`/Redis for reviews to survive
- With `HITL_ENABLED=1` the answer cache is neither read nor written (a cache hit would skip the
  graph entirely and the review step would never fire), so every request pays a full pipeline run

## 10. Five Core Design Takeaways

1. **Multi-agent isn't the goal**: "agentic" means retrieval decisions enter a reflective loop,
   independent of agent count. The reason for splitting here is heterogeneous data domains and
   tool-permission boundaries — not looking sophisticated.
2. **A cyclic graph needs a state machine**: Reflection rollback, iteration caps, and resumability
   can't be expressed as a prompt chain.
3. **Recall and scoring must be separated**: This is the root cause of "false grounding" —
   rewriting widens recall while simultaneously corrupting relevance judgment.
4. **Metrics must be able to falsify your choices**: Each row in §4 toggles one variable on the
   same golden set; the default is a measured trade-off, not a hunch. **Five** assumptions have been
   overturned by metrics and written back honestly: chunking off by default, entity linking's gain
   narrowed to the collision subset, parent backfill changed from "truncate the head" to "centre on
   the matched sentence", "token coverage can measure faithfulness" (it actually measures the
   language gap), and "a citation passing quote validation means the answer is faithful" (a valid
   citation does not prove the conclusion is supported).

   And the metric itself was calibrated against real outputs: running it claim by claim over real
   model answers exposed four classes of *false* positives — list indexes read as numbers, acronym
   spelling differences read as term mismatches, negated numbers read as numeric hallucinations —
   all four fixed before the metric was trusted (each fix pinned by a test in
   `tests/test_faithfulness.py`).
   **A metric has a calibration process too, and it has to be written down.**
5. **Label the gaps honestly**: Saying which parts are simulated and which aren't implemented (AST
   chunking, version dimension) is more credible than claiming everything works.

## 11. Demo Questions (all verified)

| Question | What you'll see |
|---|---|
| `What is the first-line treatment for EGFR-mutated non-small cell lung cancer?` | Literature + clinical trial + KG domains hit simultaneously, passing the Critic on the first round; report-domain evidence is cut at fusion for insufficient relevance (`VERBOSE=1` shows candidate counts before/after pruning) |
| `What is the diagnostic criteria for MS?` | Abbreviation disambiguation works: only multiple sclerosis is expanded; mass-spectrometry methodology papers stay out of citations |
| `Applications of mass spectrometry in serum protein quantification` | Insufficient evidence level → multiple reflection loop-backs → honestly labeled "insufficient evidence" |
| `Long-term safety of CRISPR base editing in sickle cell disease?` | Out-of-corpus question: empty evidence, `grounded=False`, explicit refusal after hitting the iteration cap |
| `Applications of mass spectrometry in serum protein quantification` (with `HITL_ENABLED=1`) | The Critic finds evidence insufficient → the graph pauses with a review sheet; `refine` runs one more round with your note, `abort` refuses without calling the generation model |

```bash
VERBOSE=1 python run.py "Applications of mass spectrometry in serum protein quantification"  # live decision chain
HITL_ENABLED=1 uvicorn web.server:app --port 8765                                          # enable the review panel
```

> The out-of-corpus (CRISPR) case does not pause for review: zero evidence means retrieval is
> exhausted, so asking a human adds noise — the graph goes straight to refusal.

## 12. Open Source and Contributing

- License: MIT (see [LICENSE](LICENSE))
- Data and disclaimer: [DISCLAIMER.md](DISCLAIMER.md)
- Contributing guide: [CONTRIBUTING.md](CONTRIBUTING.md) (Chinese)
- Install the secret-scanning hook before committing (prevents accidental `.env` commits):
  ```bash
  cp scripts/pre-commit .git/hooks/pre-commit && chmod +x .git/hooks/pre-commit
  ```
