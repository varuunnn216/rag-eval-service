# RAG Service with Evaluation Harness

FastAPI + PostgreSQL (`pgvector`) Retrieval-Augmented Generation service with hybrid search (dense + `tsvector` via RRF), reranking, verifiable inline citations, and an automated evaluation harness.

**Live Demo:** https://rag-eval-service.vercel.app/

[Local setup](#run-locally) · [Test and evaluation commands](#tests-and-evals) · [Latest evaluation report](eval/reports/latest_eval_report.md)

## What it does
- **Heading-aware ingestion & idempotent storage:** Chunks Markdown/text documents deterministically (`{doc_id}::chunk_{idx:03d}`), generates 768-dim Gemini embeddings (`gemini-embedding-001`), and indexes weighted `tsvector` + HNSW vectors in PostgreSQL (`pgvector`).
- **Hybrid retrieval + reranking:** Combines dense vector search and sparse lexical search (`ts_rank_cd`) via Reciprocal Rank Fusion (`RRF_K=60`), then reranks the top candidates with the first of these that is available:
  1. the local cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2`, which needs `sentence-transformers` from `requirements-local.txt`;
  2. Gemini, if `GEMINI_API_KEY` is set;
  3. a word-overlap scorer.

  The default `requirements.txt`, which the Docker image also uses, does not include `sentence-transformers`, so those installs use option 2 or 3.
- **Grounded generation & abstention:** Generates answers with inline `[n]` citations, verifies citation similarity against retrieved chunks, and abstains on unanswerable queries when rerank scores fall below threshold.
- **Public demo sandboxing:** Supports `DEMO_MODE=true` with per-session visitor document isolation (`24h` TTL + Vercel Cron cleanup), rate limiting, CSP headers, and `ADMIN_TOKEN`-gated corpus management.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion["1. Ingestion Pipeline"]
        Docs["Technical Docs\n(data/corpus/*.md)"] --> Chunker["Heading-Aware Chunker\n(350 tok / 50 overlap)"]
        Chunker --> Embedder["Gemini Embeddings\n(gemini-embedding-001, 768d)"]
        Chunker --> FTS["Weighted tsvector\n(A: Heading, B: Body)"]
        Embedder --> PG[(PostgreSQL + pgvector\nHNSW + GIN Indexes)]
        FTS --> PG
    end

    subgraph Retrieval["2. Hybrid Retrieval + Rerank"]
        Q["User Query"] --> Dense["Dense Search\n(cosine)"]
        Q --> Sparse["Sparse Search\n(ts_rank_cd)"]
        Dense --> RRF["Reciprocal Rank Fusion\n(RRF_K=60)"]
        Sparse --> RRF
        RRF --> Rerank["Reranker\n(cross-encoder, Gemini\nor word overlap)"]
    end

    subgraph Generation["3. Grounded Generation"]
        Rerank --> Gate{"Score >= Abstain\nThreshold?"}
        Gate -->|No| Abstain["Abstain Safely"]
        Gate -->|Yes| LLM["Gemini Generation\nwith [n] Citations"]
        LLM --> Verify["Citation Verifier"]
    end
```

## Results

### With Gemini

Gemini (`gemini-3.5-flash-lite`) wrote every answer, using hybrid search with the cross-encoder reranker on PostgreSQL. A second call to the same model judged each answer against the expected answer. Full details: [`eval/reports/latest_eval_report_gemini.md`](eval/reports/latest_eval_report_gemini.md).

| Measure | Result |
| :--- | :---: |
| Answerable questions judged correct (72-question set) | **55/59 (93.2%)** |
| The same, after reviewing the verdicts | **53/59 (89.8%)** |
| Unanswerable questions refused | **13/13 (100%)** |
| Agreement with a second judge (`gemini-3.6-flash`) on 16 sampled verdicts | 13/16 (81.3%) |
| Hard questions, development set (single pass) | 7/11 (63.6%) |
| Hard questions, held-out set (single pass) | 4/11 (36.4%) |

- **The review** lowered q07, q43 and q54 from correct to partial: each leaves out part of what the question asks. It raised q61 from partial to correct: the question asks what to do, and the answer says it. The 4 answers the judge didn't count as correct were q27 and q61 (partial) and q50 and q52 (wrong). Both wrong ones were refusals: no passage reached the minimum rerank score, so no answer was written.
- **The second judge** ([`eval/reports/judge_spot_check.json`](eval/reports/judge_spot_check.json)) re-graded 16 verdicts: both partial ones and 14 chosen at random. It disagreed on 3, each by one step: q07 (partial, not correct), q27 (wrong, not partial) and q61 (correct, not partial). Two of the three agree with the review.
- **The hard questions** ([`eval/hard_questions_dev.json`](eval/hard_questions_dev.json), [`eval/hard_questions_held_out.json`](eval/hard_questions_held_out.json)) need two documents, or are only partly covered by them. Every wrong verdict was a refusal. The held-out set is kept for the final check of each version and is never used for tuning.

**Limits of these numbers**

- The corpus is small: 11 documents, 71 chunks.
- The same model writes the answers and judges them. The spot check with a second model is only 16 verdicts.
- These scores used PostgreSQL with pgvector and the cross-encoder reranker. The live demo doesn't use either: it runs an in-memory index and reranks with Gemini (or a word-overlap scorer if that call fails), so its answers can differ.

### Offline stand-in (no model)

> **The answer scores below do not come from Gemini.** The evaluation used an *extractive stand-in*: a function that copies matching sentences out of the retrieved text. This affects Answer Accuracy, Faithfulness, Citation Recall and Abstention Acc.
>
> - **Faithfulness of 100% means very little here.** It counts word overlap, and copied sentences overlap almost by definition. That average also counted every refusal as 100%, including 6 of the 59 answerable questions that were wrongly refused in the last row.
> - **The real Gemini scores are in the section above.**
> - **The search scores (Recall, MRR, NDCG) did not use Gemini embeddings.** Re-running the same code with Gemini switched off gives exactly the same dense, sparse and hybrid rankings for all 72 questions, so the run had silently fallen back to the offline word-hash embeddings.
> - **The last row is not a cross-encoder result.** The report called it one, but 55 of its 72 rankings are identical to the word-overlap scorer's. The run did not record what reranked the others.

Measured from [`eval/reports/latest_eval_report.md`](eval/reports/latest_eval_report.md) across **72 questions** (59 answerable + 13 unanswerable across `exact_lookup`, `semantic_conceptual`, `multi_hop`, `unanswerable`, `paraphrase`, and `big_table_lookalike`):

| Configuration | Recall@5 | MRR@5 | NDCG@5 | Answer Accuracy | Faithfulness | Citation Recall | Abstention Acc | Avg Retrieval Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Dense Only (`pgvector`)** | 94.9% | 0.864 | 0.882 | 66.2% | 100.0% | 76.4% | 92.3% | 358.57 ms |
| **Sparse Only (`tsvector`)** | 100.0% | 0.969 | 0.974 | 69.3% | 100.0% | 84.0% | 53.8% | 3.47 ms |
| **Hybrid Search (RRF)** | 96.6% | 0.921 | 0.931 | 70.7% | 100.0% | 85.4% | 61.5% | 8.26 ms |
| **Hybrid (RRF) + Rerank** | **100.0%** | **0.966** | **0.975** | **73.7%** | **100.0%** | **88.4%** | **92.3%** | 747.22 ms |

## Tech stack
- **Backend:** Python, FastAPI, Uvicorn
- **Database & Search:** PostgreSQL 16 + `pgvector` (HNSW + GIN `tsvector`), `pgserver` (embedded local Postgres)
- **Models:** Google Gemini (`gemini-embedding-001`, `gemini-3.5-flash-lite`), optional `sentence-transformers` (`cross-encoder/ms-marco-MiniLM-L-6-v2`)
- **Deployment:** Docker Compose, Vercel (`api/index.py` + Cron)

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt   # requirements.txt leaves out embedded Postgres and the cross-encoder
cp .env.example .env
```

Then open http://127.0.0.1:8000 after starting one of these. The sample documents load on startup.

### Offline preview (no key, no cost)

```bash
GEMINI_API_KEY=your_gemini_api_key_here USE_EMBEDDED_PG=false python3 -m uvicorn app.main:app --port 8000
```

The placeholder key overrides a real one in `.env`, so nothing is sent to Gemini. Search, documents and the evaluation tab work, using an in-memory index and offline embeddings. **Ask** finds passages but shows "The language model could not generate an answer", because no model is connected. Leave `DATABASE_URL` blank in `.env`, or startup writes offline embeddings into that database.

### Real mode (Gemini key, uses your quota)

Set `GEMINI_API_KEY` in `.env`, keep `USE_EMBEDDED_PG=true`, then:

```bash
python3 -m uvicorn app.main:app --port 8000
```

The sample documents use the vectors saved in `data/corpus_embeddings.npz`, so startup sends no embedding requests for them. If Gemini can't embed a question or an upload, that one is searched by keywords only and the Ask page says so. After changing a corpus document, run `python -m scripts.embed_corpus` to save new vectors. The first question can be slow while the cross-encoder downloads.

To use Docker Postgres instead of the embedded one, run `docker compose up -d` and set `DATABASE_URL=postgresql://rag_user:rag_password@localhost:5432/rag_db` in `.env`.

In both modes, **Run selected** and **Run all 4** on the evaluation tab use the extractive stand-in and overwrite `eval/reports/latest_eval_report.*`. Undo that with `git restore eval/reports`. Common settings are listed in [`.env.example`](.env.example).

## Tests and evals

```bash
# Free offline evaluation: extractive stand-in, no API calls, no database (writes to eval/reports/)
python3 -m eval.runner --answerer extractive

# Real evaluation: Gemini writes the answers and embeddings (uses your API quota).
# Waits and retries when Gemini is busy (429 or 503), up to 4 tries per call, but not when a
# daily quota is used up. Sends Flash-Lite at most 8 requests a minute. Stops with an
# error, and writes no report, if that isn't enough, any other call fails or the key is missing.
python3 -m eval.runner --answerer gemini --reranker cross-encoder

# Run all offline unit tests (config, chunker, retrieval, eval metrics, security helpers, ...);
# live HTTP tests are skipped when no server is reachable at BASE_URL.
# The placeholder key overrides a real one in .env, so the tests can't call Gemini;
# USE_EMBEDDED_PG=false keeps them out of your local .pgdata database.
GEMINI_API_KEY=your_gemini_api_key_here USE_EMBEDDED_PG=false python3 -m unittest discover -s tests -v

# Also load the real cross-encoder and embedded Postgres (needs requirements-local.txt)
RUN_LOCAL_BACKENDS=1 python3 -m unittest tests/test_local_backends.py tests/test_gemini_http.py

# Run live HTTP regression and security tests against a running server
BASE_URL=http://127.0.0.1:8000 python3 tests/regression.py
BASE_URL=http://127.0.0.1:8000 python3 -m unittest tests/test_security.py -v
```

Every pull request runs the offline tests and the extractive evaluation in [GitHub Actions](.github/workflows/ci.yml), without an API key.

To try a few questions first, pass their ids: `--questions q01,q35`. A trial writes `trial_eval_report*` (not committed) and never changes the main report. Add `--dry-run` to any command to see the maximum number of Gemini calls by type without making any.

`--reranker` accepts `cross-encoder`, `gemini` or `lexical` and stops if that one isn't available. The default is `cross-encoder` for Gemini runs and `lexical` for extractive runs. Add `--config hybrid_rrf_rerank` to run one retrieval setup instead of all four.

Extractive runs write `latest_eval_report.*` and Gemini runs write `latest_eval_report_gemini.*`. Each report records the answer model, the embeddings and reranker actually used, corpus size, date and commit. It scores faithfulness on answered questions only, counts wrong refusals separately, and lists answers cut off by the 300-token limit.

In a Gemini run, a second model (`gemini-3.6-flash`, or `--judge-model`) judges each answer in two separate calls. **Faithfulness** splits the answer into claims and checks each against the exact context the answering model was given, without seeing the expected answer. **Correctness** compares the answer with the expected answer and key facts: correct, partial or wrong. The JSON report keeps every claim, quote and reason so the verdicts can be checked by hand.

Gemini answers and judge replies are cached in `eval/.cache/` (not committed), so a run that stopped partway or is repeated only pays for what is new. Changing the model, system prompt, temperature, token limit or prompt asks Gemini again; so does `--no-cache`. Embedding and Gemini-reranker calls are not cached between runs.

## Limitations and what I would do next
- **Questions that need two documents, or that the documents only partly answer:** With Gemini, all 11 multi-hop questions in the 72-question set were judged correct, but the harder sets score 7/11 (development) and 4/11 (held-out). Single-pass retrieval often misses the second document, and the model refuses partly answerable questions instead of answering the covered part. Iterative query decomposition would be the next thing to try.
- **Reranking latency (747 ms):** Reranking added ~740 ms per query in the published run. That run mixed rerankers without recording which, so the cause needs measuring again.

## Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup and test commands.

## License
[MIT](LICENSE) © 2026 Varun Singh · See [CONTRIBUTING.md](CONTRIBUTING.md) and [CHANGELOG.md](CHANGELOG.md).
