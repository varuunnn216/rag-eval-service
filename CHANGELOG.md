# Changelog

All notable documentation and repository updates to `rag-eval-service` are documented in this file.

## Unreleased
- The README now shows the real Gemini results with counts: 55/59 answerable questions judged correct (53/59 after review), 13/13 unanswerable refused, 13/16 agreement with a second judge, and the hard questions (7/11 development, 4/11 held-out), with the limits of those numbers.
- `/health` now reports the search backend, embeddings and reranker this deployment really uses (`search_backend`, `embeddings`, `reranker`), and the footer and Settings panel show them. The footer no longer claims PostgreSQL, pgvector and a cross-encoder on the live demo, which runs an in-memory index and reranks with Gemini (word-overlap scorer as the backup), and the home page no longer says a cross-encoder always reranks.
- The bundled corpus's Gemini vectors are saved in `data/corpus_embeddings.npz` (float32, keyed by the SHA-256 of the exact text embedded, with the model and dimension; `python -m scripts.embed_corpus` remakes it). With a real key, ingestion and the in-memory index use them and send only other text, such as uploads, to Gemini, so a cold start makes no embedding requests for the corpus. Strict evaluation runs never use them. A test fails if any corpus chunk has no saved vector.
- With a real key, real and offline vectors are never mixed any more: if Gemini can't embed a question or an upload (for example a 429), that question or upload is searched by keywords only, the failure isn't cached, and the Ask page shows "Keyword search only". Previously the app silently used offline hash vectors for the documents while questions used real ones, which made vector search meaningless. Chunks without a vector are stored with a NULL embedding and skipped by vector search.
- The judge spot check's limit of 18 now counts every request sent, including retries after a 503 or an invalid reply (`--max-requests` lowers it). If it stops early, it still writes its report and lists the questions it didn't check. `eval/reports/judge_spot_check.json` holds the result: `gemini-3.6-flash` agrees with the Flash-Lite judge on 13 of 16 sampled verdicts.
- `scripts/ingest_remote.py` now falls back to `http://127.0.0.1:8000` when `RAG_BASE_URL` is blank, strips whitespace from the URL, and rejects one without `http://`/`https://` and a host up front, instead of failing each upload with `unknown url type`.
- `scripts/ingest_remote.py` skips an empty `# ` heading when picking a title (falling back to the next heading or the file name), and refuses a file name with no usable characters (e.g. `!!!.md`) with a hint to pass `--doc-id`, instead of sending a blank title or the ID `doc_`.
- `scripts/ingest_remote.py` now stops with `could not ingest <file>: <reason>` and how many files got in when an upload fails or a file isn't UTF-8, instead of a Python traceback.
- On wide screens the home page's interactive sample now sits beside the headline instead of below it.
- Redesigned the whole frontend (`app/static`): answers sit beside their sources, citations highlight the supporting sentence, refusals explain why, and every percentage on the evaluation tab shows its count. Inline click handlers blocked by the security policy are gone, and no page scrolls sideways from 320px to 1920px.
- Responses over 1 KB are gzip-compressed, which makes the evaluation report much smaller to download. Streamed answers are not compressed.
- `python -m eval.runner --question-file eval/hard_questions_dev.json` runs the questions in a file and writes `<file name>_eval_report*`, leaving the 72-question report alone. Reports now list, per question, the chunk ids sent to the model and whether every expected chunk was among them.
- The hard questions are split into `eval/hard_questions_dev.json` and `eval/hard_questions_held_out.json` (11 each, same mix); held-out questions must never be used to tune the agent.
- Questions the documents only partly cover are judged with their own rule: correct if the answer gives the covered part and says the rest isn't in the documents, partial if it doesn't mention what is missing, wrong if it refuses or invents the missing part. Prompts for every other question are unchanged, so cached verdicts stay valid. `python -m eval.judge_check --partly-answerable` checks the rule on 4 made-up answers.
- `/ask` responses and evaluation reports now record, per question, how many model calls the answer took (`answer_attempts`: 0 when refused before any, 2 after the adaptive retry) and whether a refusal came from the score threshold or the model (`refusal_source`). Reports also count questions that needed a second attempt.
- `RERANKER_DEVICE=cpu` runs the cross-encoder on the CPU instead of the GPU, and evaluation reports record the device it ran on.
- The cross-encoder reranker now frees the Mac GPU's cached memory after each batch, and tries a batch once more if the GPU runs out of memory, instead of stopping the evaluation.
- Judge replies that quote LaTeX from the corpus (`\cap`, `\log_2`) with a single backslash are now read with the backslash kept as text, instead of being rejected as invalid JSON and stopping the run.
- `python -m eval.judge_spot_check` re-judges a fixed random sample of a report's correctness verdicts (up to 16 questions, up to 5 each of correct, partial and wrong, at most 18 calls) with `gemini-3.6-flash`, and lists every disagreement.
- The judge's default model, and the question generator's, are now `gemini-3.6-flash`: Google serves `gemini-3.5-flash` requests as `gemini-3.6-flash`. Evaluation reports record the model versions Google actually returned for answers and judge verdicts.
- A 429 for a daily quota, or one asking to wait more than 90 seconds, now stops at once instead of being retried.
- Requests to Flash-Lite models are spaced at least 7.5 seconds apart (8 a minute).
- The correctness judge now grades only what the question asks for: leaving out reference details the question doesn't ask for no longer lowers the verdict. `python -m eval.judge_check` checks the judge on 12 hand-written answers (9 correctness, 3 with a false claim) before a full run.
- Gemini evaluation runs no longer stop at the first embedding with "the client has been closed". The embedding, answer and judge steps are now also tested through Google's real client library against a local HTTP server.
- README now explains both ways to run the app: an offline preview without a key, and real mode with Gemini.
- The evaluation tab now says when a report has no results for the selected setup, instead of leaving another setup's scores on screen.
- `python -m eval.runner --dry-run` shows the maximum number of Gemini calls by type without making any.
- Loading the golden questions no longer embeds the whole corpus as a side effect, and a Gemini evaluation no longer reuses offline embeddings left behind by an earlier failed call.
- `python -m eval.runner --questions q01,q35` runs a trial on chosen questions and writes `trial_eval_report*` instead of the main report.
- Gemini evaluation runs now include an LLM judge (`--judge-model`, default `gemini-3.5-flash`): faithfulness claim by claim against the exact context sent to the answering model, and correctness against the expected answer in a separate call. Replies are validated JSON, retried once if invalid, and cached like the answers.
- Gemini evaluation runs now wait and retry on 429 and 503 responses, up to 4 tries per call, before stopping. Live requests don't wait.
- The demo's evaluation tab now warns when a report came from the extractive stand-in or doesn't record how it was made, and no longer calls the rerank row a cross-encoder.
- `POST /api/v1/search` in the FastAPI app no longer returns a 500 on every request; `SearchRequest` was missing `scope_mode`, which it now accepts (`all`, `sample` or `mine`).
- Sandbox uploads no longer send a request to Gemini for suggested questions when `GEMINI_API_KEY` is still the `.env.example` placeholder; this also stops the offline tests from contacting Gemini.
- Gemini evaluation answers are cached in `eval/.cache/` by a hash of model, system prompt, temperature, output token limit and prompt; `--no-cache` skips it.
- Evaluation reports now record the answer model, embeddings, reranker actually used, search backend, corpus size, date and commit. Gemini runs write to `latest_eval_report_gemini.*`, and a single-config run only merges into an existing report made with the same settings.
- Faithfulness is now averaged over answered questions only (refusals used to count as 100%), and wrong refusals are reported separately.
- `/ask` responses and evaluation reports now flag answers cut off by the 300-token output limit (`answer_truncated`).
- Added a GitHub Actions workflow that runs the offline tests and the extractive evaluation on every pull request, with no API key.
- `python -m eval.runner` now takes `--answerer gemini|extractive`, `--reranker cross-encoder|gemini|lexical`, `--config` and `--output-dir`. A Gemini run stops, and writes no report, on a missing key, an unavailable reranker or any failed answer, embedding or database call, including the adaptive retry. The extractive run makes no API calls and no longer touches the database.
- The evaluation passes its answerer to `answer_question` per call instead of swapping it in process-wide, so an evaluation on the server can no longer change live `/ask` answers.
- `/ask` responses report the reranker that ran in `effective_settings.reranker_used`.
- README and the published evaluation report now say that the answer scores came from an extractive stand-in, that the search scores used offline embeddings rather than Gemini's, and that the "cross-encoder" row mostly used the word-overlap scorer. The README also describes which reranker is used in which install.
- `scripts/ingest_remote.py` now errors when `--doc-id`, `--title` or `--source` is combined with `--dir`; they were applied if the directory held one file and silently ignored otherwise.
- In DEMO_MODE, source labels that are Windows paths now reduce to the file name even without a document title (the full `C:\...` path was shown), and `C:/...` and `~/...` paths are hidden too.
- Session cookies now get the `Secure` flag when `X-Forwarded-Proto` is a proxy-chain list such as `https, http` (only the first, client-facing entry is checked) instead of being sent without it.
- `ALLOWED_ORIGINS` entries now have trailing slashes stripped (browsers never send one in `Origin`) and duplicates removed; a value with no usable origin (e.g. only `*`) falls back to the defaults instead of blocking every origin.
- `POST /api/v1/eval/questions/bulk` now treats a single-string `ids` as one id (it was split into one-character ids and updated nothing) and returns a 400 for any other non-list value.
- Eval questions given `key_facts` or `expected_chunk_ids` as a single string (e.g. `"12 days"`) now store it as one item instead of splitting it into characters; other non-list values are rejected with a 400.
- The eval report's `p95_latency_ms` now uses a nearest-rank percentile; `round()`'s half-to-even rounding made the chosen rank flip between neighbours depending on the sample size.
- The generated `latest_eval_report.md` heading now shows the actual number of evaluated questions instead of a hardcoded "60-Question" (the golden dataset has 72).
- `Settings.validate` now also rejects `RERANK_MIN_SCORE` / `RERANK_ABSTAIN_SCORE` outside [0, 1] (matching the `/ask` override limits), a non-positive `EMBEDDING_DIM`, and negative `MIN_SPARSE_SCORE` / `MIN_CHUNK_TOKENS`.
- `fact_coverage_score` now ignores blank key facts, which were credited or not depending on the answer's trailing punctuation and capped otherwise-perfect scores below 1.0.
- `POST /api/v1/eval/questions/{id}` now returns a 400 for an unknown `status` or a blank `question` instead of storing the typo (which hid the question from approved-only eval runs) or an empty question.
- Table linearization now treats an escaped pipe (`\|`) as cell text instead of a column break, so a cell like `a \|\| b` no longer shifts later cells under the wrong headers.
- Contextual chunk text now only drops the document title when the heading's first breadcrumb segment *is* the title, so a heading like "Guidelines" under a doc titled "Guide" keeps its "Guide >" prefix.
- `POST /api/v1/eval/questions` now rejects a blank question or an `id` that is already in use with a 400, instead of storing an empty or duplicate-id question.
- `POST /api/v1/eval/questions/bulk` now returns a 400 naming the valid statuses when given an unknown `status` (e.g. `aproved`) instead of reporting `updated: 0`.
- `POST /api/v1/eval/generate` now rejects a non-integer or out-of-range `per_chunk` (must be 1-10) with a 400 instead of failing with a 500 or generating nothing.
- Markdown headings written with an ATX closing sequence (`# Title #`) no longer keep the trailing `#`s in document titles or chunk heading paths; a `#` that is part of the text (`C#`) is kept.
- `/ask` now rejects out-of-range pipeline overrides (`rerank_max_chunks` < 1, `rerank_relative_factor` outside (0, 1], `rerank_min_score` outside [0, 1], `temperature` outside [0, 2], NaN/inf) with a 422, matching the env-setting limits.
- `DISABLE_NEURAL_RERANKER`, `DISABLE_GEMINI_RERANKER` and `DISABLE_GEMINI_EMBEDDINGS` now accept `on` and ignore surrounding whitespace, matching the boolean settings, instead of silently staying off.
- `/ask` and `/search` now strip surrounding whitespace from the question/query and reject whitespace-only input with a 422 instead of running retrieval and the LLM on it.
- Document title fallback no longer picks up a `# ...` comment inside a fenced code block as the H1 title.
- `fact_coverage_score` / `faithfulness_score` no longer prefix-match short words or tokens containing digits, so "not" no longer credits "no" and "5ghz" no longer credits "5g".
- `POST /api/v1/eval/run` with an unknown `config` now returns a 400 listing the valid configs instead of silently re-running all four ablations.
- `fact_coverage_score` no longer credits a key fact that only appears inside a longer number (e.g. "12 days" inside "112 days").
- Chunker no longer treats `#` lines inside fenced code blocks as headings; the IP/login rate limiters share one implementation, and a non-ASCII digit `DEMO_DAILY_*_CAP` value (e.g. `²`) falls back to the default instead of raising.
- Query expansion now applies its phrase rules in one pass, so bidirectional rules no longer cancel out or stack (e.g. "wipe" no longer becomes "factory reset factory reset wipe"); a negative `max_rewrites` is rejected.
- Boolean settings (`DEMO_MODE`, `USE_EMBEDDED_PG`) now accept `on`/`off` and reject unrecognised values; numeric settings reject `nan`/`inf`.
- README now runs offline unit tests via `unittest discover`, so newer modules such as `test_config_validation.py` are included.
- Admin and visitor session cookies containing non-ASCII characters are now rejected as invalid instead of raising (which surfaced as a 500).
- `fact_coverage_score` and `faithfulness_score` now require numbers to match exactly, so "12 days" is no longer credited by an answer saying "120 days".
- A malformed numeric env var (e.g. `CHUNK_SIZE_TOKENS=abc`) now fails with an error naming the variable; blank values fall back to defaults.
- Ranking metrics (`recall@k`, `hit_rate@k`, `MRR@k`, `NDCG@k`) now raise on a negative `k` instead of silently scoring a slice from the end of the list.
- Added startup validation for chunking, retrieval and rerank settings (`Settings.validate`), with unit tests.
- Added `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/bug_report.md`, and `.github/CODEOWNERS`.

## 2026-11-18
- Added `.editorconfig`, `.gitattributes`, and `CONTRIBUTING.md`.
- Updated `eval/reports/latest_eval_report.md` heading to reflect the 72-question golden dataset.

## 2026-11-16
- Standardized `README.md` with architecture diagram and verified 72-question evaluation metrics.
- Added MIT `LICENSE` and `SECURITY.md`.
