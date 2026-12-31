# Frontend audit (before the redesign)

Run offline on port 8001 (placeholder key, `USE_EMBEDDED_PG=false`) in headless Chrome 159 at 390, 768, 1440 and 1920px.
Screenshots: `design/before/<state>-<width>.jpg` (wide shots halved to keep the repo small).
Raw log: `design/before/audit-log.txt`. Every control on the page at 1440px: `design/before/controls-1440.txt`.

## Bugs found

1. **Inline `onclick` blocked by the CSP.** 451 of 592 controls carried an inline handler, and each page load logged 697 CSP violations. Broken as a result: citation badges `[n]`, "Show full text" on passages, every "Retry" button, "Test Live" and "Question bank" in both eval tables, and "Preview / Edit", "Approve" and "Reject" in the question bank.
2. **Documents scrolls sideways at 390px** (34px overflow).
3. **Ask scrolls sideways at every width** once a question has run (437–1235px), caused by tooltip popups that stay in the layout while hidden.
4. **Mismatched element IDs that quietly disable features:**
   - Admin sign-in modal: JS looks for `close-admin-login-btn`, `cancel-admin-login-btn` and `admin-login-submit-btn`, but the HTML has `close-admin-modal-btn`, `cancel-admin-btn` and `submit-admin-btn`, so Close and Cancel do nothing and the button never shows "Signing in…".
   - "Show retrieved chunks anyway" opens `#section-chunks`, which doesn't exist (`#section-context` does).
   - `?settings=open` opens `#sec-settings` (it's `#section-settings`); `?failed=open` opens `#failed-questions-expander` (it's `#failed-questions-section`).
5. The modals have no focus trap and don't return focus when they close. Escape closes all of them at once.
6. The home page says "Run 40 test questions", but the report holds 72.
7. Loading cost: a 61KB WebGL/canvas effects script (`reactbits_fx.js`) and three preloaded fonts run on every page. On load the page also runs a full Ask query (about 7s offline because of the cross-encoder) and downloads the 388KB eval report, even when the user never opens those tabs.

## Feature inventory (all kept; see `design/FEATURES.md` for where each one is now)

**Global:** brand button goes to Home · top nav Ask / Evaluate / Documents · footer Admin badge, "Sign out", "Admin" sign-in link (DEMO_MODE) · admin sign-in modal · toasts · URL params `tab`, `q`, `settings=open`, `failed=open`, `mobilenav=open`, `screenshot=1`, `vw`.

**Home:** hero with "Ask a question" and "Upload documents" · five pipeline steps · "Why not just call an LLM API?" table · stack line · three workspace links.

**Ask:** question box, Run, ⌘/Ctrl+Enter · 6 sample questions (fill the box, don't run) · live stepper (retrieving → reranking → generating) over SSE, with a fallback to the JSON endpoint · cancels an earlier run when a new one starts · settings: retrieval mode, reranker switch, query-expansion switch, library scope (all, sample, mine), document multi-select, Top-K, candidate pool (min follows Top-K), min score / abstain floor, ratio vs top, max chunks, LLM model, temperature, a "Modified" badge on each changed setting, a summary of changes, Reset to defaults, saved in localStorage · answer states: empty, loading, LLM error with Retry and details, refusal with its reason and "Show retrieved chunks anyway", grounded answer with clickable `[n]` · state pill · run metrics line (retrieval, rerank, LLM, total, tokens) · Copy answer · Copy JSON · Details (four metric cards, query-expansion rewrites, fallback used, "Show prompt sent to LLM", hidden for read-only visitors) · citations with verified / unverified similarity, claim, quote and chunk ID · retrieved context: used and dropped passages, selection reason, heading, preview and "Show full text", dense / sparse / rerank / RRF scores, sort by final rank or rerank score, "Show N dropped chunks".

**Evaluate:** Benchmark and Question bank sub-tabs with a draft count · question set (golden, golden+synthetic, synthetic, one document plus a document picker) · configuration select · Run selected (label follows the config) · Run all 4 · loading and error states · warning that these are not real model scores · notice when a config is missing · Retrieval KPIs (Recall@5, MRR@5, nDCG@5) · Answer KPIs (accuracy, faithfulness, citation recall, abstention with wrong refusals) · dataset badge · ablation table with the best value per column and the selected row · by-type and by-category results · failed questions (expected, got, config, Test Live, Question bank) · per-question table with category filter and text search, Test Live and Question bank.

**Question bank:** counts line · read-only badge (DEMO_MODE) · Approve all visible · + Add question form (question, type, document, gold chunks, expected answer, key facts, Save, Cancel) · filters (document, type, source, status) · table with Preview / Edit, Approve, Reject · preview panel (gold chunk text, edit question, answer and facts, chunk picker, Save changes, Approve, Reject, Close).

**Documents:** summary line (N documents · N chunks) · Refresh · search · Your documents (private, 24h) and Sample library sections · per document: View chunks (modal), Generate Questions (with progress line), Delete (confirm modal) · upload panel: privacy note (DEMO_MODE), Load a sample document, file picker / drop zone, limits hint, ID, title and source fields, content box, progress bar, Index document, result message, "Ask about this document", suggested-question buttons that run the question in your documents.
