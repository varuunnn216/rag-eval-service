# Where every feature lives now

Each feature from the inventory in `AUDIT.md`, with its place in the redesign. Nothing was removed. Element IDs the tests or the API rely on are unchanged unless noted.

## Global

| Before | Now |
| --- | --- |
| Brand button → Home | `RAG Workbench` link in the header (`#brand-home-link`) |
| Top nav Ask / Evaluate / Documents | Same three links in the header; the URL changes to `#ask`, `#evaluate`, `#documents`, so Back, Forward and bookmarks work. Arrow keys move between the Evaluate sub-tabs. |
| Footer Admin badge, Sign out, Admin sign-in link | Footer, same IDs (`#admin-badge`, `#admin-logout-btn`, `#admin-login-link`) |
| Admin sign-in modal | Native `<dialog>`: traps focus, Escape closes only this dialog, focus returns to the opener. Close, Cancel and the "Signing in…" label now work (the old JS used the wrong IDs). |
| Toasts | Bottom-right (`#toast-container`); errors stay up longer and use `role="alert"` |
| `?tab=` | Still works with the old panel IDs or the new names (`?tab=evaluate`); it becomes the matching `#hash` |
| `?q=` | Fills the question and runs it |
| `?settings=open` | Opens Settings (it used to point at a missing element) |
| `?failed=open` | Expands "Questions that missed" (it used to point at a missing element) |
| `?mobilenav=open` | No longer needed: the nav is always visible, even at 320px. The parameter is ignored. |
| `?screenshot=1`, `vw` | Kept: data loads synchronously so screenshots are complete |
| — (new) | `?preview=agent`, only on localhost: a sample answer and the agent trace, both labelled **Sample** |

## Home

| Before | Now |
| --- | --- |
| Hero with "Ask a question" / "Upload documents" | Hero "Answers that show their sources." with **Ask a question** and **Add a document** |
| — (new) | The interactive specimen: question → passages (real text and real rerank scores) → a sample answer whose citation highlights the exact sentence in its source. A switch shows the refusal case (best 0.11 vs the 0.25 minimum). Replay button. Plays once when scrolled into view; with reduced motion it shows the end state. |
| Five pipeline steps | "How it works": the same five steps (index, search two ways, rerank and filter, answer and check, measure) |
| Stack line | Footer |
| "Why not just call an LLM API?" table | Same 8 rows; it stacks into cards under 720px |
| Three workspace links | "Where to next": Ask, Evaluate, Documents |
| "Run 40 test questions" (wrong) | The home page no longer quotes a count; Evaluate shows the real one (72) from the report |

## Ask

| Before | Now |
| --- | --- |
| Question box, Run, ⌘/Ctrl+Enter | The composer card: question box, **Ask**, ⌘/Ctrl+Enter |
| — (new) | **Single pass / Agent** switch; Agent is disabled and marked "Coming soon" |
| 6 sample questions (fill, don't run) | "Try" chips with shorter labels; the trap question is marked "not in the documents" |
| Live stepper over SSE, JSON fallback, cancels earlier run | Same, shown as a three-step progress line under the composer |
| All settings, Modified badges, change summary, Reset, localStorage | **Settings** button (shows "Defaults" or "N changed"), panel with the same controls and IDs, a "Changed" tag on each modified card, summary line, Reset |
| Library scope + document multi-select | In Settings; the menu closes on Escape or an outside click |
| Empty state | "Ask something your documents might answer." with what you'll get |
| Loading | Progress line plus skeletons in the answer and the margin |
| LLM error with Retry and details | Error notice that says whether search worked; Try again; details in a disclosure. The passages search found are still shown. |
| Refusal with reason, "Show retrieved chunks anyway" | Refusal panel: "Your documents don't say.", the reason in plain words, a meter of best score vs the minimum (threshold refusals), and **Show the passages it found** (fixed: it pointed at a missing element) |
| Grounded answer with clickable `[n]` | Answer in the reading face; each marker lights the exact supporting sentence in its source in the margin, and the source has **Back to the answer** |
| State pill | Status tag: "N of M citations verified", "No answer", "Model error", "Sample" |
| Metrics line, Copy answer, Copy JSON, Details (cards, rewrites, fallback, prompt) | Under the answer, same IDs; the prompt is still hidden from read-only visitors |
| Citations with verified/unverified similarity, claim, quote, chunk ID | Margin: **Sources used**, one card per cited passage with the full passage text, the highlighted quote, and a verified / weak / not-verified tag and score for each claim |
| Retrieved context: used/dropped, reason, heading, preview / full text, 4 scores, sort, "Show N dropped" | Margin: **All retrieved**, same data, a mini meter against the minimum, sort buttons, "Show N passages not used" |

## Evaluate

| Before | Now |
| --- | --- |
| Benchmark / Question bank sub-tabs with draft count | Tabs under the title, with the draft count |
| Question set + one-document picker, configuration select | Toolbar: Question set, Setup (renamed for clarity, e.g. "Hybrid (RRF) + rerank") |
| Run selected (label follows), Run all 4 | Same, right of the toolbar |
| Loading / error | Skeleton until the report renders (no layout jump); the error notice has Try again |
| Warning that scores are not real model scores | Same text, as a yellow notice (`#eval-report-warning`) |
| Missing-config notice | Same (`#eval-config-missing`) |
| Retrieval and Answer KPIs | Two groups; **every percentage has its count beside it** (e.g. "59 of 59 questions", "12 of 13 refused", "6 of 59 answerable were wrongly refused") |
| Dataset badge | Line under the title with a tag for the question set |
| Ablation table, best per column, selected row | "Retrieval setups compared", scrolls sideways inside its frame on small screens; the setup column stays pinned |
| By type / by category | Two tables with question counts and "fully correct x/n" |
| Failed questions (Test Live, Question bank) | "Questions that missed", collapsed by default; **Ask it** and **Open in bank** |
| Per-question table, category filter, search | "Every question": first 20 rows, **Show all N questions**; filtering shows every match. Rows become cards under 720px. |

## Question bank

| Before | Now |
| --- | --- |
| Counts line, read-only badge | Same |
| Approve all visible | "Approve all shown" |
| + Add question form | "Add a question" form, same fields; Cancel returns focus |
| Filters (document, type, source, status) | Same |
| Table with Preview/Edit, Approve, Reject | Same actions (Edit, Approve, Reject); rows become cards under 720px |
| Preview panel (gold chunks, edit fields, chunk picker, Save, Approve, Reject, Close) | Side panel next to the table (below it on small screens); Close returns focus to the row |

## Documents

| Before | Now |
| --- | --- |
| Summary line, Refresh, search | Same, under the title; search has an empty state |
| Your documents (private, 24h) / Sample library | Same two sections; the privacy sentence is unchanged |
| View chunks (modal), Generate Questions (progress), Delete (confirm) | **View passages** (dialog), **Generate questions** (status line), **Delete** (confirm dialog; focus returns) |
| Upload panel: privacy note, Load sample, picker / drop zone, limits, ID / title / source, content, progress, Index, result, "Ask about this document", suggestions | Same, in the side panel (above the list on small screens); the drop zone highlights while a file is dragged over it |
| Documents list scrolled sideways at 390px | Fixed: no sideways scroll from 320 to 1920px |
