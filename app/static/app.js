/* RAG Workbench front end. Plain JS, no build step, no inline handlers (CSP: script-src 'self'). */
const STORAGE_KEY = "rag_pipeline_settings_v1";

const DEFAULT_SETTINGS = {
  mode: "hybrid",
  useReranker: true,
  queryExpansion: true,
  topK: 5,
  candidatePool: 20,
  documentIds: [], // empty = All documents
  scopeMode: "all",
  rerankMinScore: 0.25,
  rerankRelativeFactor: 0.6,
  rerankMaxChunks: 3,
  llmModel: "gemini-3.5-flash-lite",
  temperature: 0.0,
};

const ABLATION_LABELS = {
  dense_only: "Vector only (pgvector)",
  sparse_only: "Keyword only (tsvector)",
  hybrid_rrf: "Hybrid (RRF)",
  hybrid_rrf_rerank: "Hybrid (RRF) + rerank",
};

const ABLATION_SHORT_LABELS = {
  dense_only: "Vector only",
  sparse_only: "Keyword only",
  hybrid_rrf: "Hybrid",
  hybrid_rrf_rerank: "Hybrid + rerank",
};

let currentSettings = { ...DEFAULT_SETTINGS, documentIds: [] };
let lastAskResponse = null;
let currentChunkSort = "final_rank";
let showDroppedChunks = false;
let indexedDocuments = [];
let currentEvalReport = null;
let lastUploadedFilename = "";
let pendingDeleteDocId = null;

function syncRequestJson(method, url, payload = null) {
  const xhr = new XMLHttpRequest();
  xhr.open(method, url, false);
  if (payload) {
    xhr.setRequestHeader("Content-Type", "application/json");
    xhr.send(JSON.stringify(payload));
  } else {
    xhr.send(null);
  }
  if (xhr.status >= 200 && xhr.status < 300) {
    return JSON.parse(xhr.responseText);
  }
  throw new Error(`HTTP ${xhr.status}`);
}

/* =====================================================================
   SAFE SANITIZED MARKDOWN RENDERER (A.1)
   ===================================================================== */
function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function normalizeEllipsis(str) {
  return String(str || "").replace(/\.{4,}/g, "...");
}

function cleanQuoteText(quote) {
  let q = normalizeEllipsis(String(quote || "").trim());
  q = q.replace(/^\s*(?:[-*+•]|\d+[.)])\s+/, "");
  return q;
}

function renderInlineMarkdown(escapedLine, allowCitations = false) {
  // 1. Inline triple-backtick code ```lang ... ``` or inline code `...`
  const codePlaceholders = [];
  let out = escapedLine.replace(/```(?:[a-zA-Z0-9_-]+\s+)?([^`]+?)```/g, (_, codeContent) => {
    const token = `\u0000CODE_${codePlaceholders.length}\u0000`;
    codePlaceholders.push(`<code>${codeContent.trim()}</code>`);
    return token;
  });
  out = out.replace(/`([^`\n]+)`/g, (_, codeContent) => {
    const token = `\u0000CODE_${codePlaceholders.length}\u0000`;
    codePlaceholders.push(`<code>${codeContent}</code>`);
    return token;
  });

  // 2. Bold **...**
  out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");

  // 3. Clickable [n] citations if enabled
  if (allowCitations) {
    out = out.replace(/\[(\d+)\]/g, (_, num) => {
      return `<button type="button" class="cite" data-cite="${num}" aria-label="Source ${num}: highlight the sentence this came from">${num}</button>`;
    });
  }

  // Restore inline code
  out = out.replace(/\u0000CODE_(\d+)\u0000/g, (_, idx) => codePlaceholders[Number(idx)] || "");
  return out;
}

function clampArrayLen(n) {
  const num = Number(n);
  if (!Number.isFinite(num) || num <= 0) return 0;
  return Math.floor(num);
}

function isMarkdownPipeRow(line) {
  const t = String(line || "").trim();
  return t.startsWith("|") && t.indexOf("|", 1) !== -1;
}

function isMarkdownSeparatorRow(line) {
  const t = String(line || "").trim();
  return /^\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?$/.test(t) && t.includes("-");
}

function parseMarkdownTableCells(line, allowCitations) {
  let t = String(line || "").trim();
  if (t.startsWith("|")) t = t.slice(1);
  if (t.endsWith("|")) t = t.slice(0, -1);
  return t.split("|").map((c) => renderInlineMarkdown(escapeHtml(c.trim()), allowCitations));
}

function padTableRowCells(cells, targetLen) {
  const len = clampArrayLen(targetLen);
  const out = cells.slice();
  while (out.length < len) {
    out.push("");
  }
  return out;
}

function parseListLine(line) {
  const m = String(line || "").match(/^(\s*)(?:([-*•])|(\d+[.)]))\s+(.*)$/);
  if (!m) return null;
  return {
    indent: m[1].replace(/\t/g, "  ").length,
    type: m[3] ? "ol" : "ul",
    text: m[4].trim(),
  };
}

function renderListBlock(lines, startIdx, allowCitations) {
  let i = startIdx;
  const first = parseListLine(lines[i]);
  if (!first) return { html: "", nextIdx: i };

  function buildList(baseIndent, listType) {
    const items = [];
    while (i < lines.length) {
      const parsed = parseListLine(lines[i]);
      if (!parsed) break;
      if (parsed.indent < baseIndent) break;
      if (parsed.indent > baseIndent) {
        if (items.length > 0) {
          const sub = buildList(parsed.indent, parsed.type);
          items[items.length - 1] = items[items.length - 1].replace(/<\/li>$/, `${sub}</li>`);
          continue;
        }
      }
      if (parsed.type !== listType && parsed.indent === baseIndent) {
        break;
      }
      const content = renderInlineMarkdown(escapeHtml(parsed.text), allowCitations);
      i++;
      let nestedHtml = "";
      if (i < lines.length) {
        const nextParsed = parseListLine(lines[i]);
        if (nextParsed && nextParsed.indent > baseIndent) {
          nestedHtml = buildList(nextParsed.indent, nextParsed.type);
        }
      }
      items.push(`<li>${content}${nestedHtml}</li>`);
    }
    const tag = listType === "ol" ? "ol" : "ul";
    return `<${tag} class="md-list">${items.join("")}</${tag}>`;
  }

  const html = buildList(first.indent, first.type);
  return { html, nextIdx: i };
}

function truncateChunkPreview(rawText, maxChars = 320) {
  const text = normalizeEllipsis(String(rawText || "").trim());
  if (!text || text.length <= maxChars) {
    return { previewText: text, truncated: false };
  }

  const lines = text.split("\n");
  const out = [];
  let chars = 0;
  let inFence = false;
  let inTable = false;

  for (let i = 0; i < lines.length; i++) {
    const line = lines[i];
    const trimmed = line.trim();
    const isFenceToggle = trimmed.startsWith("```");
    const isTableLine = isMarkdownPipeRow(trimmed);

    if (isFenceToggle) {
      if (!inFence && chars > maxChars * 0.7 && out.length > 0) {
        break;
      }
      inFence = !inFence;
      out.push(line);
      chars += line.length + 1;
      if (!inFence && chars >= maxChars) break;
      continue;
    }

    if (inFence) {
      out.push(line);
      chars += line.length + 1;
      if (chars >= maxChars * 1.8) {
        out.push("```");
        inFence = false;
        break;
      }
      continue;
    }

    if (isTableLine) {
      if (!inTable && chars > maxChars * 0.75 && out.length > 0) {
        break;
      }
      inTable = true;
      out.push(line);
      chars += line.length + 1;
      const nextIsTable = i + 1 < lines.length && isMarkdownPipeRow(lines[i + 1]);
      if (chars >= maxChars && out.length >= 3 && !isMarkdownSeparatorRow(trimmed)) {
        break;
      }
      if (!nextIsTable) {
        inTable = false;
        if (chars >= maxChars) break;
      }
      continue;
    }

    inTable = false;
    if (chars + line.length + 1 > maxChars && out.length > 0) {
      break;
    }
    out.push(line);
    chars += line.length + 1;
    if (chars >= maxChars) break;
  }

  if (inFence) {
    out.push("```");
  }

  const previewText = out.join("\n").trimEnd();
  return {
    previewText: previewText || lines[0] || "",
    truncated: out.length < lines.length,
  };
}

function renderSafeMarkdown(rawText, options = {}) {
  const allowCitations = Boolean(options.allowCitations);
  try {
    const normalized = normalizeEllipsis(String(rawText || "").trim());
    if (!normalized) return "";

    // Extract closed fenced code blocks ```lang ... ``` first
    const fencePlaceholders = [];
    let withoutFences = normalized.replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*?)```/g, (_, lang, code) => {
      const idx = fencePlaceholders.length;
      const langTag = lang ? `<span class="md-code-lang">${escapeHtml(lang)}</span>` : "";
      fencePlaceholders.push(
        `<div class="md-code-wrap">${langTag}<pre class="md-code-block"><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre></div>`
      );
      return `\n@@FENCE_${idx}@@\n`;
    });

    // Handle an unclosed / cut-off fenced code block at EOF
    withoutFences = withoutFences.replace(/```([a-zA-Z0-9_-]*)\n?([\s\S]*)$/, (_, lang, code) => {
      const idx = fencePlaceholders.length;
      const langTag = lang ? `<span class="md-code-lang">${escapeHtml(lang)}</span>` : "";
      fencePlaceholders.push(
        `<div class="md-code-wrap">${langTag}<pre class="md-code-block"><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre></div>`
      );
      return `\n@@FENCE_${idx}@@\n`;
    });

    const lines = withoutFences.split("\n");
    const htmlBlocks = [];
    let i = 0;

    while (i < lines.length) {
      const prevI = i;
      const rawLine = lines[i];
      const trimmed = rawLine.trim();

      if (!trimmed) {
        i++;
        continue;
      }

      // Fenced code placeholder
      const fenceMatch = trimmed.match(/^@@FENCE_(\d+)@@$/);
      if (fenceMatch) {
        htmlBlocks.push(fencePlaceholders[Number(fenceMatch[1])] || "");
        i++;
        continue;
      }

      // Markdown Table block (with or without separator row, including ragged/empty/single rows)
      if (isMarkdownPipeRow(trimmed)) {
        const hasSeparator = i + 1 < lines.length && isMarkdownSeparatorRow(lines[i + 1]);
        if (hasSeparator) {
          const headerCells = parseMarkdownTableCells(trimmed, allowCitations);
          i += 2; // skip header + separator
          const rawBodyRows = [];
          while (i < lines.length && isMarkdownPipeRow(lines[i])) {
            if (!isMarkdownSeparatorRow(lines[i])) {
              rawBodyRows.push(parseMarkdownTableCells(lines[i], allowCitations));
            }
            i++;
          }
          const colCount = Math.max(
            headerCells.length,
            ...rawBodyRows.map((r) => r.length),
            1
          );
          const paddedHeaders = padTableRowCells(headerCells, colCount);
          const bodyHtml = rawBodyRows
            .map((row) => {
              const padded = padTableRowCells(row, colCount);
              return `<tr>${padded.map((c) => `<td>${c}</td>`).join("")}</tr>`;
            })
            .join("");
          htmlBlocks.push(
            `<div class="md-table-wrap"><table class="md-table"><thead><tr>${paddedHeaders
              .map((c) => `<th>${c}</th>`)
              .join("")}</tr></thead><tbody>${bodyHtml}</tbody></table></div>`
          );
          continue;
        } else {
          // Ragged / missing separator row / single table row (e.g. citation quote)
          const rawRows = [];
          while (i < lines.length && isMarkdownPipeRow(lines[i])) {
            if (!isMarkdownSeparatorRow(lines[i])) {
              rawRows.push(parseMarkdownTableCells(lines[i], allowCitations));
            }
            i++;
          }
          if (rawRows.length > 0) {
            const colCount = Math.max(...rawRows.map((r) => r.length), 1);
            const bodyHtml = rawRows
              .map((row) => {
                const padded = padTableRowCells(row, colCount);
                return `<tr>${padded.map((c) => `<td>${c}</td>`).join("")}</tr>`;
              })
              .join("");
            htmlBlocks.push(
              `<div class="md-table-wrap"><table class="md-table"><tbody>${bodyHtml}</tbody></table></div>`
            );
            continue;
          }
        }
      }

      // Lists (unordered or ordered, including nested lists)
      if (parseListLine(rawLine)) {
        const { html, nextIdx } = renderListBlock(lines, i, allowCitations);
        if (html) htmlBlocks.push(html);
        i = nextIdx > i ? nextIdx : i + 1;
        continue;
      }

      // Subheading inside chunk
      if (/^#{1,4}\s+/.test(trimmed)) {
        const hText = trimmed.replace(/^#{1,4}\s+/, "");
        htmlBlocks.push(`<div class="md-subheading">${renderInlineMarkdown(escapeHtml(hText), allowCitations)}</div>`);
        i++;
        continue;
      }

      // Standard paragraph (collect consecutive normal lines)
      const paraLines = [];
      while (
        i < lines.length &&
        lines[i].trim() &&
        !/^@@FENCE_\d+@@$/.test(lines[i].trim()) &&
        !parseListLine(lines[i]) &&
        !/^#{1,4}\s+/.test(lines[i].trim()) &&
        !isMarkdownPipeRow(lines[i])
      ) {
        paraLines.push(renderInlineMarkdown(escapeHtml(lines[i].trim()), allowCitations));
        i++;
      }

      // Guaranteed progress invariant: never stall on an unrecognized line
      if (i === prevI) {
        paraLines.push(renderInlineMarkdown(escapeHtml(trimmed), allowCitations));
        i++;
      }

      if (paraLines.length > 0) {
        htmlBlocks.push(`<p class="md-para">${paraLines.join(" ")}</p>`);
      }
    }

    return htmlBlocks.join("");
  } catch (err) {
    if (typeof console !== "undefined" && console.error) {
      console.error("renderSafeMarkdown fallback triggered:", err);
    }
    return `<p class="md-para">${escapeHtml(String(rawText || ""))}</p>`;
  }
}

/* =====================================================================
   TABS, SLIDING NAV PILL replaced by hash routing (the markdown tests slice app.js up to this line)
   ===================================================================== */
const $ = (id) => document.getElementById(id);
const show = (el, visible = true) => { if (el) el.hidden = !visible; };
const prefersReducedMotion = () => window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
const isLocalHost = () => ["127.0.0.1", "localhost", "[::1]"].includes(window.location.hostname);
const fmtInt = new Intl.NumberFormat("en");
const pct = (v, digits = 1) => `${(Number(v) * 100).toFixed(digits)}%`;
const fmtPct = (v) => (v == null ? "N/A" : `${(v * 100).toFixed(1)}%`);
const fmtMs = (v, digits = 0) => `${fmtInt.format(Number(Number(v).toFixed(digits)))} ms`;

const ROUTES = { "": "tab-home", ask: "tab-playground", evaluate: "tab-eval", documents: "tab-corpus" };
const PANEL_TO_HASH = { "tab-home": "", "tab-playground": "ask", "tab-eval": "evaluate", "tab-corpus": "documents" };
const loadedOnce = { eval: false };
let currentPanelId = "tab-home";
let booted = false;

function panelFromHash() {
  const key = decodeURIComponent(window.location.hash.replace(/^#/, "")).toLowerCase();
  return ROUTES[key] || (document.getElementById(key)?.classList.contains("tab-panel") ? key : "tab-home");
}

function showPanel(panelId, { focus = false } = {}) {
  const panels = document.querySelectorAll(".tab-panel");
  const target = document.getElementById(panelId) || document.getElementById("tab-home");
  const changed = currentPanelId !== target.id;
  panels.forEach((p) => {
    const active = p === target;
    p.hidden = !active;
    p.classList.toggle("active", active);
  });
  document.querySelectorAll(".site-nav__link").forEach((a) => {
    if (a.dataset.tab === target.id) a.setAttribute("aria-current", "page");
    else a.removeAttribute("aria-current");
  });
  currentPanelId = target.id;
  const titles = { "tab-home": "RAG Workbench", "tab-playground": "Ask · RAG Workbench", "tab-eval": "Evaluation · RAG Workbench", "tab-corpus": "Documents · RAG Workbench" };
  document.title = titles[target.id] || "RAG Workbench";

  if (changed && booted && !prefersReducedMotion()) {
    target.classList.remove("is-entering");
    void target.offsetWidth;
    target.classList.add("is-entering");
  }
  if (changed) window.scrollTo({ top: 0 });
  if (focus) {
    const heading = target.querySelector("h1");
    if (heading) {
      heading.setAttribute("tabindex", "-1");
      heading.focus({ preventScroll: true });
    }
  }
  if (target.id === "tab-eval" && !loadedOnce.eval) {
    loadedOnce.eval = true;
    loadEvalReport();
    loadQuestionBank();
  }
}

/* Kept for other code paths (Test live, suggestions, ?tab=). */
function switchToTab(tabId) {
  const hash = PANEL_TO_HASH[tabId] ?? "";
  if ((window.location.hash.replace(/^#/, "")) === hash) {
    showPanel(tabId, { focus: true });
  } else {
    window.location.hash = hash;
  }
}

function initTabs() {
  window.addEventListener("hashchange", () => showPanel(panelFromHash(), { focus: true }));
  showPanel(panelFromHash());
  booted = true;
}

/* What /health says this deployment really runs: shown in the footer and the Settings panel. */
function renderStackLabels(data) {
  const backend = data.search_backend && data.search_backend.label;
  const embeddings = data.embeddings && data.embeddings.label;
  const reranker = data.reranker && data.reranker.label;
  const set = (id, text) => { const el = $(id); if (el && text) el.textContent = text; };
  set("search-backend-helper", backend);
  set("embeddings-helper", embeddings);
  set("reranker-model-helper", reranker);
  if (backend && reranker) {
    set("site-footer-stack", `RAG Workbench · FastAPI · ${backend} · ${reranker}`);
  }
}

async function fetchHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    window.__demoMode = Boolean(data.demo_mode);
    window.__isAdmin = Boolean(data.is_admin);
    updateAdminUI();
    renderStackLabels(data);
  } catch (err) {
    console.warn("Could not read /health:", err);
  }
}

/* =====================================================================
   BOOT
   ===================================================================== */
document.addEventListener("DOMContentLoaded", async () => {
  const urlParams = new URLSearchParams(window.location.search);
  const isScreenshot = urlParams.get("screenshot") === "1";
  const vwParam = urlParams.get("vw");
  if (isScreenshot) document.documentElement.dataset.screenshot = "1";
  if (vwParam) document.documentElement.dataset.vw = vwParam;

  // ?tab= accepts the old panel ids (tab-playground, tab-eval, tab-corpus) and the new names.
  const initialTab = urlParams.get("tab");
  if (initialTab && !window.location.hash) {
    const panel = ROUTES[initialTab] || initialTab;
    const hash = PANEL_TO_HASH[panel];
    if (hash !== undefined) history.replaceState(null, "", `${window.location.pathname}${window.location.search}#${hash}`);
  }

  initTabs();
  loadSettingsFromStorage();
  initPlaygroundControls();
  initEvalControls();
  initQuestionBank();
  initCorpusControls();
  initModals();
  initSpecimen();

  const initialQuery = urlParams.get("q");
  if (initialQuery) $("question-input").value = initialQuery;
  if (urlParams.get("settings") === "open") setSettingsOpen(true);
  if (urlParams.get("failed") === "open") { const f = $("failed-questions-section"); if (f) f.open = true; }

  if (isScreenshot) {
    try { indexedDocuments = syncRequestJson("GET", "/api/v1/documents"); updateCorpusSummaryLine(); renderDocumentsList(); renderDocScopeMenu(); } catch (_) {}
    syncSettingsToUI();
    try { loadedOnce.eval = true; currentEvalReport = syncRequestJson("GET", "/api/v1/eval/report"); renderEvalDashboard(currentEvalReport); } catch (_) {}
    try { lastAskResponse = syncRequestJson("POST", "/api/v1/ask", buildAskPayload()); renderAskResponse(lastAskResponse); } catch (_) {}
    return;
  }

  syncSettingsToUI();
  await Promise.all([fetchHealth(), loadDocuments()]);
  if (urlParams.get("preview") === "agent" && isLocalHost()) {
    renderAgentPreview();
  } else if (initialQuery) {
    runAskQuery();
  }
});

/* =====================================================================
   SETTINGS PERSISTENCE (localStorage) & DIFF DETECTION
   ===================================================================== */
function loadSettingsFromStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return;
    const parsed = JSON.parse(raw);
    currentSettings = {
      mode: parsed.mode || DEFAULT_SETTINGS.mode,
      useReranker: typeof parsed.useReranker === "boolean" ? parsed.useReranker : DEFAULT_SETTINGS.useReranker,
      queryExpansion: typeof parsed.queryExpansion === "boolean" ? parsed.queryExpansion : DEFAULT_SETTINGS.queryExpansion,
      topK: clampInt(parsed.topK, 1, 10, DEFAULT_SETTINGS.topK),
      candidatePool: clampInt(parsed.candidatePool, 5, 50, DEFAULT_SETTINGS.candidatePool),
      documentIds: Array.isArray(parsed.documentIds) ? parsed.documentIds : [],
      scopeMode: DEFAULT_SETTINGS.scopeMode,
      rerankMinScore: clampFloat(parsed.rerankMinScore, 0.05, 0.7, DEFAULT_SETTINGS.rerankMinScore),
      rerankRelativeFactor: clampFloat(parsed.rerankRelativeFactor, 0.2, 0.95, DEFAULT_SETTINGS.rerankRelativeFactor),
      rerankMaxChunks: clampInt(parsed.rerankMaxChunks, 1, 6, DEFAULT_SETTINGS.rerankMaxChunks),
      llmModel: parsed.llmModel || DEFAULT_SETTINGS.llmModel,
      temperature: clampFloat(parsed.temperature, 0.0, 1.0, DEFAULT_SETTINGS.temperature),
    };
    if (currentSettings.candidatePool < currentSettings.topK) {
      currentSettings.candidatePool = Math.max(5, currentSettings.topK);
    }
  } catch (err) {
    currentSettings = { ...DEFAULT_SETTINGS, documentIds: [] };
  }
}

function saveSettingsToStorage() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(currentSettings));
  } catch (err) {
    console.warn("Unable to persist settings in localStorage:", err);
  }
}

function clampInt(val, min, max, fallback) {
  const n = parseInt(val, 10);
  if (Number.isNaN(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function clampFloat(val, min, max, fallback) {
  const n = parseFloat(val);
  if (Number.isNaN(n)) return fallback;
  return Math.max(min, Math.min(max, Number(n.toFixed(2))));
}

function syncSettingsToUI() {
  $("mode-select").value = currentSettings.mode;
  $("reranker-toggle").checked = currentSettings.useReranker;
  $("reranker-state-label").textContent = currentSettings.useReranker ? "On" : "Off";
  const qeOn = currentSettings.queryExpansion !== false;
  $("query-expansion-toggle").checked = qeOn;
  $("query-expansion-state-label").textContent = qeOn ? "On" : "Off";

  $("topk-slider").value = String(currentSettings.topK);
  $("topk-val").textContent = String(currentSettings.topK);
  const poolMin = Math.max(5, currentSettings.topK);
  $("pool-slider").min = String(poolMin);
  $("pool-slider").value = String(currentSettings.candidatePool);
  $("pool-val").textContent = String(currentSettings.candidatePool);
  $("pool-min-tick").textContent = String(poolMin);
  $("rerank-min-slider").value = String(currentSettings.rerankMinScore);
  $("rerank-min-val").textContent = currentSettings.rerankMinScore.toFixed(2);
  $("rerank-ratio-slider").value = String(currentSettings.rerankRelativeFactor);
  $("rerank-ratio-val").textContent = currentSettings.rerankRelativeFactor.toFixed(2);
  $("rerank-max-slider").value = String(currentSettings.rerankMaxChunks);
  $("rerank-max-val").textContent = String(currentSettings.rerankMaxChunks);
  $("llm-model-select").value = currentSettings.llmModel;
  $("temperature-slider").value = String(currentSettings.temperature);
  $("temp-val").textContent = currentSettings.temperature.toFixed(2);

  renderDocScopeMenu();
  updateSettingsDiffIndicators();
}

function updateSettingsDiffIndicators() {
  const diffs = [];
  const checkDiff = (key, isDiff, label) => {
    show($(`diff-${key}`), isDiff);
    document.querySelector(`[data-setting-card="${key}"]`)?.classList.toggle("modified", isDiff);
    if (isDiff) diffs.push(label);
  };
  checkDiff("mode", currentSettings.mode !== DEFAULT_SETTINGS.mode, `Mode: ${currentSettings.mode}`);
  checkDiff("useReranker", currentSettings.useReranker !== DEFAULT_SETTINGS.useReranker, "Reranker off");
  checkDiff("queryExpansion", (currentSettings.queryExpansion !== false) !== DEFAULT_SETTINGS.queryExpansion, "Query expansion off");
  checkDiff("documentIds", currentSettings.documentIds.length > 0, `Scope: ${currentSettings.documentIds.length} docs`);
  checkDiff("topK", currentSettings.topK !== DEFAULT_SETTINGS.topK, `Top-K ${currentSettings.topK}`);
  checkDiff("candidatePool", currentSettings.candidatePool !== DEFAULT_SETTINGS.candidatePool, `Pool ${currentSettings.candidatePool}`);
  checkDiff("rerankMinScore", Math.abs(currentSettings.rerankMinScore - DEFAULT_SETTINGS.rerankMinScore) > 1e-4, `Min score ${currentSettings.rerankMinScore.toFixed(2)}`);
  checkDiff("rerankRelativeFactor", Math.abs(currentSettings.rerankRelativeFactor - DEFAULT_SETTINGS.rerankRelativeFactor) > 1e-4, `Ratio ${currentSettings.rerankRelativeFactor.toFixed(2)}`);
  checkDiff("rerankMaxChunks", currentSettings.rerankMaxChunks !== DEFAULT_SETTINGS.rerankMaxChunks, `Max passages ${currentSettings.rerankMaxChunks}`);
  const llmOrTempDiff =
    currentSettings.llmModel !== DEFAULT_SETTINGS.llmModel ||
    Math.abs(currentSettings.temperature - DEFAULT_SETTINGS.temperature) > 1e-4;
  checkDiff("llmModelTemp", llmOrTempDiff, `${currentSettings.llmModel}, temp ${currentSettings.temperature.toFixed(2)}`);

  const summaryPill = $("settings-diff-summary");
  const listText = $("modified-settings-list");
  if (diffs.length === 0) {
    summaryPill.textContent = "Defaults";
    summaryPill.classList.remove("has-diffs");
    listText.textContent = "All settings match the calibrated defaults.";
  } else {
    summaryPill.textContent = `${diffs.length} changed`;
    summaryPill.classList.add("has-diffs");
    listText.innerHTML = `Changed: ${diffs.map((d) => `<code>${escapeHtml(d)}</code>`).join(" ")}`;
  }
}

function setSettingsOpen(open) {
  const panel = $("section-settings");
  const btn = $("settings-toggle-btn");
  show(panel, open);
  btn?.setAttribute("aria-expanded", String(open));
}

/* =====================================================================
   ASK CONTROLS & DOCUMENT SCOPE
   ===================================================================== */
function initPlaygroundControls() {
  const questionInput = $("question-input");
  questionInput.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
      e.preventDefault();
      runAskQuery();
    }
  });
  $("ask-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runAskQuery();
  });

  // A sample fills the box and focuses it; it does not run.
  document.querySelectorAll(".sample-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      questionInput.value = chip.dataset.preset;
      questionInput.focus();
      questionInput.setSelectionRange(questionInput.value.length, questionInput.value.length);
    });
  });

  $("settings-toggle-btn").addEventListener("click", () => setSettingsOpen($("section-settings").hidden));

  $("mode-agent").addEventListener("click", () => showToast("Agent mode is coming soon. Answers use a single retrieval pass for now."));

  $("mode-select").addEventListener("change", (e) => {
    currentSettings.mode = e.target.value;
    saveSettingsToStorage();
    updateSettingsDiffIndicators();
  });
  $("reranker-toggle").addEventListener("change", (e) => {
    currentSettings.useReranker = e.target.checked;
    $("reranker-state-label").textContent = currentSettings.useReranker ? "On" : "Off";
    saveSettingsToStorage();
    updateSettingsDiffIndicators();
  });
  $("query-expansion-toggle").addEventListener("change", (e) => {
    currentSettings.queryExpansion = e.target.checked;
    $("query-expansion-state-label").textContent = currentSettings.queryExpansion ? "On" : "Off";
    saveSettingsToStorage();
    updateSettingsDiffIndicators();
  });

  $("show-abstain-chunks-btn").addEventListener("click", () => {
    const ctx = $("section-context");
    showDroppedChunks = true;
    if (lastAskResponse) renderChunksSection(lastAskResponse);
    ctx.scrollIntoView({ behavior: prefersReducedMotion() ? "auto" : "smooth", block: "start" });
    ctx.querySelector("h2")?.setAttribute("tabindex", "-1");
    ctx.querySelector("h2")?.focus({ preventScroll: true });
  });

  const topkSlider = $("topk-slider");
  const poolSlider = $("pool-slider");
  topkSlider.addEventListener("input", () => {
    const newTopK = parseInt(topkSlider.value, 10);
    currentSettings.topK = newTopK;
    $("topk-val").textContent = String(newTopK);
    const newMin = Math.max(5, newTopK);
    poolSlider.min = String(newMin);
    $("pool-min-tick").textContent = String(newMin);
    if (currentSettings.candidatePool < newTopK) {
      currentSettings.candidatePool = newTopK;
      poolSlider.value = String(newTopK);
      $("pool-val").textContent = String(newTopK);
    }
    saveSettingsToStorage();
    updateSettingsDiffIndicators();
  });
  poolSlider.addEventListener("input", () => {
    let newPool = parseInt(poolSlider.value, 10);
    if (newPool < currentSettings.topK) {
      newPool = currentSettings.topK;
      poolSlider.value = String(newPool);
    }
    currentSettings.candidatePool = newPool;
    $("pool-val").textContent = String(newPool);
    saveSettingsToStorage();
    updateSettingsDiffIndicators();
  });

  const bindFloatSlider = (sliderId, valId, key, digits) => {
    const slider = $(sliderId);
    slider.addEventListener("input", () => {
      currentSettings[key] = digits == null ? parseInt(slider.value, 10) : parseFloat(slider.value);
      $(valId).textContent = digits == null ? String(currentSettings[key]) : currentSettings[key].toFixed(digits);
      saveSettingsToStorage();
      updateSettingsDiffIndicators();
    });
  };
  bindFloatSlider("rerank-min-slider", "rerank-min-val", "rerankMinScore", 2);
  bindFloatSlider("rerank-ratio-slider", "rerank-ratio-val", "rerankRelativeFactor", 2);
  bindFloatSlider("rerank-max-slider", "rerank-max-val", "rerankMaxChunks", null);
  bindFloatSlider("temperature-slider", "temp-val", "temperature", 2);

  $("llm-model-select").addEventListener("change", (e) => {
    currentSettings.llmModel = e.target.value;
    saveSettingsToStorage();
    updateSettingsDiffIndicators();
  });

  $("reset-settings-btn").addEventListener("click", () => {
    currentSettings = { ...DEFAULT_SETTINGS, documentIds: [] };
    saveSettingsToStorage();
    syncSettingsToUI();
    showToast("Settings reset to the defaults.");
  });

  // Document scope menu
  const scopeBtn = $("doc-scope-btn");
  const scopeMenu = $("doc-scope-menu");
  const closeScope = () => { scopeMenu.hidden = true; scopeBtn.setAttribute("aria-expanded", "false"); };
  scopeBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    const open = scopeMenu.hidden;
    scopeMenu.hidden = !open;
    scopeBtn.setAttribute("aria-expanded", String(open));
    if (open) scopeMenu.querySelector("input")?.focus();
  });
  document.addEventListener("click", (e) => {
    if (!$("doc-scope-multiselect").contains(e.target)) closeScope();
  });
  scopeMenu.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { e.stopPropagation(); closeScope(); scopeBtn.focus(); }
  });
  scopeMenu.addEventListener("change", (e) => {
    const cb = e.target.closest("input[type='checkbox']");
    if (!cb) return;
    const val = cb.dataset.docScope;
    if (val === "all") {
      currentSettings.documentIds = [];
    } else if (cb.checked) {
      if (!currentSettings.documentIds.includes(val)) currentSettings.documentIds.push(val);
    } else {
      currentSettings.documentIds = currentSettings.documentIds.filter((id) => id !== val);
    }
    saveSettingsToStorage();
    renderDocScopeMenu(val);
    updateSettingsDiffIndicators();
  });

  // Copy, details, sort
  $("copy-answer-btn").addEventListener("click", async () => {
    if (!lastAskResponse) return;
    await copyTextWithFeedback("copy-answer-btn", lastAskResponse.answer || "", "Copy answer");
  });
  $("copy-json-btn").addEventListener("click", async () => {
    if (!lastAskResponse) return;
    await copyTextWithFeedback("copy-json-btn", JSON.stringify(lastAskResponse, null, 2), "Copy JSON");
  });
  const detailsBtn = $("toggle-metrics-details-btn");
  detailsBtn.addEventListener("click", () => {
    const panel = $("metrics-details-panel");
    const open = panel.hidden;
    panel.hidden = !open;
    detailsBtn.setAttribute("aria-expanded", String(open));
    detailsBtn.textContent = open ? "Hide details" : "Details";
  });
  document.querySelectorAll(".sort-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".sort-btn").forEach((b) => b.setAttribute("aria-pressed", String(b === btn)));
      currentChunkSort = btn.dataset.sort;
      if (lastAskResponse) renderChunksSection(lastAskResponse);
    });
  });

  // Citation markers anywhere in the Ask view, plus passage-level controls
  $("tab-playground").addEventListener("click", (e) => {
    const marker = e.target.closest(".cite[data-cite]");
    if (marker && marker.closest("#answer-output")) {
      activateCitation(marker);
      return;
    }
    const back = e.target.closest("[data-back-to-cite]");
    if (back) {
      const m = document.querySelector(`#answer-output .cite[data-cite="${back.dataset.backToCite}"]`);
      if (m) { m.scrollIntoView({ block: "center", behavior: prefersReducedMotion() ? "auto" : "smooth" }); m.focus({ preventScroll: true }); }
      return;
    }
    const toggle = e.target.closest("[data-toggle-text]");
    if (toggle) {
      toggleChunkText(toggle.dataset.toggleText, toggle);
      return;
    }
    const dropped = e.target.closest("#toggle-dropped-chunks-btn");
    if (dropped) {
      showDroppedChunks = !showDroppedChunks;
      if (lastAskResponse) renderChunksSection(lastAskResponse);
      $("toggle-dropped-chunks-btn")?.focus();
    }
  });
}

async function copyTextWithFeedback(btnId, text, originalLabel) {
  const btn = $(btnId);
  try {
    await navigator.clipboard.writeText(text);
    btn.textContent = "Copied";
    showToast(originalLabel === "Copy JSON" ? "Copied the full response as JSON." : "Copied the answer.");
  } catch (err) {
    btn.textContent = "Copy failed";
    showToast("Your browser blocked clipboard access. Select the text and copy it instead.", "error");
  }
  setTimeout(() => { btn.textContent = originalLabel; }, 1400);
}

function renderDocScopeMenu(focusValue) {
  const menu = $("doc-scope-menu");
  const summary = $("doc-scope-summary");
  if (!menu || !summary) return;
  const validDocIds = new Set(indexedDocuments.map((d) => d.id));
  currentSettings.documentIds = currentSettings.documentIds.filter((id) => validDocIds.has(id));
  const allSelected = currentSettings.documentIds.length === 0;

  if (allSelected) {
    summary.textContent = `All documents (${indexedDocuments.length})`;
  } else if (currentSettings.documentIds.length === 1) {
    const match = indexedDocuments.find((d) => d.id === currentSettings.documentIds[0]);
    summary.textContent = match ? match.title : currentSettings.documentIds[0];
  } else {
    summary.textContent = `${currentSettings.documentIds.length} documents selected`;
  }

  menu.innerHTML =
    `<label class="multiselect__option"><input type="checkbox" data-doc-scope="all" ${allSelected ? "checked" : ""} /><span><strong>All documents (${indexedDocuments.length})</strong></span></label>` +
    indexedDocuments
      .map((doc) => {
        const checked = !allSelected && currentSettings.documentIds.includes(doc.id);
        return `<label class="multiselect__option"><input type="checkbox" data-doc-scope="${escapeHtml(doc.id)}" ${checked ? "checked" : ""} /><span>${escapeHtml(doc.title)} <small>${doc.chunk_count} passages</small></span></label>`;
      })
      .join("");
  if (focusValue) {
    menu.querySelector(`input[data-doc-scope="${CSS.escape(focusValue)}"]`)?.focus();
  }
}

/* =====================================================================
   RUN A QUESTION (SSE stream with JSON fallback)
   ===================================================================== */
const STAGE_TEXT = {
  retrieving: "Searching the vector and keyword indexes…",
  reranking: "Scoring candidates with the reranker…",
  generating: "Writing an answer from the selected passages…",
};

function updateStepperStage(stage) {
  const order = ["retrieving", "reranking", "generating"];
  const idx = order.indexOf(stage);
  order.forEach((s, i) => {
    const el = $(`step-${s}`);
    if (!el) return;
    el.classList.toggle("is-active", i === idx);
    el.classList.toggle("is-done", i < idx);
  });
  if (STAGE_TEXT[stage]) $("stepper-status-text").textContent = STAGE_TEXT[stage];
}

let activeAskController = null;
let activeAskRequestId = 0;
const chunkTextStates = new Map();

function buildAskPayload() {
  return {
    question: $("question-input").value.trim(),
    mode: currentSettings.mode,
    top_k: currentSettings.topK,
    candidate_pool: currentSettings.candidatePool,
    use_reranker: currentSettings.useReranker,
    query_expansion: currentSettings.queryExpansion !== false,
    document_ids: currentSettings.documentIds.length ? currentSettings.documentIds : null,
    scope_mode: $("ask-scope-mode")?.value || currentSettings.scopeMode || "all",
    rerank_min_score: currentSettings.rerankMinScore,
    rerank_relative_factor: currentSettings.rerankRelativeFactor,
    rerank_max_chunks: currentSettings.rerankMaxChunks,
    llm_model: currentSettings.llmModel,
    temperature: currentSettings.temperature,
  };
}

function clearPlaygroundResults() {
  lastAskResponse = null;
  chunkTextStates.clear();
  ["answer-empty", "answer-error", "answer-abstain-box", "answer-output", "citations-error", "chunks-error", "metrics-error", "expanded-queries-row", "fallback-used-row", "agent-trace"].forEach((id) => show($(id), false));
  $("answer-output").innerHTML = "";
  $("answer-error").innerHTML = "";
  $("citations-list").innerHTML = "";
  $("chunks-list").innerHTML = "";
  $("citation-count").textContent = "0";
  $("chunk-count").textContent = "0";
  $("context-used-summary").textContent = "0 used of 0";
  ["metric-retrieval-ms", "metric-rerank-inline", "metric-llm-ms", "metric-total-ms", "metric-tokens-total", "metric-retrieval-card", "metric-llm-card", "metric-total-card", "metric-tokens-card"].forEach((id) => { $(id).textContent = "—"; });
  $("prompt-sent-content").textContent = "";
  $("copy-answer-btn").disabled = true;
  $("copy-json-btn").disabled = true;
}

function renderSectionError(el, friendlyTitle, err, retryFn = () => runAskQuery(), hint = "") {
  console.warn(friendlyTitle, err);
  if (!el) return;
  const detailText = err && (err.stack || err.message) ? String(err.message || err.stack) : String(err || "Unknown error");
  el.innerHTML = `
    <div class="notice__row">
      <span class="notice__title">${escapeHtml(friendlyTitle)}</span>
      <button type="button" class="btn btn--ghost" data-retry>Try again</button>
    </div>
    ${hint ? `<p class="notice__text">${escapeHtml(hint)}</p>` : ""}
    <details class="disclosure"><summary class="disclosure__summary">Error details</summary><pre>${escapeHtml(detailText)}</pre></details>`;
  el.querySelector("[data-retry]").addEventListener("click", retryFn);
  el.hidden = false;
}

async function runAskQuery() {
  const payload = buildAskPayload();
  if (!payload.question) {
    $("question-input").focus();
    showToast("Type a question first.", "error");
    return;
  }
  if (activeAskController) activeAskController.abort();
  const controller = new AbortController();
  activeAskController = controller;
  const reqId = ++activeAskRequestId;

  clearPlaygroundResults();
  setPlaygroundLoadingState(true);
  updateStepperStage("retrieving");

  try {
    const res = await fetch("/api/v1/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (reqId !== activeAskRequestId) return;

    if (res.ok && res.headers.get("content-type")?.includes("text/event-stream") && res.body) {
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let finalData = null;
      while (true) {
        const { value, done } = await reader.read();
        if (reqId !== activeAskRequestId) return;
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";
        for (const chunkStr of parts) {
          const line = chunkStr.trim();
          if (!line.startsWith("data:")) continue;
          const jsonStr = line.slice(5).trim();
          if (!jsonStr) continue;
          const evt = JSON.parse(jsonStr);
          if (evt.stage === "retrieving" || evt.stage === "reranking" || evt.stage === "generating") {
            updateStepperStage(evt.stage);
          } else if (evt.stage === "delta" && evt.text) {
            const ansBox = $("answer-output");
            show($("answer-loading"), false);
            ansBox.hidden = false;
            ansBox.innerHTML = renderSafeMarkdown(evt.text, { allowCitations: true });
          } else if (evt.stage === "done" && evt.response) {
            finalData = evt.response;
          }
        }
      }
      if (finalData) {
        if (reqId !== activeAskRequestId) return;
        lastAskResponse = finalData;
        setPlaygroundLoadingState(false);
        renderAskResponse(finalData);
        return;
      }
    }

    updateStepperStage("reranking");
    const stdRes = await fetch("/api/v1/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
      signal: controller.signal,
    });
    if (reqId !== activeAskRequestId) return;
    if (!stdRes.ok) {
      const errJson = await stdRes.json().catch(() => ({}));
      throw new Error(errJson.detail || `HTTP ${stdRes.status}`);
    }
    const data = await stdRes.json();
    if (reqId !== activeAskRequestId) return;
    lastAskResponse = data;
    setPlaygroundLoadingState(false);
    renderAskResponse(data);
  } catch (err) {
    if (err && err.name === "AbortError") return;
    if (reqId !== activeAskRequestId) return;
    setPlaygroundLoadingState(false);
    renderPlaygroundError(err);
  } finally {
    if (activeAskController === controller) activeAskController = null;
  }
}

function setStatus(text, tone = "") {
  const pill = $("answer-state-pill");
  pill.className = `status-tag${tone ? ` status-tag--${tone}` : ""}`;
  pill.textContent = text;
}

function setPlaygroundLoadingState(isLoading) {
  $("ask-submit-btn").disabled = isLoading;
  $("ask-submit-label").textContent = isLoading ? "Asking…" : "Ask";
  ["ask-inline-loading", "answer-loading", "citations-loading", "chunks-loading", "metrics-loading"].forEach((id) => show($(id), isLoading));
  if (isLoading) {
    show($("answer-empty"), false);
    show($("answer-keyword-only"), false);
    setStatus("Working…");
  }
}

function renderPlaygroundError(err) {
  setStatus("Error", "danger");
  const offline = typeof navigator !== "undefined" && navigator.onLine === false;
  renderSectionError(
    $("answer-error"),
    "The question didn’t go through.",
    err,
    () => runAskQuery(),
    offline ? "You seem to be offline. Reconnect, then try again." : "The server may be busy or restarting. Try again in a moment."
  );
  $("citations-list").innerHTML = `<p class="rail-empty">No sources, because the request failed.</p>`;
  $("chunks-list").innerHTML = `<p class="rail-empty">Nothing retrieved, because the request failed.</p>`;
}

function formatPlainSelectionReason(reasonStr) {
  if (!reasonStr) return "";
  let s = String(reasonStr).trim();
  if (s.toLowerCase().startsWith("dropped:")) s = "Not used:" + s.slice(8);
  else if (s.toLowerCase().startsWith("used:")) s = "Used:" + s.slice(5);
  return s;
}

function isUsedChunk(c) {
  return Boolean(c.selected) || c.selection_status === "used";
}

function bestRerank(chunks) {
  return (chunks || []).reduce((mx, c) => Math.max(mx, Number(c.rerank_score ?? c.final_score ?? 0)), 0);
}

function renderAnswerSection(data) {
  const emptyBox = $("answer-empty");
  const errorBox = $("answer-error");
  const abstainBox = $("answer-abstain-box");
  const answerBox = $("answer-output");
  [emptyBox, errorBox, abstainBox, answerBox].forEach((el) => show(el, false));
  // Embedding the question failed (e.g. Gemini's rate limit), so only keyword search ran.
  show($("answer-keyword-only"), Boolean(data.effective_settings && data.effective_settings.keyword_only));

  $("copy-answer-btn").disabled = false;
  $("copy-json-btn").disabled = false;
  show($("prompt-drawer"), !isReadOnlyVisitor());
  $("prompt-sent-content").textContent = isReadOnlyVisitor() ? "" : (data.prompt_sent || "(No prompt was sent to the model)");

  const chunks = data.retrieved_chunks || [];
  const floor = Number((data.effective_settings && data.effective_settings.rerank_min_score) ?? currentSettings.rerankMinScore);

  if (data.error) {
    setStatus("Model error", "danger");
    const usedCount = chunks.filter(isUsedChunk).length;
    renderSectionError(
      errorBox,
      "The model couldn’t write an answer.",
      new Error(String(data.error)),
      () => runAskQuery(),
      usedCount
        ? `Search worked: ${usedCount} passage${usedCount === 1 ? " was" : "s were"} selected and ${usedCount === 1 ? "is" : "are"} shown in the margin. Only the writing step failed.`
        : "Search finished, but the writing step failed."
    );
  } else if (data.abstained) {
    setStatus("No answer", "refuse");
    $("abstain-message-text").textContent = data.answer || "I don’t have enough information in the provided documents.";
    const usedChunks = chunks.filter(isUsedChunk);
    const best = bestRerank(chunks);
    let reasonText = data.abstain_reason || "";
    const byThreshold = data.refusal_source === "threshold" || (!data.refusal_source && usedChunks.length === 0);
    if (byThreshold) {
      reasonText = `The closest passage scored ${best.toFixed(2)}. An answer needs at least ${floor.toFixed(2)}, so nothing was sent to the model and nothing was made up.`;
    } else if (!reasonText || data.refusal_source === "model") {
      reasonText = `The model read the ${usedChunks.length} passage${usedChunks.length === 1 ? "" : "s"} it was given and found nothing that answers the question, so it didn’t guess.`;
    }
    $("abstain-reason-detail").textContent = reasonText;
    $("abstain-message-label").textContent = byThreshold ? "Reply shown:" : "The model’s reply:";
    const meter = $("abstain-meter");
    if (byThreshold && chunks.length) {
      meter.hidden = false;
      const fill = $("abstain-meter-fill");
      fill.style.setProperty("--v", "0");
      meter.style.setProperty("--floor", String(Math.min(1, Math.max(0, floor))));
      $("abstain-meter-best").textContent = `best ${best.toFixed(2)}`;
      $("abstain-meter-floor-label").textContent = `needed ${floor.toFixed(2)}`;
      requestAnimationFrame(() => requestAnimationFrame(() => fill.style.setProperty("--v", String(Math.min(1, Math.max(0.005, best))))));
    } else {
      meter.hidden = true;
    }
    $("show-abstain-chunks-btn").hidden = chunks.length === 0;
    abstainBox.hidden = false;
  } else {
    const verified = Number(data.verified_citations_count || 0);
    const total = Number(data.total_citations_count || 0);
    setStatus(total ? `${verified} of ${total} citations verified` : "No citations", total && verified === total ? "ok" : "warn");
    answerBox.innerHTML = renderSafeMarkdown(data.answer, { allowCitations: true });
    decorateAnswerMarkers(answerBox, data.citations || []);
    answerBox.hidden = false;
  }
}

/* Each [n] marker gets the index of the claim it belongs to (the k-th [n] in the answer is the k-th citation numbered n). */
function decorateAnswerMarkers(answerBox, citations) {
  const seen = {};
  answerBox.querySelectorAll(".cite[data-cite]").forEach((m) => {
    const n = m.dataset.cite;
    seen[n] = (seen[n] || 0) + 1;
    const matches = citations.map((c, i) => ({ c, i })).filter(({ c }) => String(c.citation_number) === n);
    const match = matches[seen[n] - 1] || matches[0];
    if (match) {
      m.dataset.ci = String(match.i);
      if (!match.c.verified) {
        m.classList.add("cite--unverified");
        m.setAttribute("aria-label", `Source ${n}, unverified. Show the passage`);
      }
    }
  });
}

function renderAskResponse(data) {
  chunkTextStates.clear();
  const steps = [
    ["answer-error", "Could not display the answer.", () => renderAnswerSection(data)],
    ["citations-error", "Could not display the sources.", () => renderCitationsSection(data)],
    ["chunks-error", "Could not display the retrieved passages.", () => { showDroppedChunks = Boolean(data.abstained); renderChunksSection(data); }],
    ["metrics-error", "Could not display the run metrics.", () => renderMetricsSection(data)],
  ];
  steps.forEach(([errId, title, fn]) => {
    try {
      fn();
    } catch (err) {
      renderSectionError($(errId), title, err, () => { $(errId).hidden = true; try { fn(); } catch (e) { renderSectionError($(errId), title, e); } });
    }
  });
}

/* Sources used: one card per cited passage, with the supporting sentences pre-wrapped for the highlighter. */
function renderCitationsSection(data) {
  const citList = $("citations-list");
  const citations = data.citations || [];
  const chunks = data.retrieved_chunks || [];
  const byNumber = new Map();
  citations.forEach((c, i) => {
    const key = c.citation_number;
    if (!byNumber.has(key)) byNumber.set(key, []);
    byNumber.get(key).push({ ...c, _i: i });
  });
  $("citation-count").textContent = String(byNumber.size);

  if (citations.length === 0) {
    const msg = data.abstained
      ? "No sources, because nothing in the documents answers this."
      : data.error
      ? "No sources, because no answer was written. The passages the search selected are listed below."
      : "This answer has no citations.";
    citList.innerHTML = `<p class="rail-empty">${escapeHtml(msg)}</p>`;
    return;
  }

  citList.innerHTML = [...byNumber.entries()]
    .sort((a, b) => a[0] - b[0])
    .map(([n, group]) => {
      const chunk = chunks.find((c) => Number(c.context_index) === Number(n)) || chunks.find((c) => c.chunk_id === group[0].chunk_id);
      const body = chunk ? renderSafeMarkdown(normalizeEllipsis(chunk.content || "")) : renderSafeMarkdown(cleanQuoteText(group[0].quote));
      const claims = group
        .map((c) => {
          const sim = Number(c.similarity_score || 0);
          const tone = !c.verified ? "danger" : sim >= 0.5 ? "ok" : "warn";
          const label = !c.verified ? "Not verified" : sim >= 0.5 ? "Verified" : "Weak match";
          return `<li class="passage__claim"><span class="status-tag status-tag--${tone}">${label} ${sim.toFixed(2)}</span> ${c.claim ? `“${renderInlineMarkdown(escapeHtml(c.claim), false)}”` : ""}</li>`;
        })
        .join("");
      const heading = chunk && chunk.heading ? chunk.heading.split(">").pop().trim() : "";
      return `
        <article class="passage passage--used" id="source-${n}" data-source="${n}" tabindex="-1" aria-labelledby="source-${n}-title">
          <div class="passage__head">
            <span class="passage__num" aria-hidden="true">${n}</span>
            <h3 class="passage__title" id="source-${n}-title"><span class="sr-only">Source ${n}: </span>${escapeHtml(group[0].document_title)}${heading ? `<span class="passage__heading">${escapeHtml(heading)}</span>` : ""}</h3>
          </div>
          <div class="passage__body markdown-body" data-passage-body>${body}</div>
          <ul class="passage__verify">${claims}</ul>
          <div class="passage__meta"><span>${escapeHtml(group[0].chunk_id)}</span>${chunk && chunk.rerank_score != null ? `<span>rerank ${Number(chunk.rerank_score).toFixed(2)}</span>` : ""}</div>
          <button type="button" class="btn btn--quiet passage__toggle" data-back-to-cite="${n}">Back to the answer</button>
        </article>`;
    })
    .join("");

  // Wrap each claim's supporting sentence so the highlighter can light it later.
  citList.querySelectorAll("[data-source]").forEach((card) => {
    const group = byNumber.get(Number(card.dataset.source)) || [];
    const body = card.querySelector("[data-passage-body]");
    group.forEach((c) => {
      const found = wrapQuote(body, cleanQuoteText(c.quote), c._i);
      if (!found && c.quote) {
        body.insertAdjacentHTML("beforeend", `<p class="md-para"><span class="kicker">Supporting sentence</span><br>${escapeHtml(cleanQuoteText(c.quote))}</p>`);
        wrapQuote(body, cleanQuoteText(c.quote), c._i);
      }
    });
  });
}

/* Finds `quote` in el's text (ignoring case and spacing) and wraps each word in .hl-w inside .hl[data-q]. */
function wrapQuote(el, quote, qIndex) {
  const norm = (s) => s.toLowerCase().replace(/[“”"’‘]/g, "'").replace(/\s+/g, " ");
  let needle = norm(String(quote || "").replace(/(\.\.\.|…)$/, "").trim());
  if (needle.length < 4) return false;
  const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
  const nodes = [];
  let raw = "";
  while (walker.nextNode()) {
    nodes.push({ node: walker.currentNode, start: raw.length });
    raw += walker.currentNode.nodeValue;
  }
  // Build a whitespace-collapsed copy with a map back to raw offsets.
  let normText = "";
  const map = [];
  let prevSpace = false;
  for (let i = 0; i < raw.length; i++) {
    const ch = raw[i];
    if (/\s/.test(ch)) {
      if (prevSpace) continue;
      prevSpace = true;
      normText += " ";
    } else {
      prevSpace = false;
      normText += norm(ch);
    }
    map.push(i);
  }
  let at = normText.indexOf(needle);
  if (at === -1 && needle.length > 60) {
    needle = needle.slice(0, 60);
    at = normText.indexOf(needle);
  }
  if (at === -1) return false;
  const rawStart = map[at];
  const rawEnd = map[at + needle.length - 1] + 1;
  let wordIndex = 0;
  nodes.forEach(({ node, start }) => {
    const end = start + node.nodeValue.length;
    if (end <= rawStart || start >= rawEnd) return;
    const from = Math.max(0, rawStart - start);
    const to = Math.min(node.nodeValue.length, rawEnd - start);
    const middle = from > 0 ? node.splitText(from) : node;
    middle.splitText(to - from);
    const wrap = document.createElement("span");
    wrap.className = "hl";
    wrap.dataset.q = String(qIndex);
    middle.nodeValue.split(/(\s+)/).forEach((part) => {
      if (!part) return;
      if (/^\s+$/.test(part)) {
        wrap.appendChild(document.createTextNode(part));
      } else {
        const w = document.createElement("span");
        w.className = "hl-w";
        w.style.setProperty("--i", String(wordIndex++));
        w.textContent = part;
        wrap.appendChild(w);
      }
    });
    middle.parentNode.replaceChild(wrap, middle);
  });
  return true;
}

function activateCitation(marker, { scroll = true } = {}) {
  const n = marker.dataset.cite;
  const ci = marker.dataset.ci;
  const scope = marker.closest(".tab-panel, .specimen") || document;
  scope.querySelectorAll(".cite.is-active").forEach((m) => { m.classList.remove("is-active"); m.removeAttribute("aria-pressed"); });
  scope.querySelectorAll(".hl.is-lit").forEach((h) => h.classList.remove("is-lit"));
  scope.querySelectorAll(".passage.is-active").forEach((p) => p.classList.remove("is-active"));
  marker.classList.add("is-active");
  marker.setAttribute("aria-pressed", "true");

  const card = scope.querySelector(`[data-source="${n}"]`);
  if (!card) {
    showToast(`Source ${n} isn’t in the list of passages.`, "error");
    return;
  }
  card.classList.add("is-active");
  const lit = ci != null ? card.querySelectorAll(`.hl[data-q="${ci}"]`) : [];
  const targets = lit.length ? lit : card.querySelectorAll(".hl");
  // Two frames so the transition runs even when re-lighting the same quote.
  requestAnimationFrame(() => requestAnimationFrame(() => targets.forEach((h) => h.classList.add("is-lit"))));
  if (!scroll) return;
  const sideBySide = window.matchMedia("(min-width: 961px)").matches;
  const rect = card.getBoundingClientRect();
  const offscreen = rect.top < 80 || rect.bottom > window.innerHeight;
  if (!sideBySide || offscreen) {
    card.scrollIntoView({ block: sideBySide ? "nearest" : "start", behavior: prefersReducedMotion() ? "auto" : "smooth" });
  }
  if (!sideBySide) card.focus({ preventScroll: true });
}

function renderSingleChunkCard(c) {
  const isUsed = isUsedChunk(c);
  const label = isUsed ? (c.context_index != null ? String(c.context_index) : "•") : "–";
  const denseVal = c.dense_score != null ? Math.max(0, Math.min(1, Number(c.dense_score))) : null;
  const sparseVal = c.sparse_score != null ? Math.max(0, Math.min(1, Number(c.sparse_score))) : null;
  const rerankVal = c.rerank_score != null ? Math.max(0, Math.min(1, Number(c.rerank_score))) : null;
  const rrfVal = Number(c.rrf_score || 0);
  const denseLabel = c.dense_rank != null && denseVal != null ? `#${c.dense_rank} · ${denseVal.toFixed(2)}` : "—";
  const sparseLabel = c.sparse_rank != null && sparseVal != null ? `#${c.sparse_rank} · ${sparseVal.toFixed(2)}` : "—";
  const rerankLabel = rerankVal != null ? rerankVal.toFixed(2) : "Off";
  const rrfLabel = rrfVal > 0 ? rrfVal.toFixed(4) : "—";
  const floor = Number((lastAskResponse?.effective_settings?.rerank_min_score) ?? currentSettings.rerankMinScore);

  const contentId = `chunk-text-${c._finalRank}`;
  const cleanContent = normalizeEllipsis(c.content || "");
  const { previewText, truncated: needsExpand } = truncateChunkPreview(cleanContent, 320);
  const previewHtml = renderSafeMarkdown(previewText);
  const fullHtml = needsExpand ? renderSafeMarkdown(cleanContent) : previewHtml;
  chunkTextStates.set(contentId, { previewHtml, fullHtml, expanded: false });
  const plainReason = formatPlainSelectionReason(c.selection_reason);
  const heading = c.heading ? c.heading.split(">").pop().trim() : "";

  return `
    <article class="passage ${isUsed ? "passage--used" : "passage--dropped"}" id="chunk-card-${c.context_index != null ? c.context_index : `raw-${c._finalRank}`}">
      <div class="passage__head">
        <span class="passage__num" title="${isUsed ? "Sent to the model" : "Not used"}">${label}</span>
        <h3 class="passage__title"><span class="sr-only">${isUsed ? "Used" : "Not used"}, rank ${c._finalRank}: </span>${escapeHtml(c.document_title)}${heading ? `<span class="passage__heading">${escapeHtml(heading)}</span>` : ""}</h3>
      </div>
      ${plainReason ? `<p class="passage__reason">${escapeHtml(plainReason)}</p>` : ""}
      <div class="passage__body markdown-body" id="${contentId}">${previewHtml}</div>
      ${needsExpand ? `<button type="button" class="btn btn--quiet passage__toggle" data-toggle-text="${contentId}" aria-expanded="false" aria-controls="${contentId}">Show full text</button>` : ""}
      ${rerankVal != null ? `<div class="meter meter--mini" style="--floor:${Math.min(1, floor)}"><span class="meter__track"><span class="meter__fill${rerankVal >= floor ? " meter__fill--ok" : ""}" style="--v:${Math.max(0.005, rerankVal)}"></span><span class="meter__floor"></span></span></div>` : ""}
      <dl class="passage__scores">
        <div><dt>Rerank</dt><dd>${rerankLabel}</dd></div>
        <div><dt>Vector</dt><dd>${denseLabel}</dd></div>
        <div><dt>Keyword</dt><dd>${sparseLabel}</dd></div>
        <div><dt>RRF (k=60)</dt><dd>${rrfLabel}</dd></div>
      </dl>
      <div class="passage__meta"><span>Rank ${c._finalRank}</span><span>${c.token_count || 0} tokens</span><span>${escapeHtml(c.chunk_id)}</span></div>
    </article>`;
}

function renderChunksSection(data) {
  const chunksList = $("chunks-list");
  const rawChunks = (data.retrieved_chunks || []).map((c, idx) => ({ ...c, _finalRank: idx + 1 }));
  const usedCount = rawChunks.filter(isUsedChunk).length;
  $("chunk-count").textContent = String(rawChunks.length);
  $("context-used-summary").textContent = `${usedCount} used of ${rawChunks.length}`;

  if (rawChunks.length === 0) {
    chunksList.innerHTML = `<p class="rail-empty">No passages matched the selected documents or the minimum keyword score. Widen the document scope in Settings and ask again.</p>`;
    return;
  }

  const sorted = [...rawChunks];
  if (currentChunkSort === "rerank_score") {
    sorted.sort((a, b) => {
      const sa = a.rerank_score != null ? Number(a.rerank_score) : Number(a.final_score || 0);
      const sb = b.rerank_score != null ? Number(b.rerank_score) : Number(b.final_score || 0);
      return sb - sa;
    });
  }
  const used = sorted.filter(isUsedChunk);
  const dropped = sorted.filter((c) => !isUsedChunk(c));
  const floor = Number((data.effective_settings && data.effective_settings.rerank_min_score) ?? currentSettings.rerankMinScore);

  let html = used.length
    ? used.map(renderSingleChunkCard).join("")
    : `<p class="rail-empty">No passage reached the minimum rerank score (${floor.toFixed(2)}).</p>`;
  if (dropped.length) {
    html += `<button type="button" class="btn btn--ghost dropped-toggle" id="toggle-dropped-chunks-btn" aria-expanded="${showDroppedChunks}" aria-controls="dropped-chunks-container">${showDroppedChunks ? "Hide" : "Show"} ${dropped.length} passage${dropped.length === 1 ? "" : "s"} not used</button>
      <div id="dropped-chunks-container" class="passages"${showDroppedChunks ? "" : " hidden"}>${dropped.map(renderSingleChunkCard).join("")}</div>`;
  }
  chunksList.innerHTML = html;
}

function toggleChunkText(contentId, btnEl) {
  const el = $(contentId);
  const state = chunkTextStates.get(contentId);
  if (!el || !state) return;
  state.expanded = !state.expanded;
  el.innerHTML = state.expanded ? state.fullHtml : state.previewHtml;
  btnEl.textContent = state.expanded ? "Show less" : "Show full text";
  btnEl.setAttribute("aria-expanded", String(state.expanded));
}

function renderMetricsSection(data) {
  const retMs = Number(data.retrieval_latency_ms || 0);
  const rerankMs = Number(data.rerank_latency_ms || 0);
  const llmMs = Number(data.generation_latency_ms || 0);
  const totalMs = Number(data.total_latency_ms || 0);
  const pTok = Number(data.prompt_tokens || 0);
  const cTok = Number(data.completion_tokens || 0);
  const totTok = Number(data.total_tokens || pTok + cTok);

  $("metric-retrieval-ms").textContent = fmtMs(retMs, 1);
  $("metric-rerank-inline").textContent = fmtMs(rerankMs, 1);
  $("metric-llm-ms").textContent = fmtMs(llmMs);
  $("metric-total-ms").textContent = fmtMs(totalMs);
  $("metric-tokens-total").textContent = fmtInt.format(totTok);
  $("metric-retrieval-card").textContent = fmtMs(retMs, 1);
  $("metric-llm-card").textContent = fmtMs(llmMs);
  $("metric-total-card").textContent = fmtMs(totalMs);
  $("metric-tokens-card").textContent = fmtInt.format(totTok);
  $("metric-rerank-sub").textContent = `Rerank ${fmtMs(rerankMs, 1)}`;
  $("metric-model-sub").textContent = (data.effective_settings && data.effective_settings.llm_model) || currentSettings.llmModel;
  $("metric-status-sub").textContent = data.abstained ? "No answer (refused)" : data.error ? "Model error" : "Answered";
  $("metric-tokens-sub").textContent = `${fmtInt.format(pTok)} prompt / ${fmtInt.format(cTok)} out`;

  const rewrites = Array.isArray(data.expanded_queries) ? data.expanded_queries : [];
  $("expanded-queries-list").textContent = rewrites.join(" · ");
  show($("expanded-queries-row"), rewrites.length > 0);
  const fb = data.fallback_used === "lexical_evidence";
  $("fallback-used-label").textContent = fb ? "lexical evidence" : "";
  show($("fallback-used-row"), fb);
}


/* =====================================================================
   AGENT TRACE (component; shown only in the local preview with sample data)
   ===================================================================== */
function renderAgentTrace(steps) {
  const list = $("agent-trace-list");
  list.innerHTML = steps
    .map(
      (s) => `<li class="trace__step is-${s.status}">
        <p class="trace__name">${escapeHtml(s.name)}${s.time ? ` <span class="trace__time">${escapeHtml(s.time)}</span>` : ""}</p>
        <p class="trace__detail">${s.detail}</p>
      </li>`
    )
    .join("");
  show($("agent-trace"), true);
}

const SAMPLE_REFUND = {
  question: "A customer wants a 700 rupee refund. Who must approve it?",
  answer: "The shift manager must approve it [1]. Cashiers can only approve refunds up to 500 rupees [1].",
  quotes: ["Any refund above 500 rupees must be approved by the shift manager.", "Cashiers can approve refunds up to 500 rupees."],
  used: {
    chunk_id: "doc_08_bluebird_cafe::chunk_002",
    document_title: "Bluebird Cafe Staff Handbook",
    heading: "Bluebird Cafe Staff Handbook > Refund Policy",
    content: "A customer can get a full refund within 30 minutes of buying a drink if it was made wrong. Cashiers can approve refunds up to 500 rupees. Any refund above 500 rupees must be approved by the shift manager. Bakery items cannot be refunded, but they can be replaced if they are stale.",
    rerank_score: 0.98,
  },
  dropped: {
    chunk_id: "doc_08_bluebird_cafe::chunk_001",
    document_title: "Bluebird Cafe Staff Handbook",
    heading: "Bluebird Cafe Staff Handbook > Staff Roles",
    content: "…Shift Manager: The shift manager opens and closes the cafe, counts the cash drawer and approves refunds above 500 rupees.",
    rerank_score: 0.04,
  },
};

function renderAgentPreview() {
  switchToTab("tab-playground");
  $("question-input").value = SAMPLE_REFUND.question;
  const data = {
    question: SAMPLE_REFUND.question,
    answer: SAMPLE_REFUND.answer,
    abstained: false,
    citations: SAMPLE_REFUND.quotes.map((q, i) => ({
      citation_number: 1, chunk_id: SAMPLE_REFUND.used.chunk_id, document_id: "doc_08_bluebird_cafe", document_title: SAMPLE_REFUND.used.document_title,
      source: "", claim: i === 0 ? "The shift manager must approve it." : "Cashiers can only approve refunds up to 500 rupees.", quote: q, similarity_score: i === 0 ? 0.81 : 0.77, verified: true,
    })),
    verified_citations_count: 2,
    total_citations_count: 2,
    retrieved_chunks: [
      { ...SAMPLE_REFUND.used, selected: true, selection_status: "used", context_index: 1, selection_reason: "Used: sample", token_count: 58, rrf_score: 0.0328 },
      { ...SAMPLE_REFUND.dropped, selected: false, selection_status: "dropped", context_index: null, selection_reason: "Dropped: below the 0.25 minimum score", token_count: 31, rrf_score: 0.0161 },
    ],
    effective_settings: { rerank_min_score: 0.25, llm_model: "sample" },
  };
  lastAskResponse = data;
  renderAskResponse(data);
  setStatus("Sample", "warn");
  renderAgentTrace([
    { name: "Plan", status: "done", time: "Sample", detail: "One fact to find: who can approve a refund above 500 rupees. Search the cafe handbook." },
    { name: "Search", status: "done", time: "Sample", detail: "Hybrid search found 5 passages. <code>Refund Policy</code> scored 0.98; <code>Staff Roles</code> scored 0.04 and was dropped." },
    { name: "Check", status: "done", time: "Sample", detail: "Both answer sentences match a sentence in <code>Refund Policy</code>. No second search needed." },
    { name: "Answer", status: "active", time: "Sample", detail: "Wrote 2 sentences, each citing passage 1." },
  ]);
  showToast("Local preview: the answer and agent steps are sample data.");
}

/* =====================================================================
   HOME: THE SPECIMEN (question → passages → cited answer)
   ===================================================================== */
const SPECIMENS = {
  answer: {
    question: SAMPLE_REFUND.question,
    sentences: [
      { text: "The shift manager must approve it.", quote: 0 },
      { text: "Cashiers can only approve refunds up to 500 rupees.", quote: 1 },
    ],
    passages: [
      { ...SAMPLE_REFUND.used, n: 1, used: true },
      { ...SAMPLE_REFUND.dropped, used: false },
    ],
  },
  refusal: {
    question: "What is the wifi password?",
    best: 0.11,
    floor: 0.25,
    passages: [
      { document_title: "Zephyr ZX-400 Router Guide", heading: "Initial Setup", chunk_id: "doc_11_zephyr_router::chunk_001", rerank_score: 0.11, used: false, content: "1. Plug in the power adapter and wait until the green LED blinks. 2. Connect the modem to the WAN port…" },
      { document_title: "Zephyr ZX-400 Router Guide", heading: "Factory Reset", chunk_id: "doc_11_zephyr_router::chunk_005", rerank_score: 0.04, used: false, content: "To reset the router, hold the Reset button for 10 seconds while the router is powered on, until all LEDs flash once…" },
    ],
  },
};
let specimenTimers = [];

function specimenPassage(p, i, floor) {
  const heading = String(p.heading || "").split(">").pop().trim();
  const score = Number(p.rerank_score);
  return `
    <article class="passage ${p.used ? "passage--used" : "passage--dropped"}" ${p.used ? `data-source="${p.n}"` : ""} data-enter="rail" style="--d:${300 + i * 180}">
      <div class="passage__head">
        <span class="passage__num" aria-hidden="true">${p.used ? p.n : "–"}</span>
        <h3 class="passage__title">${escapeHtml(p.document_title)}<span class="passage__heading">${escapeHtml(heading)}${p.used ? "" : " · not used"}</span></h3>
      </div>
      <div class="passage__body" data-passage-body><p class="md-para">${escapeHtml(p.content)}</p></div>
      <div class="meter meter--mini" style="--floor:${floor}"><span class="meter__track"><span class="meter__fill${score >= floor ? " meter__fill--ok" : ""}" data-meter="${Math.max(0.005, score)}"></span><span class="meter__floor"></span></span></div>
      <div class="passage__meta"><span>rerank ${score.toFixed(2)}${score < floor ? `, below ${floor.toFixed(2)}` : ""}</span><span>${escapeHtml(p.chunk_id)}</span></div>
    </article>`;
}

function renderSpecimen(kind) {
  const spec = SPECIMENS[kind];
  const root = $("specimen");
  root.dataset.state = kind;
  root.classList.remove("is-playing", "is-static");
  specimenTimers.forEach(clearTimeout);
  specimenTimers = [];
  const floor = spec.floor || 0.25;
  $("specimen-q").textContent = spec.question;
  $("specimen-rail").innerHTML = spec.passages.map((p, i) => specimenPassage(p, i, floor)).join("");
  const answer = $("specimen-answer");
  if (kind === "answer") {
    $("specimen-answer-kicker").textContent = "Sample answer";
    answer.innerHTML = `<div class="prose"><p class="md-para">${spec.sentences
      .map((s, i) => `<span data-enter style="--d:${900 + i * 380}">${escapeHtml(s.text)}<button type="button" class="cite" data-cite="1" data-ci="${s.quote}" aria-label="Source 1: highlight the sentence this came from">1</button></span>`)
      .join(" ")}</p></div><p class="specimen__verdict" data-enter style="--d:1700"><span class="status-tag status-tag--ok">2 of 2 sentences matched to the passage</span></p>`;
    const body = $("specimen-rail").querySelector("[data-source='1'] [data-passage-body]");
    SAMPLE_REFUND.quotes.forEach((q, i) => wrapQuote(body, q, i));
  } else {
    $("specimen-answer-kicker").textContent = "Result";
    answer.innerHTML = `<div class="refusal" data-enter style="--d:800">
      <p class="refusal__kicker">No answer</p>
      <p class="refusal__title">Your documents don’t say.</p>
      <p class="refusal__reason">The closest passage scored ${spec.best.toFixed(2)}. An answer needs at least ${floor.toFixed(2)}, so nothing was sent to the model and nothing was made up.</p>
      <div class="meter" style="--floor:${floor}"><span class="meter__track"><span class="meter__fill" data-meter="${spec.best}"></span><span class="meter__floor"></span></span><span class="meter__labels"><span>best ${spec.best.toFixed(2)}</span><span>needed ${floor.toFixed(2)}</span></span></div>
    </div>`;
  }
}

function playSpecimen() {
  const root = $("specimen");
  const meters = root.querySelectorAll("[data-meter]");
  if (prefersReducedMotion()) {
    root.classList.add("is-static");
    meters.forEach((m) => m.style.setProperty("--v", m.dataset.meter));
    const first = root.querySelector(".cite");
    if (first) activateCitation(first, { scroll: false });
    return;
  }
  root.classList.remove("is-playing");
  meters.forEach((m) => m.style.setProperty("--v", "0"));
  void root.offsetWidth;
  root.classList.add("is-playing");
  specimenTimers.push(setTimeout(() => meters.forEach((m) => m.style.setProperty("--v", m.dataset.meter)), 650));
  const first = root.querySelector(".cite");
  if (first) specimenTimers.push(setTimeout(() => activateCitation(first, { scroll: false }), 2000));
}

function initSpecimen() {
  const root = $("specimen");
  if (!root) return;
  renderSpecimen("answer");
  root.addEventListener("click", (e) => {
    const opt = e.target.closest("[data-specimen]");
    if (opt) {
      root.querySelectorAll("[data-specimen]").forEach((b) => b.setAttribute("aria-pressed", String(b === opt)));
      renderSpecimen(opt.dataset.specimen);
      playSpecimen();
      return;
    }
    const marker = e.target.closest(".cite");
    if (marker) {
      specimenTimers.forEach(clearTimeout);
      activateCitation(marker);
    }
  });
  $("specimen-replay").addEventListener("click", () => {
    renderSpecimen(root.dataset.state);
    playSpecimen();
  });
  if (typeof IntersectionObserver === "undefined") {
    playSpecimen();
    return;
  }
  const io = new IntersectionObserver((entries) => {
    if (entries.some((en) => en.isIntersecting)) {
      io.disconnect();
      playSpecimen();
    }
  }, { threshold: 0.25 });
  io.observe(root);
}

/* =====================================================================
   EVALUATION
   ===================================================================== */
function updateEvalRunButtonLabels() {
  const selectEl = $("ablation-config-select");
  const shortName = ABLATION_SHORT_LABELS[selectEl.value] || selectEl.value;
  $("run-selected-eval-btn").textContent = `Run ${shortName}`;
}

function initEvalControls() {
  const selectEl = $("ablation-config-select");
  selectEl.addEventListener("change", () => {
    updateEvalRunButtonLabels();
    if (currentEvalReport) renderEvalDashboard(currentEvalReport);
  });
  updateEvalRunButtonLabels();
  $("eval-category-filter").addEventListener("change", () => currentEvalReport && renderQuestionsTable(currentEvalReport));
  $("eval-search-filter").addEventListener("input", () => currentEvalReport && renderQuestionsTable(currentEvalReport));
  $("questions-show-all-btn").addEventListener("click", () => {
    showAllQuestions = true;
    if (currentEvalReport) renderQuestionsTable(currentEvalReport);
    $("questions-tbody").rows[QUESTION_ROWS]?.querySelector("button")?.focus();
  });
  $("run-selected-eval-btn").addEventListener("click", () => triggerEvaluationRun(selectEl.value));
  $("run-eval-btn").addEventListener("click", () => triggerEvaluationRun(null));

  // Row actions in both question tables (no inline handlers).
  $("eval-benchmark-view").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-action]");
    if (!btn) return;
    if (btn.dataset.action === "try") tryQuestionInPlayground(btn.dataset.question || "");
    else if (btn.dataset.action === "open-bank") openQuestionBankRow(btn.dataset.qid || "");
  });
}

async function triggerEvaluationRun(selectedConfig) {
  const runAllBtn = $("run-eval-btn");
  const runSelBtn = $("run-selected-eval-btn");
  const evalLoading = $("eval-loading");
  const evalError = $("eval-error");
  runAllBtn.disabled = true;
  runSelBtn.disabled = true;
  evalError.hidden = true;
  evalLoading.hidden = false;
  if (selectedConfig) runSelBtn.textContent = `Running ${ABLATION_SHORT_LABELS[selectedConfig] || selectedConfig}…`;
  else runAllBtn.textContent = "Running all 4…";

  try {
    const question_set = $("eval-question-set-select")?.value || "golden_only";
    const doc_id = question_set === "one_document" ? $("eval-question-doc-select")?.value : null;
    const payload = { question_set };
    if (selectedConfig) payload.config = selectedConfig;
    if (doc_id) payload.doc_id = doc_id;
    const res = await fetch("/api/v1/eval/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const errJson = await res.json().catch(() => ({}));
      throw new Error(errJson.detail || `HTTP ${res.status}`);
    }
    currentEvalReport = await res.json();
    renderEvalDashboard(currentEvalReport);
    showToast(selectedConfig ? `Finished the evaluation for ${ABLATION_LABELS[selectedConfig]}.` : "Finished the evaluation for all 4 setups.", "success");
  } catch (err) {
    evalError.innerHTML = `<p class="notice__title">The evaluation didn’t finish.</p><p class="notice__text">${escapeHtml(err.message)}. ${/401|403/.test(err.message) ? "Sign in as admin to run evaluations." : "Check the server log, then run it again."}</p>`;
    evalError.hidden = false;
  } finally {
    evalLoading.hidden = true;
    runAllBtn.disabled = false;
    runSelBtn.disabled = false;
    runAllBtn.textContent = "Run all 4";
    updateEvalRunButtonLabels();
  }
}

async function loadEvalReport() {
  const evalLoading = $("eval-loading");
  const evalError = $("eval-error");
  try {
    evalLoading.hidden = false;
    const res = await fetch("/api/v1/eval/report");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    currentEvalReport = await res.json();
    renderEvalDashboard(currentEvalReport);
  } catch (err) {
    evalError.innerHTML = `<div class="notice__row"><span class="notice__title">Couldn’t load the evaluation report (${escapeHtml(err.message)}).</span><button type="button" class="btn btn--ghost" data-retry>Try again</button></div><p class="notice__text">If no report exists yet, press “Run all 4” to create one.</p>`;
    evalError.querySelector("[data-retry]").addEventListener("click", () => { evalError.hidden = true; loadEvalReport(); });
    evalError.hidden = false;
  } finally {
    evalLoading.hidden = true;
  }
}

/* Returns the warning to show above the scores, or "" when a real model wrote the answers. */
function evalReportWarning(report) {
  const meta = report && report.metadata;
  if (!meta || !meta.answerer) {
    return "This report doesn't record how it was made. Older reports used a stand-in that copies sentences from the documents, with offline embeddings, so don't read these scores as Gemini results.";
  }
  if (meta.answerer === "extractive") {
    return "No AI model wrote these answers. A stand-in copied sentences from the documents, so faithfulness is close to 100% by design. Use these answer scores only to spot regressions.";
  }
  return "";
}

function renderAblationTable(runs, selectedKey) {
  const availKeys = Object.keys(ABLATION_LABELS).filter((k) => runs[k]);
  const higherBetter = ["recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5", "answer_accuracy", "faithfulness", "citation_recall", "abstention_accuracy"];
  const bestVals = {};
  higherBetter.forEach((mk) => { bestVals[mk] = Math.max(...availKeys.map((k) => Number(runs[k].metrics[mk] ?? -1))); });
  const getLat = (rm) => Number(rm.avg_retrieval_latency_ms ?? rm.avg_latency_ms ?? 9999);
  const bestLatency = Math.min(...availKeys.map((k) => getLat(runs[k].metrics)));
  const cell = (val, best, text, lowerBetter = false) => {
    const isBest = val != null && (lowerBetter ? Math.abs(val - best) <= 0.02 : Math.abs(val - best) <= 0.0005);
    return `<td class="${isBest ? "is-best" : ""}">${text}${isBest ? '<span class="sr-only"> (best)</span>' : ""}</td>`;
  };
  $("ablation-tbody").innerHTML = availKeys
    .map((k) => {
      const rm = runs[k].metrics;
      const lat = getLat(rm);
      return `<tr class="${k === selectedKey ? "is-selected" : ""}">
        <th scope="row" class="sticky-col">${ABLATION_LABELS[k]}${k === selectedKey ? '<span class="sr-only"> (selected)</span>' : ""}</th>
        ${cell(rm.recall_at_1, bestVals.recall_at_1, pct(rm.recall_at_1))}
        ${cell(rm.recall_at_3, bestVals.recall_at_3, pct(rm.recall_at_3))}
        ${cell(rm.recall_at_5, bestVals.recall_at_5, pct(rm.recall_at_5))}
        ${cell(rm.mrr_at_5, bestVals.mrr_at_5, rm.mrr_at_5.toFixed(3))}
        ${cell(rm.ndcg_at_5, bestVals.ndcg_at_5, rm.ndcg_at_5.toFixed(3))}
        ${cell(rm.answer_accuracy, bestVals.answer_accuracy, pct(rm.answer_accuracy))}
        ${cell(rm.faithfulness, bestVals.faithfulness, fmtPct(rm.faithfulness))}
        ${cell(rm.citation_recall, bestVals.citation_recall, pct(rm.citation_recall))}
        ${cell(rm.abstention_accuracy, bestVals.abstention_accuracy, pct(rm.abstention_accuracy))}
        ${cell(lat, bestLatency, fmtMs(lat, 1), true)}
      </tr>`;
    })
    .join("");
}

/* Says so when the report has no results for the selected setup, instead of leaving another setup's scores up. */
function renderMissingConfig(selectedKey) {
  const noteEl = $("eval-config-missing");
  const name = ABLATION_LABELS[selectedKey] || selectedKey;
  noteEl.textContent = `This report has no results for ${name}. Press “Run ${ABLATION_SHORT_LABELS[selectedKey] || name}” to add them.`;
  noteEl.hidden = false;
  $("eval-kpi-groups").hidden = true;
  ["type-cards", "category-cards", "failed-questions-tbody", "questions-tbody"].forEach((id) => { $(id).innerHTML = ""; });
  $("failed-questions-count").textContent = "0";
  $("failed-config-label").textContent = name;
  $("questions-count-note").textContent = "";
}

/* Counts behind each headline percentage, from the per-question results in the report. */
function countsFor(run) {
  const qs = run.questions || [];
  const answerable = qs.filter((q) => !q.should_abstain);
  const traps = qs.filter((q) => q.should_abstain);
  const answered = qs.filter((q) => !q.abstained);
  const full = (arr, key) => arr.filter((q) => Number(q[key]) >= 0.9999).length;
  return {
    has: qs.length > 0,
    total: qs.length,
    answerable: answerable.length,
    traps: traps.length,
    answered: answered.length,
    recall5: full(answerable, "recall_at_5"),
    mrrFirst: full(answerable, "mrr_at_5"),
    correct: full(qs, "answer_accuracy"),
    citedAll: full(answerable.filter((q) => !q.abstained), "citation_recall"),
    answerableAnswered: answerable.filter((q) => !q.abstained).length,
    trapsRefused: traps.filter((q) => q.abstained).length,
    wrongRefusals: answerable.filter((q) => q.abstained).length,
  };
}

function kpi(name, value, count, note) {
  return `<div class="kpi"><dt class="kpi__name">${name}</dt><dd class="kpi__value">${value}</dd>${count ? `<dd class="kpi__count">${count}</dd>` : ""}${note ? `<dd class="kpi__note">${note}</dd>` : ""}</div>`;
}

function renderEvalDashboard(report) {
  $("eval-benchmark-view").removeAttribute("data-pending");
  const warningEl = $("eval-report-warning");
  if (warningEl) {
    const warning = evalReportWarning(report);
    warningEl.querySelector("span").textContent = warning;
    warningEl.hidden = !warning;
  }

  const selectedKey = $("ablation-config-select").value;
  const runs = report.ablation_runs || {};
  const activeRun = runs[selectedKey];
  renderAblationTable(runs, selectedKey);
  if (!activeRun) {
    renderMissingConfig(selectedKey);
    return;
  }
  $("eval-config-missing").hidden = true;
  $("eval-kpi-groups").hidden = false;

  const c = countsFor(activeRun);
  const totalQs = activeRun.total_questions || report.dataset_size || c.total;
  const ansQs = activeRun.answerable_questions ?? c.answerable;
  const trapQs = activeRun.unanswerable_questions ?? c.traps;
  $("eval-subtitle-text").textContent = `${totalQs} test questions: ${ansQs} with an answer in the documents and ${trapQs} without one. Four retrieval setups are compared.`;

  const m = activeRun.metrics;
  const of = (x, n) => `${x} of ${n}`;
  $("eval-retrieval-kpis").innerHTML = [
    kpi("Recall@5", pct(m.recall_at_5), c.has ? `${of(c.recall5, c.answerable)} questions` : `${ansQs} questions`, "had every gold passage in the top 5"),
    kpi("MRR@5", m.mrr_at_5.toFixed(3), c.has ? `${of(c.mrrFirst, c.answerable)} questions` : "", "had a gold passage ranked first"),
    kpi("nDCG@5", m.ndcg_at_5.toFixed(3), `${ansQs} questions`, "ranking quality, 1.0 is perfect"),
  ].join("");
  const wrong = activeRun.wrong_refusals ?? (c.has ? c.wrongRefusals : null);
  $("eval-answer-kpis").innerHTML = [
    kpi("Answer accuracy", pct(m.answer_accuracy), c.has ? `${of(c.correct, c.total)} fully correct` : `${totalQs} questions`, "average share of key facts covered; fully correct means every fact"),
    kpi("Faithfulness", fmtPct(m.faithfulness), `${activeRun.answered_questions ?? c.answered} answers`, "word overlap with the cited passages"),
    kpi("Citation recall", pct(m.citation_recall), c.has ? `${of(c.citedAll, c.answerableAnswered)} answers` : "", "cited every gold passage"),
    kpi("Abstention", pct(m.abstention_accuracy), c.has ? `${of(c.trapsRefused, c.traps)} refused` : `${trapQs} questions`, wrong != null ? `of the questions with no answer; ${wrong} of ${ansQs} answerable were wrongly refused` : "of the questions with no answer"),
  ].join("");

  const badgeEl = $("eval-dataset-badge");
  const qSetLabel = { golden_only: "golden only", golden_and_synthetic: "golden + synthetic", synthetic_only: "synthetic only", one_document: "one document" }[report.question_set] || report.question_set || "golden only";
  const totalQ = report.dataset_size || (activeRun.questions || []).length;
  const synCount = report.synthetic_count || 0;
  badgeEl.innerHTML = `<span>${totalQ} approved questions</span><span class="tag ${synCount > 0 ? "" : "tag--golden"}">${escapeHtml(qSetLabel)}${synCount > 0 ? `, ${synCount} synthetic` : ""}</span>`;

  const breakdown = (entries, groupKey, label) => {
    const qs = activeRun.questions || [];
    const rows = entries
      .map(([key, stats]) => {
        const group = qs.filter((q) => q[groupKey] === key);
        const correct = group.filter((q) => Number(q.answer_accuracy) >= 0.9999).length;
        const r5 = stats.recall_at_5 != null ? pct(stats.recall_at_5) : "—";
        return `<tr><th scope="row">${escapeHtml(key.replace(/_/g, " "))}</th><td>${stats.count}</td><td>${pct(stats.answer_accuracy)}${group.length ? ` <span class="num__count">${correct}/${group.length}</span>` : ""}</td><td>${r5}</td></tr>`;
      })
      .join("");
    return `<div class="table-wrap"><table class="data-table"><thead><tr><th scope="col">${label}</th><th scope="col">Questions</th><th scope="col">Answer acc. <span class="sr-only">and fully correct count</span></th><th scope="col">Recall@5</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  };
  $("type-cards").innerHTML = breakdown(Object.entries(activeRun.by_type || {}), "type", "Type");
  $("category-cards").innerHTML = breakdown(Object.entries(activeRun.by_category || {}), "category", "Category");

  renderFailedQuestionsSection(activeRun, selectedKey);
  renderQuestionsTable(report);
}

function actionButtons(q) {
  return `<div class="cell-actions">
    <button type="button" class="btn btn--ghost" data-action="try" data-question="${escapeHtml(q.question)}">Ask it</button>
    <button type="button" class="btn btn--ghost" data-action="open-bank" data-qid="${escapeHtml(q.id)}">Open in bank</button>
  </div>`;
}

function renderFailedQuestionsSection(activeRun, selectedKey) {
  const tbody = $("failed-questions-tbody");
  const configName = ABLATION_LABELS[selectedKey] || selectedKey;
  $("failed-config-label").textContent = configName;
  const failed = (activeRun.questions || []).filter((q) => (q.should_abstain ? !q.abstained || q.answer_accuracy < 1.0 : q.recall_at_5 < 1.0 || q.answer_accuracy < 1.0));
  $("failed-questions-count").textContent = `${failed.length} of ${(activeRun.questions || []).length}`;
  if (failed.length === 0) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">Every question passed for ${escapeHtml(configName)}.</td></tr>`;
    return;
  }
  tbody.innerHTML = failed
    .map((q) => {
      const expected = q.should_abstain
        ? "Should refuse (no answer in the documents)"
        : q.expected_answer
        ? `${q.expected_answer} (key facts: ${(q.key_facts || []).join(", ")})`
        : `Passages: ${(q.expected_chunk_ids || []).join(", ")} | Facts: ${(q.key_facts || []).join(", ")}`;
      const got = q.abstained
        ? `Refused (${(q.answer_accuracy * 100).toFixed(0)}% accuracy)`
        : `${q.answer || "—"} (${(q.answer_accuracy * 100).toFixed(0)}% of facts, Recall@5 ${(q.recall_at_5 * 100).toFixed(0)}%)`;
      return `<tr>
        <td data-label="ID"><strong class="mono">${escapeHtml(q.id)}</strong></td>
        <td data-label="Question">${escapeHtml(q.question)}</td>
        <td data-label="Expected"><div class="cell-clip">${escapeHtml(expected)}</div></td>
        <td data-label="Got"><div class="cell-clip">${escapeHtml(got)}</div></td>
        <td data-label="Setup"><span class="tag">${escapeHtml(ABLATION_SHORT_LABELS[selectedKey] || selectedKey)}</span></td>
        <td>${actionButtons(q)}</td>
      </tr>`;
    })
    .join("");
}

const QUESTION_ROWS = 20;
let showAllQuestions = false;

function renderQuestionsTable(report) {
  const selectedKey = $("ablation-config-select").value;
  const activeRun = (report.ablation_runs || {})[selectedKey];
  if (!activeRun) return;
  const catFilter = $("eval-category-filter").value;
  const textFilter = $("eval-search-filter").value.trim().toLowerCase();
  const all = activeRun.questions || [];
  const filtered = all.filter((q) => {
    if (catFilter !== "all" && q.category !== catFilter) return false;
    if (textFilter) {
      const hay = `${q.id} ${q.question} ${(q.expected_chunk_ids || []).join(" ")}`.toLowerCase();
      if (!hay.includes(textFilter)) return false;
    }
    return true;
  });
  const capped = !showAllQuestions && !textFilter && catFilter === "all" && filtered.length > QUESTION_ROWS;
  const shown = capped ? filtered.slice(0, QUESTION_ROWS) : filtered;
  $("questions-count-note").textContent = `Showing ${shown.length} of ${all.length} questions.`;
  const moreBtn = $("questions-show-all-btn");
  moreBtn.hidden = !capped;
  moreBtn.textContent = `Show all ${filtered.length} questions`;
  if (!filtered.length) {
    $("questions-tbody").innerHTML = `<tr><td colspan="9" class="empty-row">No questions match. Clear the search or pick “All categories”.</td></tr>`;
    return;
  }
  $("questions-tbody").innerHTML = shown
    .map((q) => {
      const exp = (q.expected_chunk_ids || []).length
        ? q.expected_chunk_ids.map((id) => `<code>${escapeHtml(id)}</code>`).join("<br>")
        : `<span class="num__count">None (should refuse)</span>`;
      const top = (q.retrieved_chunk_ids || [])[0] ? `<code>${escapeHtml(q.retrieved_chunk_ids[0])}</code>` : "—";
      return `<tr>
        <td data-label="ID"><strong class="mono">${escapeHtml(q.id)}</strong></td>
        <td data-label="Category"><span class="tag">${escapeHtml(q.category)}</span></td>
        <td data-label="Question">${escapeHtml(q.question)}</td>
        <td data-label="Gold passages">${exp}</td>
        <td data-label="Top retrieved">${top}</td>
        <td data-label="Recall@5" class="num">${q.should_abstain ? "—" : `${(q.recall_at_5 * 100).toFixed(0)}%`}</td>
        <td data-label="MRR@5" class="num">${q.should_abstain ? "—" : q.mrr_at_5.toFixed(2)}</td>
        <td data-label="Answer acc." class="num"><strong>${(q.answer_accuracy * 100).toFixed(0)}%</strong></td>
        <td>${actionButtons(q)}</td>
      </tr>`;
    })
    .join("");
}

window.tryQuestionInPlayground = function (questionText) {
  switchToTab("tab-playground");
  $("question-input").value = questionText;
  runAskQuery();
};
const tryQuestionInPlayground = window.tryQuestionInPlayground;

/* =====================================================================
   DOCUMENTS
   ===================================================================== */
const SANDBOX_SAMPLE_DOC = {
  title: "Willow Creek Community Garden Handbook",
  filename: "willow_creek_sample.md",
  content: `# Willow Creek Community Garden Handbook

## Plot Types and Annual Fees
Plots are assigned for one growing season (April 1 to October 31).

| Plot Size | Dimensions | Seasonal Fee | Water Included |
| --- | --- | --- | --- |
| Small | 4 ft x 8 ft | $35 | Yes |
| Medium | 8 ft x 12 ft | $60 | Yes |
| Large | 10 ft x 20 ft | $95 | Yes |

## Garden Rules
- **Organic Only:** Synthetic pesticides and herbicides are prohibited.
- **Personal Use Only:** Produce grown in Willow Creek plots is for personal and family use or food-bank donation; commercial sale at markets is not permitted.
- **Quiet Hours:** Garden gates are open from 6:00 AM to 9:00 PM daily.
`,
};

function handleDocumentCardClick(e) {
  const btn = e.target.closest("button[data-action]");
  if (!btn) return;
  const action = btn.dataset.action;
  const docId = btn.dataset.docId || "";
  const docTitle = btn.dataset.docTitle || docId;
  if (action === "view-chunks") window.openDocumentChunksModal(docId, docTitle, btn);
  else if (action === "gen-questions") window.startDocQuestionGeneration(docId, btn);
  else if (action === "delete-doc") window.promptDeleteDocument(docId, docTitle, btn);
}

function initCorpusControls() {
  $("refresh-docs-btn").addEventListener("click", async () => {
    await loadDocuments();
    showToast("Document list refreshed.");
  });
  $("documents-list").addEventListener("click", handleDocumentCardClick);
  $("sandbox-documents-list").addEventListener("click", handleDocumentCardClick);

  $("load-sample-doc-btn").addEventListener("click", () => {
    lastUploadedFilename = SANDBOX_SAMPLE_DOC.filename;
    $("ingest-title").value = SANDBOX_SAMPLE_DOC.title;
    $("ingest-content").value = SANDBOX_SAMPLE_DOC.content;
    $("uploaded-file-status").textContent = `Loaded the sample “${SANDBOX_SAMPLE_DOC.filename}”. Press “Index document” to add it.`;
  });

  $("ask-sandbox-btn").addEventListener("click", () => {
    $("ask-scope-mode").value = "mine";
    switchToTab("tab-playground");
    setTimeout(() => $("question-input").focus(), 0);
  });

  $("doc-search-input").addEventListener("input", renderDocumentsList);

  const dropzone = $("file-dropzone");
  ["dragenter", "dragover"].forEach((t) => dropzone.addEventListener(t, () => dropzone.classList.add("is-over")));
  ["dragleave", "drop"].forEach((t) => dropzone.addEventListener(t, () => dropzone.classList.remove("is-over")));

  $("file-upload-input").addEventListener("change", (e) => {
    const file = e.target.files && e.target.files[0];
    if (!file) return;
    lastUploadedFilename = file.name;
    const reader = new FileReader();
    reader.onload = () => {
      const baseName = file.name.replace(/\.[^.]+$/, "");
      const cleanSlug = "doc_" + baseName.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "");
      if (!$("ingest-id").value.trim()) $("ingest-id").value = cleanSlug;
      if (!$("ingest-source").value.trim()) $("ingest-source").value = `upload/${file.name}`;
      $("ingest-content").value = String(reader.result || "");
      $("uploaded-file-status").textContent = `Loaded “${file.name}” (${fmtInt.format(file.size)} bytes). Press “Index document” to add it.`;
    };
    reader.onerror = () => {
      $("uploaded-file-status").textContent = `Couldn’t read “${file.name}”. Try another .md or .txt file.`;
    };
    reader.readAsText(file);
  });

  $("ingest-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = $("ingest-submit-btn");
    const feedback = $("ingest-feedback");
    const progBox = $("ingest-progress-box");
    const progFill = $("ingest-progress-fill");
    const progLabel = $("ingest-progress-label");
    const content = $("ingest-content").value;
    if (!content.trim()) {
      feedback.className = "ingest-feedback is-error";
      feedback.textContent = "Add some content first: choose a file, paste text, or load the sample.";
      feedback.hidden = false;
      $("ingest-content").focus();
      return;
    }

    btn.disabled = true;
    btn.textContent = "Indexing…";
    feedback.hidden = true;
    progBox.hidden = false;
    progFill.style.setProperty("--p", "0.35");
    progLabel.textContent = "Splitting into passages and computing embeddings…";

    const rawId = $("ingest-id").value.trim();
    const rawTitle = $("ingest-title").value.trim();
    const rawSource = $("ingest-source").value.trim();
    const doc = {
      id: rawId,
      document_id: rawId,
      title: rawTitle,
      source: rawSource,
      content,
      metadata: { ingested_via: "web_ui", filename: lastUploadedFilename || rawSource || "uploaded.md" },
    };

    try {
      setTimeout(() => { progFill.style.setProperty("--p", "0.75"); progLabel.textContent = "Adding to the search index…"; }, 120);
      const res = await fetch("/api/v1/ingest", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ documents: [doc] }),
      });
      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `HTTP ${res.status}`);
      }
      const data = await res.json();
      progFill.style.setProperty("--p", "1");
      progLabel.textContent = `Indexed ${data.chunks_created} passages.`;
      feedback.className = "ingest-feedback is-success";
      feedback.textContent = `Indexed ${data.documents_ingested} document as ${data.chunks_created} passages: ${data.document_ids.join(", ")}`;
      if (Number(data.keyword_only_chunks) > 0) {
        feedback.textContent += `. Keyword search only for ${data.keyword_only_chunks} of them: they couldn’t be turned into vectors just now.`;
      }
      feedback.hidden = false;
      showToast(`Indexed the document (${data.chunks_created} passages).`, "success");

      $("sandbox-post-ingest").hidden = false;
      const sugBox = $("sandbox-suggestions-box");
      const sugs = Array.isArray(data.suggested_questions) ? data.suggested_questions : [];
      sugBox.innerHTML = sugs.map((q) => `<button type="button" class="btn btn--ghost sandbox-sug-btn" data-question="${escapeHtml(q)}">${escapeHtml(q)}</button>`).join("");
      sugBox.hidden = sugs.length === 0;
      sugBox.querySelectorAll(".sandbox-sug-btn").forEach((sBtn) => {
        sBtn.addEventListener("click", () => {
          $("ask-scope-mode").value = "mine";
          $("question-input").value = sBtn.dataset.question || "";
          switchToTab("tab-playground");
          runAskQuery();
        });
      });
      await loadDocuments();
      await fetchHealth();
    } catch (err) {
      feedback.className = "ingest-feedback is-error";
      feedback.textContent = `Couldn’t index the document: ${err.message}. ${/401|403/.test(err.message) ? "Sign in as admin, or check the sandbox limits." : "Check the limits above and try again."}`;
      feedback.hidden = false;
      showToast(`Upload failed: ${err.message}`, "error");
    } finally {
      setTimeout(() => { progBox.hidden = true; progFill.style.setProperty("--p", "0"); }, 600);
      btn.disabled = false;
      btn.textContent = "Index document";
    }
  });
}

async function loadDocuments() {
  const loadingEl = $("docs-loading");
  const errorEl = $("docs-error");
  try {
    loadingEl.hidden = false;
    errorEl.hidden = true;
    const res = await fetch("/api/v1/documents");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    indexedDocuments = await res.json();
    updateCorpusSummaryLine();
    renderDocumentsList();
    renderDocScopeMenu();
    populateQuestionBankDocFilters();
  } catch (err) {
    errorEl.innerHTML = `<div class="notice__row"><span class="notice__title">Couldn’t load the documents (${escapeHtml(err.message)}).</span><button type="button" class="btn btn--ghost" data-retry>Try again</button></div>`;
    errorEl.querySelector("[data-retry]").addEventListener("click", loadDocuments);
    errorEl.hidden = false;
    $("corpus-summary-line").textContent = "Document list unavailable.";
  } finally {
    loadingEl.hidden = true;
  }
}

function updateCorpusSummaryLine() {
  const totalDocs = indexedDocuments.length;
  const totalChunks = indexedDocuments.reduce((acc, d) => acc + Number(d.chunk_count || 0), 0);
  $("corpus-summary-line").textContent = `${totalDocs} document${totalDocs === 1 ? "" : "s"}, ${totalChunks} passages indexed`;
}

function isReadOnlyVisitor() {
  return Boolean(window.__demoMode && !window.__isAdmin);
}

function updateAdminUI() {
  const readOnly = isReadOnlyVisitor();
  show($("sandbox-privacy-note"), readOnly);
  show($("ingest-id-label"), !readOnly);
  show($("ingest-source-label"), !readOnly);
  show($("admin-login-link"), Boolean(window.__demoMode && !window.__isAdmin));
  show($("admin-badge"), Boolean(window.__isAdmin));
  show($("admin-logout-btn"), Boolean(window.__isAdmin));
  show($("prompt-drawer"), !readOnly);
  show($("qb-demo-badge"), readOnly);
  $("qb-approve-visible-btn").disabled = readOnly;
  $("qb-add-toggle-btn").disabled = readOnly;
  renderDocumentsList();
}

function _renderDocCardsHtml(docs, { readOnly, isSandboxSection }) {
  return docs
    .map((d) => {
      const showSource = !readOnly && Boolean(d.source);
      const canGenerate = !readOnly && !isSandboxSection;
      const canDelete = !readOnly || isSandboxSection;
      const attrs = `data-doc-id="${escapeHtml(d.id)}" data-doc-title="${escapeHtml(d.title)}"`;
      return `<li class="doc" data-doc-id="${escapeHtml(d.id)}">
        <div class="doc__info">
          <h3 class="doc__title">${escapeHtml(d.title)}</h3>
          <p class="doc__meta"><code>${escapeHtml(d.id)}</code><span>${d.chunk_count} passages</span>${showSource ? `<span>Source <code>${escapeHtml(d.source)}</code></span>` : ""}</p>
        </div>
        <div class="doc__actions">
          <button type="button" class="btn btn--ghost" data-action="view-chunks" ${attrs}>View passages</button>
          ${canGenerate ? `<button type="button" class="btn btn--ghost doc-generate-btn" data-action="gen-questions" ${attrs} data-gen-doc-id="${escapeHtml(d.id)}">Generate questions</button>` : ""}
          ${canDelete ? `<button type="button" class="btn btn--ghost doc-delete-btn" data-action="delete-doc" ${attrs} aria-label="Delete ${escapeHtml(d.title)}">Delete</button>` : ""}
        </div>
        <p class="doc__status" id="doc-gen-status-${escapeHtml(d.id)}" role="status" hidden></p>
      </li>`;
    })
    .join("");
}

function renderDocumentsList() {
  const sampleContainer = $("documents-list");
  const sandboxContainer = $("sandbox-documents-list");
  const sandboxSection = $("sandbox-docs-section");
  if (!sampleContainer) return;
  const readOnly = isReadOnlyVisitor();
  const query = ($("doc-search-input")?.value || "").trim().toLowerCase();
  const filtered = indexedDocuments.filter((d) => {
    if (!query) return true;
    const hay = readOnly ? `${d.title} ${d.id}`.toLowerCase() : `${d.title} ${d.id} ${d.source || ""}`.toLowerCase();
    return hay.includes(query);
  });
  const sandboxDocs = filtered.filter((d) => Boolean(d.is_sandbox));
  const sampleDocs = filtered.filter((d) => !d.is_sandbox);

  sandboxSection.hidden = !readOnly && sandboxDocs.length === 0;
  sandboxContainer.innerHTML = sandboxDocs.length
    ? _renderDocCardsHtml(sandboxDocs, { readOnly, isSandboxSection: true })
    : `<li class="empty"><p class="empty__text">No private documents yet. Upload a <code>.md</code> or <code>.txt</code> file, or load the sample.</p></li>`;
  sampleContainer.innerHTML = sampleDocs.length
    ? _renderDocCardsHtml(sampleDocs, { readOnly, isSandboxSection: false })
    : `<li class="empty"><p class="empty__text">${query ? `No documents match “${escapeHtml(query)}”. Try a shorter search.` : "The sample library is empty."}</p></li>`;
}

/* =====================================================================
   DIALOGS & TOASTS
   ===================================================================== */
const dialogReturnFocus = new Map();

function openDialog(dialog, opener) {
  if (!dialog) return;
  dialogReturnFocus.set(dialog, opener || document.activeElement);
  if (!dialog.open) dialog.showModal();
}

function closeDialog(dialog) {
  if (dialog?.open) dialog.close();
}

function initModals() {
  document.querySelectorAll("dialog.dialog").forEach((dialog) => {
    dialog.addEventListener("close", () => {
      const back = dialogReturnFocus.get(dialog);
      if (back && document.contains(back)) back.focus();
      dialogReturnFocus.delete(dialog);
      if (dialog.id === "delete-confirm-modal") pendingDeleteDocId = null;
      if (dialog.id === "admin-login-modal") {
        $("admin-token-input").value = "";
        $("admin-login-error").hidden = true;
      }
    });
    // Click on the backdrop closes it.
    dialog.addEventListener("click", (e) => {
      if (e.target === dialog) closeDialog(dialog);
    });
  });

  const chunksModal = $("doc-chunks-modal");
  $("close-chunks-modal-btn").addEventListener("click", () => closeDialog(chunksModal));

  const delModal = $("delete-confirm-modal");
  const confirmDelBtn = $("confirm-delete-btn");
  $("cancel-delete-btn").addEventListener("click", () => closeDialog(delModal));
  confirmDelBtn.addEventListener("click", async () => {
    if (!pendingDeleteDocId) return;
    const docId = pendingDeleteDocId;
    confirmDelBtn.disabled = true;
    confirmDelBtn.textContent = "Deleting…";
    try {
      const res = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}`, { method: "DELETE" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      dialogReturnFocus.set(delModal, $("doc-search-input"));
      closeDialog(delModal);
      showToast(`Deleted “${docId}”.`, "success");
      await loadDocuments();
      await fetchHealth();
    } catch (err) {
      showToast(`Couldn’t delete the document: ${err.message}`, "error");
    } finally {
      pendingDeleteDocId = null;
      confirmDelBtn.disabled = false;
      confirmDelBtn.textContent = "Delete document";
    }
  });

  const adminModal = $("admin-login-modal");
  const adminTokenInput = $("admin-token-input");
  const adminErrorEl = $("admin-login-error");
  $("admin-login-link").addEventListener("click", (e) => {
    adminErrorEl.hidden = true;
    openDialog(adminModal, e.currentTarget);
    adminTokenInput.focus();
  });
  $("close-admin-modal-btn").addEventListener("click", () => closeDialog(adminModal));
  $("cancel-admin-btn").addEventListener("click", () => closeDialog(adminModal));

  $("admin-login-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const token = adminTokenInput.value.trim();
    if (!token) {
      adminErrorEl.textContent = "Enter the admin token.";
      adminErrorEl.hidden = false;
      adminTokenInput.focus();
      return;
    }
    const submitBtn = $("submit-admin-btn");
    submitBtn.disabled = true;
    submitBtn.textContent = "Signing in…";
    try {
      const res = await fetch("/api/v1/admin/login", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ token }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      closeDialog(adminModal);
      showToast("Signed in as admin.", "success");
      await Promise.all([fetchHealth(), loadDocuments(), loadQuestionBank()]);
    } catch (err) {
      adminErrorEl.textContent = `Sign-in failed: ${err.message}. Check the token and try again.`;
      adminErrorEl.hidden = false;
      adminTokenInput.focus();
    } finally {
      submitBtn.disabled = false;
      submitBtn.textContent = "Sign in";
    }
  });

  $("admin-logout-btn").addEventListener("click", async () => {
    try {
      await fetch("/api/v1/admin/logout", { method: "POST" });
      showToast("Signed out of the admin session.", "success");
      await Promise.all([fetchHealth(), loadDocuments(), loadQuestionBank()]);
    } catch (err) {
      showToast(`Sign-out failed: ${err.message}`, "error");
    }
  });
}

window.openDocumentChunksModal = async function (docId, docTitle, opener) {
  const modal = $("doc-chunks-modal");
  const subEl = $("doc-chunks-modal-sub");
  const bodyEl = $("doc-chunks-modal-body");
  $("doc-chunks-modal-title").textContent = docTitle || docId;
  subEl.textContent = docId;
  bodyEl.innerHTML = `<div class="skeleton"><span class="skeleton__block"></span><span class="skeleton__block"></span></div>`;
  openDialog(modal, opener);
  try {
    const res = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}/chunks`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const chunks = await res.json();
    subEl.textContent = `${docId} · ${chunks.length} passages`;
    if (chunks.length === 0) {
      bodyEl.innerHTML = `<p class="rail-empty">This document has no indexed passages.</p>`;
      return;
    }
    bodyEl.innerHTML = chunks
      .map((c, i) => `<article class="passage">
          <div class="passage__head"><span class="passage__num" aria-hidden="true">${i + 1}</span><h3 class="passage__title">${escapeHtml(c.heading ? c.heading.split(">").pop().trim() : `Passage ${i + 1}`)}</h3></div>
          <div class="passage__body markdown-body">${renderSafeMarkdown(c.content)}</div>
          <div class="passage__meta"><span>${escapeHtml(c.chunk_id)}</span><span>${c.token_count || 0} tokens</span></div>
        </article>`)
      .join("");
  } catch (err) {
    bodyEl.innerHTML = `<div class="notice notice--danger">Couldn’t load the passages: ${escapeHtml(err.message)}. Close this and try again.</div>`;
  }
};

window.promptDeleteDocument = function (docId, docTitle, opener) {
  pendingDeleteDocId = docId;
  $("delete-modal-desc").innerHTML = `<strong>${escapeHtml(docTitle)}</strong> (<code>${escapeHtml(docId)}</code>) and all of its indexed passages will be removed. This can’t be undone.`;
  openDialog($("delete-confirm-modal"), opener);
  $("cancel-delete-btn").focus();
};

function showToast(message, type = "success") {
  const container = $("toast-container");
  if (!container) return;
  const toast = document.createElement("div");
  toast.className = `toast-item ${type === "error" ? "is-error" : "is-success"}`;
  toast.setAttribute("role", type === "error" ? "alert" : "status");
  toast.textContent = message;
  container.appendChild(toast);
  setTimeout(() => {
    toast.classList.add("toast-exit");
    setTimeout(() => toast.remove(), 260);
  }, type === "error" ? 5200 : 3200);
}

/* =====================================================================
   QUESTION BANK & GENERATION JOBS
   ===================================================================== */
window.__demoMode = false;
window.__isAdmin = false;
let qbQuestions = [];
let qbActiveId = null;

window.startDocQuestionGeneration = async function (docId, btnEl) {
  if (isReadOnlyVisitor()) {
    showToast("Question generation is turned off in demo mode.", "error");
    return;
  }
  const statusEl = $(`doc-gen-status-${docId}`);
  if (btnEl) btnEl.disabled = true;
  if (statusEl) { statusEl.hidden = false; statusEl.textContent = "Starting generation…"; }
  try {
    const res = await fetch("/api/v1/eval/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ doc_id: docId, per_chunk: 2, include_unanswerable: true }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${res.status}`);
    }
    const job = await res.json();
    const poll = async () => {
      const stRes = await fetch(`/api/v1/eval/generate/status?job_id=${encodeURIComponent(job.job_id)}`);
      if (!stRes.ok) return;
      const st = await stRes.json();
      if (statusEl) statusEl.textContent = st.message || "Generating…";
      if (st.status === "running") {
        setTimeout(poll, 900);
      } else {
        if (btnEl) btnEl.disabled = false;
        if (st.status === "completed") showToast(`Generated questions for ${docId}: ${st.message}`, "success");
        else {
          if (statusEl) statusEl.textContent = `Generation failed: ${st.error || st.message || "unknown error"}`;
          showToast(`Generation failed: ${st.error || "error"}`, "error");
        }
        await loadQuestionBank();
      }
    };
    setTimeout(poll, 500);
  } catch (err) {
    if (btnEl) btnEl.disabled = false;
    if (statusEl) statusEl.textContent = `Couldn’t start generation: ${err.message}`;
    showToast(`Generation failed: ${err.message}`, "error");
  }
};

function switchEvaluateSubtab(view) {
  const isBank = view === "bank";
  $("eval-benchmark-view").hidden = isBank;
  $("eval-question-bank-view").hidden = !isBank;
  [["eval-subtab-benchmark", !isBank], ["eval-subtab-bank", isBank]].forEach(([id, sel]) => {
    const b = $(id);
    b.setAttribute("aria-selected", String(sel));
    b.tabIndex = sel ? 0 : -1;
  });
  if (isBank) loadQuestionBank();
}

window.openQuestionBankRow = async function (qid) {
  switchEvaluateSubtab("bank");
  await loadQuestionBank();
  const q = qbQuestions.find((x) => x.id === qid);
  if (q) openQuestionPreview(q);
  else showToast(`Question ${qid} isn’t in the bank.`, "error");
};
const openQuestionBankRow = window.openQuestionBankRow;

async function loadQuestionBank() {
  try {
    const res = await fetch("/api/v1/eval/questions");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    qbQuestions = data.questions || [];
    window.__demoMode = Boolean(data.demo_mode);
    const readOnly = isReadOnlyVisitor();
    show($("qb-demo-badge"), readOnly);
    $("qb-approve-visible-btn").disabled = readOnly;
    $("qb-add-toggle-btn").disabled = readOnly;
    const c = data.counts || {};
    $("qb-draft-pill").textContent = String(c.draft || 0);
    $("qb-draft-pill").title = `${c.draft || 0} drafts`;
    $("qb-counts-bar").textContent =
      `${c.total || 0} questions: ${c.golden || 0} golden, ${c.synthetic || 0} synthetic. ${c.approved || 0} approved, ${c.draft || 0} drafts, ${c.rejected || 0} rejected` +
      (c.needs_review ? `, ${c.needs_review} need review.` : ".");
    populateQuestionBankDocFilters();
    renderQuestionBank();
  } catch (err) {
    $("qb-counts-bar").textContent = `Couldn’t load the question bank (${err.message}). Reload the page to try again.`;
  }
}

function populateQuestionBankDocFilters() {
  const docIds = Array.from(new Set([...indexedDocuments.map((d) => d.id), ...qbQuestions.map((q) => q.doc_id).filter(Boolean)])).sort();
  const fill = (id, withAll) => {
    const sel = $(id);
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = (withAll ? `<option value="all">All documents</option>` : "") + docIds.map((d) => `<option value="${escapeHtml(d)}">${escapeHtml(d)}</option>`).join("");
    if (prev && (prev === "all" || docIds.includes(prev))) sel.value = prev;
  };
  fill("eval-question-doc-select", false);
  fill("qb-filter-doc", true);
  const before = $("qb-new-doc").value;
  fill("qb-new-doc", false);
  if ($("qb-new-doc").value && $("qb-new-doc").value !== before && !$("qb-add-form").hidden) loadChunksIntoSelect($("qb-new-doc").value, "qb-new-chunks", []);
}

function getFilteredQuestionBank() {
  const fDoc = $("qb-filter-doc")?.value || "all";
  const fType = $("qb-filter-type")?.value || "all";
  const fSrc = $("qb-filter-source")?.value || "all";
  const fStatus = $("qb-filter-status")?.value || "all";
  return qbQuestions.filter((q) => {
    if (fDoc !== "all" && q.doc_id !== fDoc) return false;
    if (fType !== "all" && q.type !== fType) return false;
    if (fSrc !== "all" && q.source !== fSrc) return false;
    if (fStatus === "needs_review" && !q.needs_review) return false;
    if (fStatus !== "all" && fStatus !== "needs_review" && q.status !== fStatus) return false;
    return true;
  });
}

function renderQuestionBank() {
  const tbody = $("qb-tbody");
  const rows = getFilteredQuestionBank();
  if (!rows.length) {
    tbody.innerHTML = `<tr><td colspan="6" class="empty-row">No questions match these filters. Set them back to “All” to see everything.</td></tr>`;
    return;
  }
  const ro = isReadOnlyVisitor() ? "disabled" : "";
  tbody.innerHTML = rows
    .map((q) => {
      const statusLabel = q.document_missing ? "document missing" : q.needs_review ? "needs review" : q.status;
      const id = escapeHtml(q.id);
      return `<tr data-qb-id="${id}">
        <td data-label="Question">${escapeHtml(q.question)}</td>
        <td data-label="Type"><span class="tag">${escapeHtml(q.type || "single_chunk")}</span></td>
        <td data-label="Document"><code>${escapeHtml(q.doc_id || "—")}</code></td>
        <td data-label="Source"><span class="tag ${q.source === "golden" ? "tag--golden" : ""}">${escapeHtml(q.source)}</span></td>
        <td data-label="Status"><span class="tag tag--${escapeHtml(q.needs_review ? "needs_review" : q.status)}">${escapeHtml(statusLabel)}</span></td>
        <td><div class="cell-actions">
          <button type="button" class="btn btn--ghost" data-qb-action="preview" data-qid="${id}">Edit</button>
          <button type="button" class="btn btn--ghost" ${ro} data-qb-action="approved" data-qid="${id}">Approve</button>
          <button type="button" class="btn btn--ghost" ${ro} data-qb-action="rejected" data-qid="${id}">Reject</button>
        </div></td>
      </tr>`;
    })
    .join("");
}

async function loadChunksIntoSelect(docId, selectId, selectedIds) {
  const sel = $(selectId);
  if (!sel || !docId) return;
  try {
    const res = await fetch(`/api/v1/documents/${encodeURIComponent(docId)}/chunks`);
    if (!res.ok) return;
    const chunks = await res.json();
    const selSet = new Set(selectedIds || []);
    sel.innerHTML = chunks.map((c) => `<option value="${escapeHtml(c.chunk_id)}" ${selSet.has(c.chunk_id) ? "selected" : ""}>${escapeHtml(c.chunk_id)} — ${escapeHtml(c.heading || "")}</option>`).join("");
  } catch (_) {}
}

window.openQuestionPreviewById = function (qid) {
  const q = qbQuestions.find((x) => x.id === qid);
  if (q) openQuestionPreview(q);
};

async function openQuestionPreview(q) {
  qbActiveId = q.id;
  const panel = $("qb-preview-panel");
  panel.hidden = false;
  const idEl = $("qb-preview-id");
  idEl.textContent = `${q.id} · ${q.source} · ${q.status}`;
  $("qb-edit-question").value = q.question || "";
  $("qb-edit-answer").value = q.expected_answer || "";
  $("qb-edit-facts").value = (q.key_facts || []).join(", ");
  idEl.focus();

  const goldEl = $("qb-preview-gold-chunks");
  const refs = q.gold_refs || [];
  if (!refs.length) {
    goldEl.innerHTML = `<p class="rail-empty">No gold passages: this question has no answer in the documents.</p>`;
  } else {
    goldEl.innerHTML = `<div class="skeleton"><span class="skeleton__block"></span></div>`;
    const chunkContents = {};
    if (q.doc_id) {
      try {
        const r = await fetch(`/api/v1/documents/${encodeURIComponent(q.doc_id)}/chunks`);
        if (r.ok) (await r.json()).forEach((c) => { chunkContents[c.chunk_id] = c.content; });
      } catch (_) {}
    }
    goldEl.innerHTML = refs
      .map((r) => `<article class="passage passage--used">
          <h3 class="passage__title">${escapeHtml(r.heading_path || "Gold passage")}</h3>
          <div class="passage__body markdown-body">${renderSafeMarkdown(chunkContents[r.chunk_id] || r.quote_snippet || "")}</div>
          <div class="passage__meta"><span>${escapeHtml(r.chunk_id || "")}</span></div>
        </article>`)
      .join("");
  }
  if (q.doc_id) await loadChunksIntoSelect(q.doc_id, "qb-edit-chunks", q.expected_chunk_ids || []);
}

window.setQuestionStatus = async function (qid, status) {
  if (isReadOnlyVisitor()) return;
  const res = await fetch(`/api/v1/eval/questions/${encodeURIComponent(qid)}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ status }),
  });
  if (res.ok) {
    showToast(`Marked ${qid} as ${status}.`);
    await loadQuestionBank();
  } else {
    showToast(`Couldn’t update ${qid} (HTTP ${res.status}).`, "error");
  }
};
const setQuestionStatus = window.setQuestionStatus;

function initQuestionBank() {
  const tabs = [$("eval-subtab-benchmark"), $("eval-subtab-bank")];
  tabs.forEach((t) => t.addEventListener("click", () => switchEvaluateSubtab(t.dataset.evalView)));
  tabs.forEach((t, i) =>
    t.addEventListener("keydown", (e) => {
      if (e.key !== "ArrowRight" && e.key !== "ArrowLeft" && e.key !== "Home" && e.key !== "End") return;
      e.preventDefault();
      const next = e.key === "Home" ? 0 : e.key === "End" ? tabs.length - 1 : (i + (e.key === "ArrowRight" ? 1 : -1) + tabs.length) % tabs.length;
      tabs[next].focus();
      switchEvaluateSubtab(tabs[next].dataset.evalView);
    })
  );

  const qSetSel = $("eval-question-set-select");
  qSetSel.addEventListener("change", () => { $("eval-question-doc-field").hidden = qSetSel.value !== "one_document"; });

  ["qb-filter-doc", "qb-filter-type", "qb-filter-source", "qb-filter-status"].forEach((id) => $(id).addEventListener("change", renderQuestionBank));

  $("qb-tbody").addEventListener("click", (e) => {
    const btn = e.target.closest("button[data-qb-action]");
    if (!btn) return;
    const qid = btn.dataset.qid;
    if (btn.dataset.qbAction === "preview") window.openQuestionPreviewById(qid);
    else setQuestionStatus(qid, btn.dataset.qbAction);
  });

  $("qb-preview-close").addEventListener("click", () => {
    $("qb-preview-panel").hidden = true;
    const row = qbActiveId && document.querySelector(`#qb-tbody tr[data-qb-id="${CSS.escape(qbActiveId)}"] button[data-qb-action="preview"]`);
    row?.focus();
  });

  $("qb-approve-visible-btn").addEventListener("click", async () => {
    if (isReadOnlyVisitor()) return;
    const ids = getFilteredQuestionBank().filter((q) => q.status !== "approved").map((q) => q.id);
    if (!ids.length) {
      showToast("Every question shown is already approved.");
      return;
    }
    const res = await fetch("/api/v1/eval/questions/bulk", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ids, status: "approved" }),
    });
    if (res.ok) {
      showToast(`Approved ${ids.length} questions.`);
      await loadQuestionBank();
    } else {
      showToast(`Couldn’t approve them (HTTP ${res.status}).`, "error");
    }
  });

  const addForm = $("qb-add-form");
  const addBtn = $("qb-add-toggle-btn");
  addBtn.addEventListener("click", () => {
    addForm.hidden = !addForm.hidden;
    addBtn.setAttribute("aria-expanded", String(!addForm.hidden));
    if (!addForm.hidden) {
      if ($("qb-new-doc").value) loadChunksIntoSelect($("qb-new-doc").value, "qb-new-chunks", []);
      $("qb-new-question").focus();
    }
  });
  $("qb-add-cancel-btn").addEventListener("click", () => {
    addForm.hidden = true;
    addBtn.setAttribute("aria-expanded", "false");
    addBtn.focus();
  });
  $("qb-new-doc").addEventListener("change", (e) => loadChunksIntoSelect(e.target.value, "qb-new-chunks", []));

  addForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    if (isReadOnlyVisitor()) return;
    const q = $("qb-new-question").value.trim();
    if (!q.endsWith("?")) {
      showToast("End the question with a question mark.", "error");
      $("qb-new-question").focus();
      return;
    }
    const expected_chunk_ids = Array.from($("qb-new-chunks").selectedOptions || []).map((o) => o.value);
    const key_facts = $("qb-new-facts").value.split(",").map((s) => s.trim()).filter(Boolean);
    const res = await fetch("/api/v1/eval/questions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: q, type: $("qb-new-type").value, doc_id: $("qb-new-doc").value, expected_chunk_ids, expected_answer: $("qb-new-answer").value.trim(), key_facts, status: "approved" }),
    });
    if (res.ok) {
      addForm.hidden = true;
      addBtn.setAttribute("aria-expanded", "false");
      $("qb-new-question").value = "";
      showToast("Added the question to the bank.");
      await loadQuestionBank();
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(`Couldn’t add the question: ${err.detail || `HTTP ${res.status}`}`, "error");
    }
  });

  $("qb-edit-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    if (!qbActiveId || isReadOnlyVisitor()) return;
    const key_facts = $("qb-edit-facts").value.split(",").map((s) => s.trim()).filter(Boolean);
    const expected_chunk_ids = Array.from($("qb-edit-chunks").selectedOptions || []).map((o) => o.value);
    const res = await fetch(`/api/v1/eval/questions/${encodeURIComponent(qbActiveId)}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: $("qb-edit-question").value.trim(), expected_answer: $("qb-edit-answer").value.trim(), key_facts, expected_chunk_ids }),
    });
    if (res.ok) {
      showToast("Saved the changes.");
      await loadQuestionBank();
    } else {
      const err = await res.json().catch(() => ({}));
      showToast(`Couldn’t save: ${err.detail || `HTTP ${res.status}`}`, "error");
    }
  });

  $("qb-edit-approve").addEventListener("click", () => qbActiveId && setQuestionStatus(qbActiveId, "approved"));
  $("qb-edit-reject").addEventListener("click", () => qbActiveId && setQuestionStatus(qbActiveId, "rejected"));
}
