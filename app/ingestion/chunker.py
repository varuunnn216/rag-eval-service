from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class ChunkData:
    """Represents a deterministic, structure-aware document chunk ready for indexing."""

    id: str
    document_id: str
    chunk_index: int
    heading: str
    content: str
    token_count: int
    char_start: int
    char_end: int
    metadata: Dict[str, Any] = field(default_factory=dict)


_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_ATX_CLOSING_RE = re.compile(r"(?:^|\s+)#+$")
_WORD_RE = re.compile(r"\S+")
_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})", re.MULTILINE)
_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*(?::?-{2,}:?\s*\|?)?$")


def _is_pipe_row(line: str) -> bool:
    s = line.strip()
    return s.startswith("|") and "|" in s[1:]


def _is_markdown_table(text: str) -> bool:
    lines = [ln for ln in text.strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return False
    return _is_pipe_row(lines[0]) and bool(_TABLE_SEP_RE.match(lines[1]))


_UNESCAPED_PIPE_RE = re.compile(r"(?<!\\)\|")


def _parse_pipe_cells(line: str) -> List[str]:
    """
    Split a Markdown table row into cells. An escaped pipe (``\\|``) is part of
    the cell text, as in GitHub-flavoured Markdown, not a column separator.
    """
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith("\\|"):
        s = s[:-1]
    return [c.strip().replace("\\|", "|") for c in _UNESCAPED_PIPE_RE.split(s)]


def linearize_tables(text: str) -> str:
    """
    Convert Markdown tables into natural-language sentences per row for embedding,
    reranking, and LLM comprehension. Handles ragged rows / missing cells safely.
    Original table text is preserved separately for UI display.
    """
    if not text or "|" not in text:
        return text

    lines = text.splitlines()
    out_lines: List[str] = []
    i = 0
    while i < len(lines):
        if (
            i + 1 < len(lines)
            and _is_pipe_row(lines[i])
            and _TABLE_SEP_RE.match(lines[i + 1])
        ):
            headers = _parse_pipe_cells(lines[i])
            clean_headers = [h for h in headers if h]
            i += 2
            row_sentences: List[str] = []
            if clean_headers:
                row_sentences.append(f"Columns: {', '.join(clean_headers)}.")
            while i < len(lines) and _is_pipe_row(lines[i]):
                if not _TABLE_SEP_RE.match(lines[i]):
                    cells = _parse_pipe_cells(lines[i])
                    parts: List[str] = []
                    for col_idx, cell in enumerate(cells):
                        if not cell:
                            continue
                        if col_idx < len(headers) and headers[col_idx]:
                            parts.append(f"{headers[col_idx]}: {cell}")
                        else:
                            parts.append(cell)
                    if parts:
                        row_sentences.append(". ".join(parts) + ".")
                i += 1
            if row_sentences:
                out_lines.extend(row_sentences)
            continue

        out_lines.append(lines[i])
        i += 1

    return "\n".join(out_lines)


def format_contextual_chunk_text(
    document_title: str,
    heading: str,
    content: str,
    linearize: bool = True,
) -> str:
    """
    Build contextual chunk text:
        "<doc title> > <heading path>\\n<chunk text>"
    Avoids duplicating `document_title` when the first breadcrumb segment of
    `heading` is the title itself. A heading that merely begins with the same
    letters ("Guidelines" under title "Guide") still gets the title prefix.
    """
    title = (document_title or "").strip()
    hd = (heading or "").strip()
    if title and hd:
        first_segment = hd.split(" > ", 1)[0].strip()
        if first_segment.lower() == title.lower():
            header = hd
        else:
            header = f"{title} > {hd}"
    else:
        header = title or hd

    body = linearize_tables(content) if linearize else (content or "")
    if header:
        return f"{header}\n{body}" if body else header
    return body


def estimate_token_count(text: str) -> int:
    """Estimate token count from whitespace/punctuation tokens (~1.3 tokens per word)."""
    words = _WORD_RE.findall(text)
    if not words:
        return 0
    return max(1, int(round(len(words) * 1.3)))


def _fenced_code_spans(content: str) -> List[Tuple[int, int]]:
    """Return (start, end) character spans of fenced code blocks (``` or ~~~)."""
    spans: List[Tuple[int, int]] = []
    open_start: Optional[int] = None
    open_fence = ""
    for m in _FENCE_RE.finditer(content):
        fence = m.group(1)
        if open_start is None:
            open_start, open_fence = m.start(), fence
        elif fence[0] == open_fence[0] and len(fence) >= len(open_fence):
            spans.append((open_start, m.end()))
            open_start = None
    if open_start is not None:
        # Unclosed fence runs to the end of the document (CommonMark behaviour).
        spans.append((open_start, len(content)))
    return spans


def strip_atx_closing_sequence(heading_text: str) -> str:
    """Drop an optional ATX closing sequence, so ``# Title #`` yields ``Title``.

    Per CommonMark the trailing ``#`` run only counts as a closing sequence when it
    is preceded by whitespace (or is the whole heading); ``# C#`` keeps its ``#``.
    """
    return _ATX_CLOSING_RE.sub("", heading_text.strip()).strip()


def _split_into_sections(content: str) -> List[Tuple[str, str, int, int]]:
    """Split markdown text into (heading_hierarchy, section_body, char_start, char_end).

    Lines starting with ``#`` inside fenced code blocks (e.g. shell comments) are not
    treated as headings.
    """
    fences = _fenced_code_spans(content)
    matches = [
        m for m in _HEADING_RE.finditer(content)
        if not any(start <= m.start() < end for start, end in fences)
    ]
    if not matches:
        stripped = content.strip()
        if not stripped:
            return []
        return [("", stripped, 0, len(content))]

    sections: List[Tuple[str, str, int, int]] = []
    heading_stack: Dict[int, str] = {}

    # Capture any preamble before the first heading
    first_start = matches[0].start()
    if first_start > 0:
        preamble = content[:first_start].strip()
        if preamble:
            sections.append(("Introduction", preamble, 0, first_start))

    for i, match in enumerate(matches):
        level = len(match.group(1))
        heading_text = strip_atx_closing_sequence(match.group(2))
        heading_stack[level] = heading_text
        # Clear deeper heading levels
        for deeper in [k for k in heading_stack if k > level]:
            del heading_stack[deeper]

        breadcrumb = " > ".join(heading_stack[k] for k in sorted(heading_stack))
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        body = content[body_start:body_end].strip()
        if body:
            sections.append((breadcrumb, body, match.start(), body_end))

    return sections


def _split_paragraphs_with_spans(text: str, base_offset: int) -> List[Tuple[str, int, int]]:
    """Split section body into paragraphs or sentences with approximate character spans."""
    raw_paras = re.split(r"\n\s*\n", text)
    results: List[Tuple[str, int, int]] = []
    cursor = 0
    for para in raw_paras:
        para_stripped = para.strip()
        if not para_stripped:
            continue
        idx = text.find(para_stripped, cursor)
        if idx == -1:
            idx = cursor
        start = base_offset + idx
        end = start + len(para_stripped)
        cursor = idx + len(para_stripped)
        results.append((para_stripped, start, end))
    return results


def _parent_heading(breadcrumb: str) -> str:
    """Return the parent section breadcrumb (e.g. 'H1 > H2 > H3' -> 'H1 > H2')."""
    parts = [p.strip() for p in breadcrumb.split(">") if p.strip()]
    if len(parts) >= 3:
        return " > ".join(parts[:-1])
    return breadcrumb


def _format_chunk_for_parent_merge(chunk: ChunkData, parent_hd: str) -> str:
    """Prefix subsection leaf title if needed when merging into parent section."""
    parts = [p.strip() for p in chunk.heading.split(">") if p.strip()]
    if len(parts) >= 3 and chunk.heading != parent_hd:
        leaf = parts[-1]
        if not chunk.content.startswith(f"{leaf}:"):
            sep = "\n" if chunk.content.lstrip().startswith("|") else " "
            return f"{leaf}:{sep}{chunk.content}"
    return chunk.content


def _merge_small_chunks_into_parent(
    raw_chunks: List[ChunkData],
    document_id: str,
    max_tokens: int = 350,
    min_chunk_tokens: int = 80,
) -> List[ChunkData]:
    """
    Merge chunks under ~`min_chunk_tokens` (default 80) into their parent section:
    1. When a small subsection (`H1 > H2 > H3+`, `< min_chunk_tokens`) follows its parent
       section (`H1 > H2`) or a sibling subsection sharing the same parent (`H1 > H2`),
       merge them into a single parent-section chunk (`H1 > H2`) up to `max_tokens`.
    2. When a multi-chunk section splits into a trailing chunk `< min_chunk_tokens` with the
       same heading, merge it back into the preceding chunk.
    3. A standalone single subsection with no parent/sibling chunk to merge with keeps its
       full `H1 > H2 > H3` breadcrumb.
    """
    if not raw_chunks or min_chunk_tokens <= 0:
        return raw_chunks

    merged: List[ChunkData] = []
    for chunk in raw_chunks:
        if merged:
            prev = merged[-1]
            prev_parent = _parent_heading(prev.heading)
            curr_parent = _parent_heading(chunk.heading)
            same_exact_heading = prev.heading == chunk.heading and bool(chunk.heading)
            shares_parent_section = (
                bool(curr_parent)
                and prev_parent == curr_parent
                and (len(chunk.heading.split(">")) >= 3 or len(prev.heading.split(">")) >= 3)
            )
            is_small = chunk.token_count < min_chunk_tokens or prev.token_count < min_chunk_tokens

            if (same_exact_heading or shares_parent_section) and is_small:
                target_heading = curr_parent if shares_parent_section else prev.heading
                prev_body = _format_chunk_for_parent_merge(prev, target_heading)
                curr_body = _format_chunk_for_parent_merge(chunk, target_heading)
                combined_text = f"{prev_body}\n\n{curr_body}"
                combined_tokens = estimate_token_count(combined_text)
                if combined_tokens <= max_tokens + min_chunk_tokens:
                    prev.heading = target_heading
                    prev.content = combined_text
                    prev.token_count = combined_tokens
                    prev.char_end = chunk.char_end
                    prev.metadata = {**prev.metadata, "section_heading": target_heading}
                    continue

        merged.append(chunk)

    # Re-number deterministic chunk IDs sequentially
    for idx, c in enumerate(merged):
        c.chunk_index = idx
        c.id = f"{document_id}::chunk_{idx:03d}"

    return merged


def _split_large_table_into_row_chunks(
    table_text: str,
    max_table_tokens: int = 250,
    rows_per_group: int = 4,
) -> List[str]:
    """
    Split large Markdown tables (> 4 data rows and > 220 tokens) into groups of 3-4 rows,
    repeating the header + separator row in each chunk so every chunk stays <= ~250 tokens.
    """
    lines = [ln for ln in table_text.strip().splitlines() if ln.strip()]
    if len(lines) < 3 or not (_is_pipe_row(lines[0]) and _TABLE_SEP_RE.match(lines[1])):
        return [table_text]

    header_block = [lines[0], lines[1]]
    data_rows = [ln for ln in lines[2:] if _is_pipe_row(ln) and not _TABLE_SEP_RE.match(ln)]
    if len(data_rows) <= 4 or estimate_token_count(table_text) <= 220:
        return [table_text]

    groups: List[str] = []
    cur_rows: List[str] = []
    for row in data_rows:
        candidate = "\n".join(header_block + cur_rows + [row])
        if cur_rows and (len(cur_rows) >= rows_per_group or estimate_token_count(candidate) > max_table_tokens):
            groups.append("\n".join(header_block + cur_rows))
            cur_rows = [row]
        else:
            cur_rows.append(row)
    if cur_rows:
        groups.append("\n".join(header_block + cur_rows))
    return groups


def chunk_document(
    document_id: str,
    content: str,
    max_tokens: int = 350,
    overlap_tokens: int = 50,
    base_metadata: Optional[Dict[str, Any]] = None,
    min_chunk_tokens: int = 80,
) -> List[ChunkData]:
    """
    Split a document into deterministic, heading-aware chunks with token windowing,
    overlap, and parent-section merging for small chunks (< ~80 tokens).

    Assigns stable IDs of the form `{document_id}::chunk_{index:03d}` so evaluation datasets
    can reliably reference ground-truth chunks across runs.
    """
    if not content or not content.strip():
        return []

    sections = _split_into_sections(content)
    chunks: List[ChunkData] = []
    chunk_idx = 0

    for heading, body, sec_start, _ in sections:
        paragraphs = _split_paragraphs_with_spans(body, sec_start)
        # Break any oversized single paragraph into sentence units
        units: List[Tuple[str, int, int]] = []
        for para_text, p_start, p_end in paragraphs:
            if _is_markdown_table(para_text):
                table_parts = _split_large_table_into_row_chunks(para_text, max_table_tokens=250, rows_per_group=4)
                for tp in table_parts:
                    units.append((tp, p_start, p_end))
            elif estimate_token_count(para_text) <= max_tokens:
                units.append((para_text, p_start, p_end))
            else:
                sentences = re.split(r"(?<=[.!?])\s+", para_text)
                s_cursor = p_start
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue
                    s_end = min(p_end, s_cursor + len(sent))
                    units.append((sent, s_cursor, s_end))
                    s_cursor = s_end + 1

        current_units: List[Tuple[str, int, int]] = []
        current_tokens = 0

        for unit_text, u_start, u_end in units:
            u_tokens = estimate_token_count(unit_text)
            has_table = any(_is_markdown_table(u[0]) for u in current_units)
            both_tables = has_table and _is_markdown_table(unit_text)
            eff_limit = 250 if has_table else max_tokens
            if current_units and (both_tables or (current_tokens + u_tokens > eff_limit)):
                chunk_text = "\n\n".join(u[0] for u in current_units)
                c_start = current_units[0][1]
                c_end = current_units[-1][2]
                meta = dict(base_metadata or {})
                meta["section_heading"] = heading
                chunks.append(
                    ChunkData(
                        id=f"{document_id}::chunk_{chunk_idx:03d}",
                        document_id=document_id,
                        chunk_index=chunk_idx,
                        heading=heading,
                        content=chunk_text,
                        token_count=estimate_token_count(chunk_text),
                        char_start=c_start,
                        char_end=c_end,
                        metadata=meta,
                    )
                )
                chunk_idx += 1

                # Retain trailing units for overlap
                overlap_units: List[Tuple[str, int, int]] = []
                overlap_count = 0
                for prev_unit in reversed(current_units):
                    prev_tokens = estimate_token_count(prev_unit[0])
                    if overlap_count + prev_tokens <= overlap_tokens:
                        overlap_units.insert(0, prev_unit)
                        overlap_count += prev_tokens
                    else:
                        break
                current_units = overlap_units
                current_tokens = overlap_count

            current_units.append((unit_text, u_start, u_end))
            current_tokens += u_tokens

        if current_units:
            chunk_text = "\n\n".join(u[0] for u in current_units)
            c_start = current_units[0][1]
            c_end = current_units[-1][2]
            meta = dict(base_metadata or {})
            meta["section_heading"] = heading
            chunks.append(
                ChunkData(
                    id=f"{document_id}::chunk_{chunk_idx:03d}",
                    document_id=document_id,
                    chunk_index=chunk_idx,
                    heading=heading,
                    content=chunk_text,
                    token_count=estimate_token_count(chunk_text),
                    char_start=c_start,
                    char_end=c_end,
                    metadata=meta,
                )
            )
            chunk_idx += 1

    eff_min = min_chunk_tokens if max_tokens >= min_chunk_tokens else 0
    return _merge_small_chunks_into_parent(
        chunks,
        document_id=document_id,
        max_tokens=max_tokens,
        min_chunk_tokens=eff_min,
    )
