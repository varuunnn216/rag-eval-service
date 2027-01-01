from __future__ import annotations

import json
import logging
import math
import os
import re
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from app.config import env_flag, get_settings
from app.ingestion.chunker import format_contextual_chunk_text
from app.retry import EVAL_TRIES, call_with_retries
from app.retrieval.query_expansion import get_synonym_stems
from app.schemas import RetrievedChunk

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_STOPWORDS = {
    "a", "already", "an", "and", "are", "as", "at", "be", "by", "can", "do",
    "does", "down", "for", "from", "get", "got", "how", "in", "into", "is",
    "it", "its", "itself", "keep", "keeps", "kept", "my", "of", "off", "on",
    "or", "our", "out", "should", "that", "the", "their", "there", "these",
    "this", "to", "up", "was", "were", "what", "when", "where", "which",
    "who", "why", "with", "would", "you", "your",
}

RERANKER_NAMES = ("cross-encoder", "gemini", "lexical")


class RerankerUnavailableError(RuntimeError):
    """Raised when an explicitly chosen reranker can't be used."""


_cross_encoder_instance: Any = None
_cross_encoder_failed: bool = False


def _get_cross_encoder(model_name: str) -> Optional[Any]:
    """Lazily initialize the sentence-transformers CrossEncoder if available locally."""
    global _cross_encoder_instance, _cross_encoder_failed
    if _cross_encoder_failed:
        return None
    if _cross_encoder_instance is not None:
        return _cross_encoder_instance
    if env_flag("DISABLE_NEURAL_RERANKER"):
        _cross_encoder_failed = True
        return None

    try:
        from sentence_transformers import CrossEncoder

        # RERANKER_DEVICE=cpu keeps it off the GPU; unset, sentence-transformers picks the device.
        device = os.getenv("RERANKER_DEVICE", "").strip() or None
        _cross_encoder_instance = CrossEncoder(model_name, device=device)
        logger.info("Loaded local CrossEncoder reranker model: %s", model_name)
        return _cross_encoder_instance
    except Exception as exc:
        logger.info(
            "CrossEncoder model '%s' unavailable (%s); using local cross-interaction pair scorer.",
            model_name,
            exc,
        )
        _cross_encoder_failed = True
        return None


def cross_encoder_device() -> Optional[str]:
    """The device the loaded cross-encoder runs on (cpu, mps or cuda), or None if none is loaded."""
    if _cross_encoder_instance is None:
        return None
    return str(getattr(_cross_encoder_instance, "device", "") or "") or None


def _free_gpu_memory() -> None:
    """Return memory the Mac GPU (MPS) keeps cached after a batch; it is shared with the rest of the system."""
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:  # pragma: no cover - torch missing or too old
        pass


def _predict(model: Any, pairs: List[Tuple[str, str]]) -> Any:
    """
    Score `pairs`, then free the GPU cache. If the GPU is out of memory, free it and try once more,
    on the same device, so the scores are the same as they would have been.
    """
    try:
        return model.predict(pairs)
    except RuntimeError as exc:
        if "out of memory" not in str(exc):
            raise
        logger.warning("Reranker ran out of GPU memory; freeing it and trying once more.")
        _free_gpu_memory()
        return model.predict(pairs)
    finally:
        _free_gpu_memory()


def _stem(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def compute_pair_interaction_score(
    query: str,
    chunk: RetrievedChunk,
    token_idf: Optional[dict[str, float]] = None,
) -> float:
    """
    Compute a calibrated cross-interaction relevance score in [0.0, 1.0] between (query, chunk):
    1. Exact & stemmed query term coverage weighted by specificity and candidate-pool IDF
    2. Sentence-level query term co-occurrence density
    3. Ordered bigram proximity
    4. Section heading match
    Returns 0.0 when no query terms match the chunk.
    """
    q_tokens = [t for t in _TOKEN_RE.findall(query.lower()) if t not in _STOPWORDS and len(t) >= 2]
    if not q_tokens:
        return 0.0

    q_stems = [_stem(t) for t in q_tokens]
    contextual_text = format_contextual_chunk_text(
        chunk.document_title,
        chunk.heading,
        chunk.content,
        linearize=True,
    )
    leaf_heading = chunk.heading.split(">")[-1].strip() if chunk.heading else ""
    doc_text = contextual_text.lower()
    doc_tokens = [t for t in _TOKEN_RE.findall(doc_text) if t not in _STOPWORDS]
    doc_stems = [_stem(t) for t in doc_tokens]
    doc_stem_set = set(doc_stems)
    doc_token_set = set(doc_tokens)

    # 1. Weighted term & identifier coverage (with candidate-pool IDF specificity + synonym equivalence)
    total_weight = 0.0
    matched_weight = 0.0
    matched_count = 0
    for raw_t, stem_t in zip(q_tokens, q_stems):
        is_identifier = ("_" in raw_t) or (any(ch.isdigit() for ch in raw_t) and any(ch.isalpha() for ch in raw_t))
        base_w = 2.2 if is_identifier else (1.4 if len(raw_t) >= 6 else 1.0)
        idf_w = token_idf.get(stem_t, 1.0) if token_idf else 1.0
        w = base_w * idf_w
        total_weight += w
        equiv_stems = get_synonym_stems(stem_t)
        if raw_t in doc_token_set:
            matched_weight += w
            matched_count += 1
        elif stem_t in doc_stem_set:
            matched_weight += 0.90 * w
            matched_count += 1
        elif equiv_stems & doc_stem_set:
            matched_weight += 0.85 * w
            matched_count += 1

    if matched_count == 0:
        return 0.0

    coverage = matched_weight / max(total_weight, 1e-6)

    # 2. Best single-sentence concentration of query stems (with synonym equivalence)
    sentences = re.split(r"[.!?\n]+", doc_text)
    max_sentence_coverage = 0.0
    unique_q_stems = set(q_stems)
    for sent in sentences:
        s_stems = {_stem(t) for t in _TOKEN_RE.findall(sent) if t not in _STOPWORDS}
        if not s_stems:
            continue
        hits = sum(1 for qs in unique_q_stems if get_synonym_stems(qs) & s_stems)
        overlap = hits / len(unique_q_stems)
        if overlap > max_sentence_coverage:
            max_sentence_coverage = overlap

    # 3. Bigram proximity
    q_bigrams = {(q_stems[i], q_stems[i + 1]) for i in range(len(q_stems) - 1)}
    doc_bigrams = {(doc_stems[i], doc_stems[i + 1]) for i in range(len(doc_stems) - 1)}
    bigram_score = len(q_bigrams & doc_bigrams) / len(q_bigrams) if q_bigrams else 0.0

    # 4. Leaf heading alignment bonus
    leaf_stems = {_stem(t) for t in _TOKEN_RE.findall(leaf_heading.lower()) if t not in _STOPWORDS}
    heading_overlap = (
        len(unique_q_stems & leaf_stems) / len(unique_q_stems)
        if unique_q_stems and leaf_stems
        else 0.0
    )

    # 5. Small RRF tie-breaker scaled by coverage so unrelated chunks stay near 0
    prior = chunk.rrf_score if chunk.rrf_score > 0 else (chunk.dense_score or chunk.sparse_score or 0.0)
    raw_score = (
        0.52 * (coverage ** 1.35)
        + 0.26 * (max_sentence_coverage * coverage)
        + 0.12 * heading_overlap
        + 0.05 * bigram_score
        + 0.05 * coverage * min(1.0, prior * 30.0)
    )
    return round(min(1.0, float(raw_score)), 6)


def _gemini_reranker_key(settings: Any) -> Optional[str]:
    """Return the API key if Gemini reranking is switched on and configured, else None."""
    if env_flag("DISABLE_NEURAL_RERANKER") or env_flag("DISABLE_GEMINI_RERANKER"):
        return None
    key = (getattr(settings, "gemini_api_key", "") or "").strip()
    return key if key and key != "your_gemini_api_key_here" else None


def ensure_reranker_available(name: str) -> None:
    """Raise unless reranker `name` can be used. Makes no API call."""
    if name not in RERANKER_NAMES:
        raise ValueError(f"Unknown reranker {name!r}; expected one of: {', '.join(RERANKER_NAMES)}")
    settings = get_settings()
    if name == "cross-encoder" and _get_cross_encoder(settings.reranker_model) is None:
        raise RerankerUnavailableError(
            f"The cross-encoder reranker ({settings.reranker_model}) could not be loaded. Install "
            "requirements-local.txt, check the model can be downloaded, and unset DISABLE_NEURAL_RERANKER."
        )
    if name == "gemini" and _gemini_reranker_key(settings) is None:
        raise RerankerUnavailableError(
            "The Gemini reranker needs GEMINI_API_KEY, and DISABLE_GEMINI_RERANKER and "
            "DISABLE_NEURAL_RERANKER must be off."
        )


def reranker_status() -> Dict[str, str]:
    """
    The reranker a search would use now, for /health. Loads nothing and makes no API call:
    an installed cross-encoder that hasn't been loaded yet is reported as the one to be used.
    """
    import importlib.util

    settings = get_settings()
    cross_encoder_possible = _cross_encoder_instance is not None or (
        not _cross_encoder_failed
        and not env_flag("DISABLE_NEURAL_RERANKER")
        and importlib.util.find_spec("sentence_transformers") is not None
    )
    if cross_encoder_possible:
        return {"name": "cross-encoder", "model": settings.reranker_model,
                "label": f"Cross-encoder ({settings.reranker_model})"}
    if _gemini_reranker_key(settings) is not None:
        model = getattr(settings, "generation_model", "gemini-3.5-flash-lite")
        return {"name": "gemini", "model": model,
                "label": f"Gemini relevance scores ({model}), word-overlap scorer if a call fails"}
    return {"name": "lexical", "model": "word-overlap scorer", "label": "Word-overlap scorer"}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


_RERANK_CACHE: Dict[Tuple[str, Tuple[str, ...]], Dict[str, float]] = {}


def truncate_passage_for_reranker(ctx: str, chunk_id: str = "", max_chars: int = 1400) -> str:
    """
    Ensure reranker passage text never exceeds safe model max length while
    preserving the heading path at the start and never truncating the query.
    """
    if len(ctx) <= max_chars:
        return ctx
    logger.warning(
        "Truncated reranker passage from %d to %d chars for chunk %s",
        len(ctx),
        max_chars,
        chunk_id or "unknown",
    )
    return ctx[:max_chars].rstrip()


def _gemini_semantic_rerank(
    query: str,
    candidates: List[RetrievedChunk],
    settings: Any,
    tries: int = 1,
) -> Optional[Dict[str, float]]:
    """
    Use Gemini Flash as a semantic cross-encoder fallback when local CrossEncoder
    is unavailable. Returns {chunk_id: score in [0.0, 1.0]} or None on failure.
    `tries` above 1 waits and retries on 429 and 503.
    """
    key = _gemini_reranker_key(settings)
    if key is None:
        return None

    top_slice = candidates[:10]
    cache_key = (query, tuple(c.chunk_id for c in top_slice))
    if cache_key in _RERANK_CACHE:
        return _RERANK_CACHE[cache_key]

    passages = []
    for idx, c in enumerate(top_slice):
        ctx = format_contextual_chunk_text(c.document_title, c.heading, c.content, linearize=True)
        safe_ctx = truncate_passage_for_reranker(ctx, chunk_id=c.chunk_id, max_chars=1400)
        passages.append(f"[{idx}] id={c.chunk_id}\n{safe_ctx}")

    prompt = (
        "Score each candidate passage from 0.0 to 1.0 for how directly it helps answer "
        "the user's question (including paraphrases, symptoms, or synonyms). "
        "Use 0.0-0.15 if the passage is unrelated or does not contain the asked fact/feature "
        "(for example, if the question asks about a feature not mentioned in the passage). "
        "Use 0.70-1.0 if the passage directly answers or resolves the question.\n\n"
        f"Question: {query}\n\n"
        "Passages:\n" + "\n---\n".join(passages) + "\n\n"
        'Return compact JSON only using the integer passage index i and score s: {"scores": [{"i": 0, "s": 0.0}]}'
    )

    model_name = getattr(settings, "generation_model", "gemini-3.5-flash-lite")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }
    try:
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": key},
        )

        def request() -> Dict[str, Any]:
            with urllib.request.urlopen(req, timeout=12) as resp:
                return json.loads(resp.read().decode("utf-8"))

        data = call_with_retries(request, tries)
        text = data["candidates"][0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        scores_map: Dict[str, float] = {}
        for item in parsed.get("scores", []):
            idx_val = item.get("i")
            if idx_val is not None and 0 <= int(idx_val) < len(top_slice):
                cid = top_slice[int(idx_val)].chunk_id
            else:
                cid = str(item.get("id", ""))
            raw_s = item.get("s", item.get("score", 0.0))
            sc = max(0.0, min(1.0, float(raw_s)))
            if cid:
                scores_map[cid] = round(sc, 6)
        if not scores_map:
            return None
        _RERANK_CACHE[cache_key] = scores_map
        return scores_map
    except Exception as exc:
        logger.debug("Gemini semantic reranker unavailable (%s); falling back to lexical scorer.", exc)
        return None


def rerank_chunks(
    query: str,
    candidates: List[RetrievedChunk],
    top_k: int = 5,
    expanded_queries: Optional[List[str]] = None,
    reranker: Optional[str] = None,
    used_out: Optional[List[str]] = None,
) -> List[RetrievedChunk]:
    """
    Re-score and sort candidate chunks. By default uses the first reranker available: local
    CrossEncoder, then Gemini, then the word-overlap scorer. Naming one in `reranker` uses
    only that one and raises `RerankerUnavailableError` if it can't run.
    The name of the reranker that produced the scores is appended to `used_out`.
    Preserves upstream dense, sparse, and RRF scores while setting `rerank_score` and `final_score`.
    """
    if not candidates:
        return []

    settings = get_settings()
    if reranker is not None:
        ensure_reranker_available(reranker)
    model = _get_cross_encoder(settings.reranker_model) if reranker in (None, "cross-encoder") else None
    used = "lexical"
    reranked: List[RetrievedChunk] = [c.clone() for c in candidates]

    if model is not None:
        used = "cross-encoder"
        contextual_docs = [
            truncate_passage_for_reranker(
                format_contextual_chunk_text(c.document_title, c.heading, c.content, linearize=True),
                chunk_id=c.chunk_id,
                max_chars=1400,
            )
            for c in reranked
        ]
        pairs = [(query, doc_text) for doc_text in contextual_docs]
        raw_scores = _predict(model, pairs)
        best_scores = [_sigmoid(float(v)) for v in raw_scores]

        if expanded_queries:
            for eq in expanded_queries[:2]:
                eq_scores = _predict(model, [(eq, doc_text) for doc_text in contextual_docs])
                for idx, val in enumerate(eq_scores):
                    best_scores[idx] = max(best_scores[idx], 0.96 * _sigmoid(float(val)))

        for chunk, norm_score in zip(reranked, best_scores):
            rounded = round(norm_score, 6)
            chunk.rerank_score = rounded
            chunk.final_score = rounded
    else:
        gemini_scores = (
            _gemini_semantic_rerank(query, reranked, settings, tries=EVAL_TRIES if reranker == "gemini" else 1)
            if reranker in (None, "gemini")
            else None
        )
        if gemini_scores is None and reranker == "gemini":
            raise RerankerUnavailableError("The Gemini reranker call failed or returned no usable scores.")
        if gemini_scores is not None:
            used = "gemini"
            for chunk in reranked:
                score = gemini_scores.get(chunk.chunk_id, 0.0)
                chunk.rerank_score = score
                chunk.final_score = score
        else:
            # Compute candidate-pool IDF so rare/distinguishing query terms carry higher weight
            q_stems = [
                _stem(t)
                for t in _TOKEN_RE.findall(query.lower())
                if t not in _STOPWORDS and len(t) >= 2
            ]
            n_docs = len(reranked)
            token_idf: dict[str, float] = {}
            for qs in set(q_stems):
                equiv = get_synonym_stems(qs)
                df = 0
                for c in reranked:
                    ctx_text = format_contextual_chunk_text(
                        c.document_title, c.heading, c.content, linearize=True
                    ).lower()
                    c_stems = {_stem(t) for t in _TOKEN_RE.findall(ctx_text)}
                    if equiv & c_stems:
                        df += 1
                token_idf[qs] = 1.0 + math.log((n_docs + 1.0) / (df + 1.0))

            for chunk in reranked:
                score = compute_pair_interaction_score(query, chunk, token_idf=token_idf)
                chunk.rerank_score = score
                chunk.final_score = score

    if used_out is not None:
        used_out.append(used)

    reranked.sort(
        key=lambda c: (
            -(c.rerank_score if c.rerank_score is not None else -1.0),
            -c.rrf_score,
            c.chunk_id,
        )
    )
    return reranked[:top_k]
