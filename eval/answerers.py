"""Answer sources for the evaluation: the real Gemini model, or a free offline stand-in."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

from app.config import get_settings
from app.generation.generator import (
    ABSTENTION_MESSAGE,
    MAX_OUTPUT_TOKENS,
    LLMGenerationError,
    LLMResult,
    compute_claim_sentence_similarity,
    request_gemini,
)
from app.retry import EVAL_TRIES
from eval.cache import ResponseCache

ANSWERER_NAMES = ("gemini", "extractive")

_BLOCK_RE = re.compile(r"\[(\d+)\]\s+Document:[^\n]+\n([\s\S]*?)(?=\n\n---\n\n|\n\nQuestion:|$)")


def _grounded_eval_synthesizer(prompt: str, system_prompt: str) -> Tuple[str, int, int]:
    """
    Deterministic grounded answer synthesizer for the evaluation harness:
    Inspects only the numbered context blocks [1]..[M] present in `prompt`, selects
    sentences that directly support the question, and attaches inline [n] citations.
    Abstains if the retrieved context blocks do not support the question.
    """
    q_match = re.search(r"Question:\s*(.+?)\n\nAnswer", prompt, re.DOTALL)
    question = q_match.group(1).strip() if q_match else prompt

    blocks = _BLOCK_RE.findall(prompt)
    if not blocks:
        return ABSTENTION_MESSAGE, 90, 12

    scored_sentences: List[Tuple[float, int, str]] = []
    for num_str, body in blocks:
        idx = int(num_str)
        raw_sents: List[str] = []
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or stripped.startswith("| :---"):
                continue
            if re.match(r"^[^:]{1,35}:\s.+?\.\s+[^:]{1,35}:\s", stripped):
                raw_sents.append(stripped)
            else:
                for s in re.split(r"(?<=[.!?])\s+", stripped):
                    cleaned = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", s.strip())
                    if cleaned:
                        raw_sents.append(cleaned)
        q_nums = set(re.findall(r"\b\d+\b", question))
        is_yn_num_check = bool(q_nums) and question.lower().lstrip().startswith(("does ", "is ", "can ", "are "))
        for sent in raw_sents:
            if is_yn_num_check and not q_nums.issubset(set(re.findall(r"\b\d+\b", sent))):
                continue
            sim = compute_claim_sentence_similarity(question, sent)
            if sim >= 0.14:
                scored_sentences.append((sim, idx, sent))

    if not scored_sentences:
        return ABSTENTION_MESSAGE, 110, 12

    scored_sentences.sort(key=lambda x: (-x[0], x[1]))
    top_sim = scored_sentences[0][0]
    if top_sim < 0.22:
        return ABSTENTION_MESSAGE, 110, 12

    chosen: List[str] = []
    seen_sents = set()
    for sim, idx, sent in scored_sentences[:5]:
        if sim < top_sim * 0.42:
            continue
        norm = sent.lower()
        if norm in seen_sents:
            continue
        seen_sents.add(norm)
        clean_s = sent.rstrip(".")
        chosen.append(f"{clean_s} [{idx}].")

    answer_text = " ".join(chosen) if chosen else ABSTENTION_MESSAGE
    return answer_text, 160, max(12, len(answer_text.split()))


def version_label(model_version: str) -> str:
    """How a reply's model version is counted in the report; older cache entries lack one."""
    return model_version or "not recorded"


class ExtractiveAnswerer:
    """Copies matching sentences from the retrieved text. Free and offline; not a language model."""

    name = "extractive"
    model = "extractive-stand-in"
    strict = False

    def __call__(self, prompt: str, system_prompt: str) -> Tuple[str, int, int]:
        return _grounded_eval_synthesizer(prompt, system_prompt)


class GeminiAnswerer:
    """
    Answers with the configured Gemini model, and raises instead of falling back to anything else.
    Successful responses are stored in `cache`, if given; failures never are.
    """

    name = "gemini"
    strict = True

    def __init__(
        self,
        model: Optional[str] = None,
        temperature: float = 0.0,
        cache: Optional[ResponseCache] = None,
    ) -> None:
        settings = get_settings()
        key = (settings.gemini_api_key or "").strip()
        if not key or key == "your_gemini_api_key_here":
            raise LLMGenerationError(
                "GEMINI_API_KEY is not configured, so a Gemini evaluation can't run. "
                "Set it in .env, or use the extractive answerer."
            )
        self.model = model or settings.generation_model
        self.temperature = temperature
        self.cache = cache
        self.api_calls = 0
        self.cache_hits = 0
        # Which model version Google says produced each answer used, cached ones included.
        self.model_versions: Counter = Counter()

    def __call__(self, prompt: str, system_prompt: str) -> LLMResult:
        key = ResponseCache.key(
            model=self.model,
            system_prompt=system_prompt,
            temperature=self.temperature,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            prompt=prompt,
        )
        stored: Optional[Dict[str, Any]] = self.cache.get(key) if self.cache else None
        if stored is not None:
            self.cache_hits += 1
            result = LLMResult(**{field: stored[field] for field in LLMResult._fields if field in stored})
            self.model_versions[version_label(result.model_version)] += 1
            return result

        self.api_calls += 1
        result = request_gemini(
            prompt,
            system_prompt,
            model_override=self.model,
            temperature=self.temperature,
            allow_model_fallback=False,
            tries=EVAL_TRIES,
        )
        if not result.text.strip():
            raise LLMGenerationError(
                f"{self.model} returned an empty answer (finish reason: {result.finish_reason or 'unknown'})."
            )
        if self.cache:
            self.cache.put(key, result._asdict())
        self.model_versions[version_label(result.model_version)] += 1
        return result


def create_answerer(name: str, cache: Optional[ResponseCache] = None):
    """Return the answerer called `name`. The Gemini one raises if no API key is set."""
    if name == "gemini":
        return GeminiAnswerer(cache=cache)
    if name == "extractive":
        return ExtractiveAnswerer()
    raise ValueError(f"Unknown answerer {name!r}; expected one of: {', '.join(ANSWERER_NAMES)}")
