"""Work out the most Gemini calls an evaluation could make, without making any."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from app.config import get_settings
from app.ingestion.chunker import chunk_document
from app.ingestion.embedder import EMBED_BATCH_SIZE
from app.ingestion.seed import load_corpus_documents
from app.retrieval.query_expansion import expand_query
from app.retry import EVAL_TRIES
from eval.judge import JUDGE_ATTEMPTS

# The first answer, and the adaptive retry with more context if the model refuses.
ANSWERS_PER_QUESTION = 2


def _corpus_chunk_count() -> int:
    settings = get_settings()
    return sum(
        len(
            chunk_document(
                document_id=doc.id,
                content=doc.content,
                max_tokens=settings.chunk_size_tokens,
                overlap_tokens=settings.chunk_overlap_tokens,
                base_metadata=doc.metadata,
                min_chunk_tokens=settings.min_chunk_tokens,
            )
        )
        for doc in load_corpus_documents()
    )


def max_gemini_calls(
    dataset: List[Dict[str, Any]],
    configs: List[Dict[str, Any]],
    reranker: Optional[str],
    judge_model: str,
) -> List[Dict[str, Any]]:
    """
    Upper limit on calls by type for a Gemini run with nothing cached: `[{type, model, calls, detail}]`.
    Leaves out repeats caused by 429 and 503 responses.
    """
    settings = get_settings()
    chunks = _corpus_chunk_count()
    corpus_batches = math.ceil(chunks / EMBED_BATCH_SIZE)
    # Each distinct wording is embedded once per run, however many configurations use it.
    wordings = {text for q in dataset for text in [q["question"], *expand_query(q["question"])]}
    queries = len(wordings) if any(cfg["mode"] != "sparse" for cfg in configs) else 0
    asked = len(dataset) * len(configs)
    answerable = sum(not q["should_abstain"] for q in dataset) * len(configs)

    rows = [
        {
            "type": "Embeddings",
            "model": settings.embedding_model,
            "calls": corpus_batches + queries,
            "detail": f"{corpus_batches} batches for {chunks} chunks + {queries} question wordings",
        },
        {
            "type": "Answers",
            "model": settings.generation_model,
            "calls": asked * ANSWERS_PER_QUESTION,
            "detail": f"{asked} answers, each asked again once if the model refuses",
        },
        {
            "type": "Judge",
            "model": judge_model,
            "calls": (asked + answerable) * JUDGE_ATTEMPTS,
            "detail": f"{asked} faithfulness + {answerable} correctness, each repeated once if invalid",
        },
    ]
    if reranker == "gemini":
        reranked = len(dataset) * sum(cfg["use_reranker"] for cfg in configs)
        rows.append(
            {
                "type": "Reranking",
                "model": settings.generation_model,
                "calls": reranked,
                "detail": f"{reranked} reranked searches",
            }
        )
    return rows


def format_call_plan(rows: List[Dict[str, Any]], question_count: int, config_names: List[str]) -> str:
    total = sum(row["calls"] for row in rows)
    lines = [
        f"Dry run: {question_count} questions, configurations: {', '.join(config_names)}",
        "",
        "| Type | Model | Max calls | Made up of |",
        "| :--- | :--- | ---: | :--- |",
        *(f"| {r['type']} | {r['model']} | {r['calls']} | {r['detail']} |" for r in rows),
        f"| **Total** | | **{total}** | |",
    ]
    if total:
        lines += [
            "",
            "This is an upper limit with an empty cache; stored answers and verdicts cost nothing.",
            f"If Gemini is busy (429 or 503), one call can be sent up to {EVAL_TRIES} times. If the answer model "
            "rejects the no-thinking setting, one extra request finds that out.",
        ]
    lines += ["", "Nothing was sent to Gemini."]
    return "\n".join(lines)
