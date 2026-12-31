from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import logging
import math
import os
import re
from pathlib import Path
import subprocess
import sys
from typing import Any, Dict, List, Optional

from app.config import env_flag, get_settings
from app.generation.generator import MAX_OUTPUT_TOKENS, LLMGenerationError, answer_question
from app.ingestion.embedder import EmbeddingError, embedding_label
from app.retrieval.reranker import (
    RERANKER_NAMES,
    RerankerUnavailableError,
    cross_encoder_device,
    ensure_reranker_available,
)
from app.schemas import AskRequest, AskResponse, RetrievalMode
from eval.answerers import ANSWERER_NAMES, ExtractiveAnswerer, create_answerer
from eval.budget import format_call_plan, max_gemini_calls
from eval.cache import ResponseCache
from eval.judge import DEFAULT_JUDGE_MODEL, GeminiJudge, judge_response
from eval.metrics import (
    citation_metrics,
    fact_coverage_score,
    faithfulness_score,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)

logger = logging.getLogger(__name__)

ABLATION_CONFIGS: List[Dict[str, Any]] = [
    {"name": "dense_only", "label": "Dense Only (pgvector)", "mode": "dense", "use_reranker": False},
    {"name": "sparse_only", "label": "Sparse Only (tsvector)", "mode": "sparse", "use_reranker": False},
    {"name": "hybrid_rrf", "label": "Hybrid Search (RRF)", "mode": "hybrid", "use_reranker": False},
    {
        "name": "hybrid_rrf_rerank",
        "label": "Hybrid (RRF) + Rerank",
        "mode": "hybrid",
        "use_reranker": True,
    },
]

def _mean(values: List[float]) -> float:
    if not values:
        return 0.0
    return round(sum(values) / len(values), 4)


def _percentile(values: List[float], p: float) -> float:
    """
    Nearest-rank percentile: the smallest value with at least `p`% of the
    values at or below it. Uses an explicit ceiling rather than `round()`,
    whose round-half-to-even made the chosen rank flip between the lower and
    upper neighbour depending on the sample size.
    """
    if not values:
        return 0.0
    sorted_vals = sorted(values)
    rank = math.ceil((p / 100.0) * len(sorted_vals))
    idx = min(len(sorted_vals) - 1, max(0, rank - 1))
    return round(sorted_vals[idx], 2)


def evaluate_configuration(
    dataset: List[Dict[str, Any]],
    mode: RetrievalMode,
    use_reranker: bool,
    top_k: int = 5,
    candidate_pool: int = 20,
    answerer: Optional[Any] = None,
    reranker: Optional[str] = None,
    judge: Optional[GeminiJudge] = None,
) -> Dict[str, Any]:
    """
    Run all questions in `dataset` through a specific retrieval + reranking configuration.
    `answerer` writes the answers (default: extractive); `reranker` forces one reranker;
    `judge`, if given, also scores each answer with an LLM.
    """
    answerer = answerer or ExtractiveAnswerer()
    question_results: List[Dict[str, Any]] = []

    answerable_r1: List[float] = []
    answerable_r3: List[float] = []
    answerable_r5: List[float] = []
    answerable_hit5: List[float] = []
    answerable_mrr5: List[float] = []
    answerable_ndcg5: List[float] = []

    all_fact_scores: List[float] = []
    all_faithfulness: List[float] = []
    all_cit_precision: List[float] = []
    all_cit_recall: List[float] = []
    abstention_scores: List[float] = []
    wrong_refusals = 0
    truncated_answers = 0
    rerankers_used: Counter = Counter()
    second_tries = 0
    refusal_sources: Counter = Counter()
    judged_faithfulness: List[float] = []
    judged_correctness: Counter = Counter()
    latencies_ms: List[float] = []
    retrieval_latencies_ms: List[float] = []

    category_buckets: Dict[str, Dict[str, List[float]]] = {}
    type_buckets: Dict[str, Dict[str, List[float]]] = {}

    for item in dataset:
        qid = item["id"]
        category = item.get("category") or item.get("type") or "exact_lookup"
        q_type = item.get("type") or "single_chunk"
        q_source = item.get("source") or "golden"
        question = item["question"]
        expected_chunks: List[str] = item["expected_chunk_ids"]
        expected_answer: str = item.get("expected_answer", "")
        key_facts: List[str] = item["key_facts"]
        should_abstain: bool = bool(item["should_abstain"])

        response = answer_question(
            AskRequest(
                question=question,
                mode=mode,
                top_k=top_k,
                candidate_pool=candidate_pool,
                use_reranker=use_reranker,
            ),
            llm_caller=answerer,
            reranker=reranker,
            strict=answerer.strict,
        )
        retrieved_ids = [c.chunk_id for c in response.retrieved_chunks]
        ret_only_ms = round(
            float(response.retrieval_latency_ms or 0.0)
            + float(response.rerank_latency_ms or 0.0),
            2,
        )
        latencies_ms.append(ret_only_ms)
        retrieval_latencies_ms.append(ret_only_ms)

        r1 = recall_at_k(retrieved_ids, expected_chunks, 1)
        r3 = recall_at_k(retrieved_ids, expected_chunks, 3)
        r5 = recall_at_k(retrieved_ids, expected_chunks, 5)
        h5 = hit_rate_at_k(retrieved_ids, expected_chunks, 5)
        mrr5 = mrr_at_k(retrieved_ids, expected_chunks, 5)
        ndcg5 = ndcg_at_k(retrieved_ids, expected_chunks, 5)

        if not should_abstain:
            answerable_r1.append(r1)
            answerable_r3.append(r3)
            answerable_r5.append(r5)
            answerable_hit5.append(h5)
            answerable_mrr5.append(mrr5)
            answerable_ndcg5.append(ndcg5)
            wrong_refusals += int(response.abstained)
        else:
            abstention_scores.append(1.0 if response.abstained else 0.0)

        fact_score = fact_coverage_score(
            answer=response.answer,
            key_facts=key_facts,
            should_abstain=should_abstain,
            abstained=response.abstained,
        )
        cit_scores = citation_metrics(
            citations=response.citations,
            expected_chunk_ids=expected_chunks,
            should_abstain=should_abstain,
            abstained=response.abstained,
        )
        # A refusal makes no claims, so scoring it would only inflate the average.
        faith_score = (
            None
            if response.abstained
            else faithfulness_score(
                answer=response.answer,
                citations=response.citations,
                retrieved_chunks=response.retrieved_chunks,
                abstained=False,
            )
        )
        judged = (
            judge_response(judge, response, expected_answer, key_facts, should_abstain, item.get("missing_part"))
            if judge
            else None
        )
        if judged and judged["faithfulness"] is not None:
            judged_faithfulness.append(judged["faithfulness"])
        if judged and judged["correctness"]:
            judged_correctness[judged["correctness"]] += 1

        sent_ids = chunk_ids_sent(response)
        reranker_used = response.effective_settings.get("reranker_used", "none")
        rerankers_used[reranker_used] += 1
        truncated_answers += int(response.answer_truncated)
        second_tries += int(response.answer_attempts > 1)
        if response.refusal_source:
            refusal_sources[response.refusal_source] += 1

        all_fact_scores.append(fact_score)
        if faith_score is not None:
            all_faithfulness.append(faith_score)
        all_cit_precision.append(cit_scores["citation_precision"])
        all_cit_recall.append(cit_scores["citation_recall"])

        bucket = category_buckets.setdefault(
            category, {"recall_at_5": [], "mrr_at_5": [], "answer_accuracy": [], "judged": []}
        )
        if not should_abstain:
            bucket["recall_at_5"].append(r5)
            bucket["mrr_at_5"].append(mrr5)
        bucket["answer_accuracy"].append(fact_score)
        if judged and judged["correctness"]:
            bucket["judged"].append(judged["correctness"])

        t_bucket = type_buckets.setdefault(
            q_type, {"recall_at_5": [], "mrr_at_5": [], "answer_accuracy": [], "judged": []}
        )
        if not should_abstain:
            t_bucket["recall_at_5"].append(r5)
            t_bucket["mrr_at_5"].append(mrr5)
        t_bucket["answer_accuracy"].append(fact_score)
        if judged and judged["correctness"]:
            t_bucket["judged"].append(judged["correctness"])

        question_results.append(
            {
                "id": qid,
                "category": category,
                "type": q_type,
                "source": q_source,
                "question": question,
                "expected_chunk_ids": expected_chunks,
                "expected_answer": expected_answer,
                "key_facts": key_facts,
                "retrieved_chunk_ids": retrieved_ids,
                "sent_chunk_ids": sent_ids,
                "expected_chunks_sent": all(cid in sent_ids for cid in expected_chunks),
                "cited_chunk_ids": [c.chunk_id for c in response.citations],
                "abstained": response.abstained,
                "should_abstain": should_abstain,
                "wrong_refusal": response.abstained and not should_abstain,
                "answer_truncated": response.answer_truncated,
                "answer_attempts": response.answer_attempts,
                "refusal_source": response.refusal_source,
                "reranker_used": reranker_used,
                "recall_at_1": r1,
                "recall_at_3": r3,
                "recall_at_5": r5,
                "mrr_at_5": mrr5,
                "ndcg_at_5": ndcg5,
                "answer_accuracy": fact_score,
                "faithfulness": faith_score,
                "judge": judged,
                "citation_precision": cit_scores["citation_precision"],
                "citation_recall": cit_scores["citation_recall"],
                "latency_ms": ret_only_ms,
                "retrieval_latency_ms": ret_only_ms,
                "answer": response.answer,
            }
        )

    category_summary = {
        cat: {
            "count": len(vals["answer_accuracy"]),
            "recall_at_5": _mean(vals["recall_at_5"]) if vals["recall_at_5"] else None,
            "mrr_at_5": _mean(vals["mrr_at_5"]) if vals["mrr_at_5"] else None,
            "answer_accuracy": _mean(vals["answer_accuracy"]),
            "judged_correctness": dict(Counter(vals["judged"])) or None,
        }
        for cat, vals in category_buckets.items()
    }
    type_summary = {
        q_t: {
            "count": len(vals["answer_accuracy"]),
            "recall_at_5": _mean(vals["recall_at_5"]) if vals["recall_at_5"] else None,
            "mrr_at_5": _mean(vals["mrr_at_5"]) if vals["mrr_at_5"] else None,
            "answer_accuracy": _mean(vals["answer_accuracy"]),
            "judged_correctness": dict(Counter(vals["judged"])) or None,
        }
        for q_t, vals in type_buckets.items()
    }

    return {
        "mode": mode,
        "use_reranker": use_reranker,
        "total_questions": len(dataset),
        "answerable_questions": len(answerable_r5),
        "unanswerable_questions": len(abstention_scores),
        "answered_questions": len(all_faithfulness),
        "wrong_refusals": wrong_refusals,
        "truncated_answers": truncated_answers,
        "rerankers_used": dict(rerankers_used),
        "second_tries": second_tries,
        "refusal_sources": dict(refusal_sources),
        # Answerable questions only. None if there was no judge.
        "judged_correctness": (
            {name: judged_correctness[name] for name in ("correct", "partial", "wrong")} if judge else None
        ),
        "metrics": {
            "recall_at_1": _mean(answerable_r1),
            "recall_at_3": _mean(answerable_r3),
            "recall_at_5": _mean(answerable_r5),
            "hit_rate_at_5": _mean(answerable_hit5),
            "mrr_at_5": _mean(answerable_mrr5),
            "ndcg_at_5": _mean(answerable_ndcg5),
            "answer_accuracy": _mean(all_fact_scores),
            # Answered questions only; None if everything was refused.
            "faithfulness": _mean(all_faithfulness) if all_faithfulness else None,
            "judged_faithfulness": _mean(judged_faithfulness) if judged_faithfulness else None,
            "wrong_refusal_rate": _mean([wrong_refusals / len(answerable_r5)]) if answerable_r5 else 0.0,
            "citation_precision": _mean(all_cit_precision),
            "citation_recall": _mean(all_cit_recall),
            "abstention_accuracy": _mean(abstention_scores),
            "avg_latency_ms": _mean(latencies_ms),
            "avg_retrieval_latency_ms": _mean(retrieval_latencies_ms),
            "p95_latency_ms": _percentile(latencies_ms, 95.0),
        },
        "by_category": category_summary,
        "by_type": type_summary,
        "questions": question_results,
    }


def _format_percent(value: Optional[float]) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def _format_wrong_refusals(run: Dict[str, Any]) -> str:
    if "wrong_refusals" not in run:
        return "N/A"
    return f"{run['wrong_refusals']}/{run['answerable_questions']}"


def _format_judge_section(
    ablation_runs: Dict[str, Dict[str, Any]], primary: Dict[str, Any], primary_label: str
) -> List[str]:
    lines = [
        "",
        "## 3. LLM Judge",
        "",
        "Faithfulness is the average share of an answer's claims that its context supports, over answered "
        "questions. Correctness covers answerable questions; a refusal counts as wrong.",
        "",
        "| Configuration | Faithfulness | Correct | Partial | Wrong | Wrong because refused |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cfg in ABLATION_CONFIGS:
        run = ablation_runs.get(cfg["name"]) or {}
        counts = run.get("judged_correctness")
        if not counts:
            continue
        total = sum(counts.values())
        cells = [_format_percent(run["metrics"]["judged_faithfulness"])]
        cells += [f"{counts[name]}/{total}" for name in ("correct", "partial", "wrong")]
        lines.append(f"| {cfg['label']} | {' | '.join(cells)} | {run['wrong_refusals']} |")
    lines += [
        "",
        f"By category (`{primary_label}`):",
        "",
        "| Category | Correct | Partial | Wrong |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for category, stats in primary["by_category"].items():
        counts = stats.get("judged_correctness")
        if counts:
            total = sum(counts.values())
            cells = [f"{counts.get(name, 0)}/{total}" for name in ("correct", "partial", "wrong")]
            lines.append(f"| `{category}` | {' | '.join(cells)} |")
    return lines


def _git(*args: str) -> str:
    root = Path(__file__).resolve().parent.parent
    try:
        done = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=10, check=True
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def _current_commit() -> str:
    """Short commit hash, marked if tracked files (other than reports) have uncommitted changes."""
    commit = _git("rev-parse", "--short=12", "HEAD")
    if not commit:
        return os.getenv("VERCEL_GIT_COMMIT_SHA", "")[:12] or "unknown"
    changed = _git("status", "--porcelain", "--untracked-files=no", "--", ".", ":!eval/reports")
    return f"{commit} (with uncommitted changes)" if changed else commit


def _search_backend() -> str:
    from app.db import get_db_connection

    try:
        with get_db_connection():
            return "postgres"
    except Exception:
        return "in-memory"


def _comparable_settings(
    answer_source: Any, judge: Optional[GeminiJudge], reranker: Optional[str], question_set: str
) -> Dict[str, Any]:
    """Settings that must match before two runs may share one report."""
    from app.ingestion.service import list_documents

    documents = list_documents()
    return {
        "answerer": answer_source.name,
        "answer_model": answer_source.model,
        "judge_model": judge.model if judge else None,
        "reranker_requested": reranker or "first available",
        "embeddings": embedding_label(),
        "search_backend": _search_backend(),
        "corpus_documents": len(documents),
        "corpus_chunks": sum(int(d.get("chunk_count") or 0) for d in documents),
        "question_set": question_set,
    }


def _format_metadata(metadata: Dict[str, Any]) -> List[str]:
    lines = []
    if metadata["answerer"] == "extractive":
        lines += [
            "> **These answers come from an extractive stand-in that copies retrieved sentences, not from a "
            "language model.** Use the answer scores only to spot regressions.",
            "",
        ]
    lines += [
        "| Run detail | Value |",
        "| :--- | :--- |",
        f"| Date | {metadata['date']} |",
        f"| Commit | {metadata['commit']} |",
        f"| Answer model | {metadata['answer_model']} |",
        f"| Judge model | {metadata['judge_model'] or 'none (word-overlap scoring)'} |",
        f"| Reranker requested | {metadata['reranker_requested']} |",
        *([f"| Cross-encoder device | {metadata['reranker_device']} |"] if metadata.get("reranker_device") else []),
        f"| Embeddings | {metadata['embeddings']} |",
        f"| Search backend | {metadata['search_backend']} |",
        f"| Corpus | {metadata['corpus_documents']} documents, {metadata['corpus_chunks']} chunks |",
    ]
    for key, label in (("answer_model_versions", "Answer model versions returned"),
                       ("judge_model_versions", "Judge model versions returned")):
        if metadata.get(key):
            counts = ", ".join(f"{version} ({n})" for version, n in sorted(metadata[key].items()))
            lines.append(f"| {label} | {counts} |")
    if "api_calls" in metadata:
        lines.append(f"| Answers | {metadata['api_calls']} API calls, {metadata['cache_hits']} from cache |")
    if "judge_api_calls" in metadata:
        lines.append(
            f"| Judge verdicts | {metadata['judge_api_calls']} API calls, {metadata['judge_cache_hits']} from cache |"
        )
    return lines + [""]


def format_markdown_report(
    ablation_runs: Dict[str, Dict[str, Any]], metadata: Optional[Dict[str, Any]] = None
) -> str:
    """Format a Markdown benchmark scorecard comparing all ablation modes."""
    primary = ablation_runs.get("hybrid_rrf_rerank") or next(iter(ablation_runs.values()))
    question_count = primary.get("total_questions")
    question_set = metadata["question_set"] if metadata else "golden_only"
    if question_set == "trial":
        dataset_name = "Trial"
    elif question_set in ("golden_only", "golden_and_synthetic", "synthetic_only"):
        dataset_name = "Golden Dataset"
    else:
        dataset_name = f"`{question_set}`"
    title = (
        f"# RAG Evaluation Harness Report ({question_count}-Question {dataset_name})"
        if question_count
        else f"# RAG Evaluation Harness Report ({dataset_name})"
    )
    primary_label = next(
        (cfg["label"] for cfg in ABLATION_CONFIGS if ablation_runs.get(cfg["name"]) is primary), "first run"
    )
    lines: List[str] = [
        title,
        "",
        *(_format_metadata(metadata) if metadata else []),
        "## 1. Retrieval & Answer Accuracy Ablation Scorecard",
        "",
        "| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Answer Accuracy | Faithfulness (answered only) | Wrong Refusals | Citation Recall | Abstention Acc | Retrieval Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for cfg in ABLATION_CONFIGS:
        name = cfg["name"]
        if name not in ablation_runs:
            continue
        run = ablation_runs[name]
        m = run["metrics"]
        lines.append(
            f"| **{cfg['label']}** | "
            f"{m['recall_at_1']*100:.1f}% | "
            f"{m['recall_at_3']*100:.1f}% | "
            f"{m['recall_at_5']*100:.1f}% | "
            f"{m['mrr_at_5']:.3f} | "
            f"{m['ndcg_at_5']:.3f} | "
            f"{m['answer_accuracy']*100:.1f}% | "
            f"{_format_percent(m['faithfulness'])} | "
            f"{_format_wrong_refusals(run)} | "
            f"{m['citation_recall']*100:.1f}% | "
            f"{m['abstention_accuracy']*100:.1f}% | "
            f"{m.get('avg_retrieval_latency_ms', m['avg_latency_ms']):.2f} |"
        )

    lines.extend(
        [
            "",
            f"## 2. Breakdown by Question Category (`{primary_label}`)",
            "",
            "| Category | Questions | Recall@5 | MRR@5 | Answer Accuracy |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for cat, stats in primary["by_category"].items():
        r5_str = f"{stats['recall_at_5']*100:.1f}%" if stats["recall_at_5"] is not None else "N/A (Trap)"
        mrr_str = f"{stats['mrr_at_5']:.3f}" if stats["mrr_at_5"] is not None else "N/A (Trap)"
        lines.append(
            f"| `{cat}` | {stats['count']} | {r5_str} | {mrr_str} | {stats['answer_accuracy']*100:.1f}% |"
        )

    if primary.get("judged_correctness"):
        lines += _format_judge_section(ablation_runs, primary, primary_label)

    if metadata:
        lines += [
            "",
            "## Run details by configuration",
            "",
            "| Configuration | Reranker actually used (questions) | Answers cut off | Date | Commit |",
            "| :--- | :--- | :---: | :--- | :--- |",
        ]
        for cfg in ABLATION_CONFIGS:
            run = ablation_runs.get(cfg["name"])
            if run is None:
                continue
            origin = metadata["configs"].get(cfg["name"], {})
            used = ", ".join(f"{name} ({count})" for name, count in run["rerankers_used"].items())
            lines.append(
                f"| {cfg['label']} | {used} | {run['truncated_answers']} | "
                f"{origin.get('date', 'unknown')} | {origin.get('commit', 'unknown')} |"
            )
        cut_off = [
            f"`{q['id']}` ({cfg['label']})"
            for cfg in ABLATION_CONFIGS
            for q in ablation_runs.get(cfg["name"], {}).get("questions", [])
            if q.get("answer_truncated")
        ]
        if cut_off:
            lines += ["", f"Cut off by the {MAX_OUTPUT_TOKENS}-token limit: {', '.join(cut_off)}."]
        for cfg in ABLATION_CONFIGS:
            run = ablation_runs.get(cfg["name"])
            if not run or "second_tries" not in run:
                continue
            sources = run.get("refusal_sources") or {}
            lines += [
                "",
                f"{cfg['label']}: {run['second_tries']} questions needed a second answer attempt. Refusals: "
                f"{sources.get('threshold', 0)} by the score threshold (no model call), {sources.get('model', 0)} by the model.",
            ]

    lines.append("")
    return "\n".join(lines)


_REQUIRED_FIELDS = ("id", "question", "expected_answer", "key_facts", "expected_chunk_ids", "should_abstain")


def load_question_file(path: Path) -> List[Dict[str, Any]]:
    """Questions from a JSON file holding a list or {"questions": [...]}. Raises ValueError if one is incomplete."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path} holds no questions")
    questions = []
    for item in items:
        missing = [name for name in _REQUIRED_FIELDS if name not in item]
        if missing:
            raise ValueError(f"question {item.get('id', '?')} in {path} lacks {', '.join(missing)}")
        questions.append({"source": "file", "type": item.get("category", "file"), **item})
    ids = [q["id"] for q in questions]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path} repeats question ids")
    return questions


_SENT_ID_RE = re.compile(r"^\[\d+\] Document: .*\(ID: ([^\s|)]+)", re.MULTILINE)


def chunk_ids_sent(response: AskResponse) -> List[str]:
    """Chunk ids in the context of the last prompt sent to the model; empty if none was sent."""
    return _SENT_ID_RE.findall(response.prompt_sent or "")


def _select_questions(question_ids: List[str]) -> List[Dict[str, Any]]:
    """Approved questions with these ids, in the order given. Raises ValueError for unknown ids."""
    from eval.question_bank import get_eval_questions

    by_id = {q["id"]: q for q in get_eval_questions(question_set="golden_and_synthetic")}
    wanted = list(dict.fromkeys(question_ids))
    unknown = [qid for qid in wanted if qid not in by_id]
    if unknown or not wanted:
        raise ValueError(f"Unknown or unapproved question ids: {', '.join(unknown) or '(none given)'}")
    return [by_id[qid] for qid in wanted]


def run_evaluation_suite(
    output_dir: Path | None = None,
    selected_config: Optional[str] = None,
    question_set: str = "golden_only",
    doc_id: Optional[str] = None,
    answerer: str = "extractive",
    reranker: Optional[str] = None,
    seed: bool = True,
    use_cache: bool = True,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    question_ids: Optional[List[str]] = None,
    question_file: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Execute the full or single-config ablation evaluation suite and write JSON + Markdown reports.
    `question_file` runs the questions in that file instead, and writes `<file name>_eval_report*`.

    A Gemini run also scores the answers with `judge_model`. It raises on any missing key, unavailable reranker or failed call, and writes
    no report. `reranker=None` uses the first available one. `seed=False` leaves the
    database untouched. `use_cache=False` asks Gemini again even for stored answers.
    Extractive and Gemini runs write to separate files. `question_ids` makes this a trial
    run on those questions only, which writes `trial_eval_report*` and leaves the main
    reports alone.
    """
    from eval.question_bank import get_eval_questions

    if selected_config:
        configs_to_run = [cfg for cfg in ABLATION_CONFIGS if cfg["name"] == selected_config]
        if not configs_to_run:
            known = ", ".join(cfg["name"] for cfg in ABLATION_CONFIGS)
            raise ValueError(f"Unknown eval config {selected_config!r}; expected one of: {known}")
    else:
        configs_to_run = list(ABLATION_CONFIGS)

    cache = ResponseCache(Path(__file__).resolve().parent / ".cache") if use_cache else None
    trial = question_ids is not None
    dataset = _select_questions(question_ids) if trial else None
    answer_source = create_answerer(answerer, cache=cache)
    judge = GeminiJudge(judge_model, cache) if answer_source.name == "gemini" else None
    if answer_source.strict and env_flag("DISABLE_GEMINI_EMBEDDINGS"):
        raise EmbeddingError("A Gemini evaluation needs real embeddings; unset DISABLE_GEMINI_EMBEDDINGS.")
    if reranker is not None:
        ensure_reranker_available(reranker)

    settings = get_settings()
    if trial:
        question_set = "trial"
    elif question_file is not None:
        dataset = load_question_file(question_file)
        question_set = question_file.stem
    else:
        dataset = get_eval_questions(question_set=question_set, doc_id=doc_id)

    if seed:
        from app.ingestion.seed import seed_corpus

        try:
            seed_corpus(strict=answer_source.strict)
        except Exception:
            if answer_source.strict:
                raise
            logger.info("Running evaluation harness against in-memory pgvector/tsvector mirror.")

    reports_dir = output_dir or (settings.project_root / "eval" / "reports")
    reports_dir.mkdir(parents=True, exist_ok=True)
    if trial:
        report_name = "trial_eval_report"
    elif question_file is not None:
        report_name = f"{question_set}_eval_report"
    else:
        report_name = "latest_eval_report"
    if answerer == "gemini":
        report_name += "_gemini"
    json_path = reports_dir / f"{report_name}.json"
    md_path = reports_dir / f"{report_name}.md"
    comparable = _comparable_settings(answer_source, judge, reranker, question_set)

    # Keep earlier configurations only if they ran under the same settings.
    existing_runs: Dict[str, Dict[str, Any]] = {}
    config_origins: Dict[str, Dict[str, str]] = {}
    if selected_config and question_set == "golden_only" and json_path.exists():
        try:
            previous = json.loads(json_path.read_text(encoding="utf-8"))
            previous_meta = previous["metadata"]
            if previous["dataset_size"] == len(dataset) and all(
                previous_meta.get(name) == value for name, value in comparable.items()
            ):
                existing_runs = previous["ablation_runs"]
                config_origins = previous_meta["configs"]
        except (KeyError, TypeError, ValueError):
            logger.info("Not merging with the existing report: it has no usable run details.")

    origin = {
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "commit": _current_commit(),
    }
    ablation_runs: Dict[str, Dict[str, Any]] = dict(existing_runs)
    for cfg in configs_to_run:
        res = evaluate_configuration(
            dataset=dataset,
            mode=cfg["mode"],
            use_reranker=cfg["use_reranker"],
            answerer=answer_source,
            reranker=reranker,
            judge=judge,
        )
        ablation_runs[cfg["name"]] = res
        config_origins[cfg["name"]] = origin

    # Embeddings are re-read here because a fallback may have happened during the run.
    metadata = {
        **origin, **comparable, "embeddings": embedding_label(), "configs": config_origins,
        "reranker_device": cross_encoder_device(),
    }
    if answer_source.name == "gemini":
        metadata.update(
            api_calls=answer_source.api_calls,
            cache_hits=answer_source.cache_hits,
            answer_model_versions=dict(answer_source.model_versions),
        )
    if judge:
        metadata.update(
            judge_api_calls=judge.api_calls,
            judge_cache_hits=judge.cache_hits,
            judge_model_versions=dict(judge.model_versions),
        )

    golden_count = sum(1 for q in dataset if q.get("source", "golden") == "golden")
    synthetic_count = sum(1 for q in dataset if q.get("source") == "synthetic")
    full_payload = {
        "dataset_size": len(dataset),
        "question_set": question_set,
        "doc_id": doc_id,
        "golden_count": golden_count,
        "synthetic_count": synthetic_count,
        "metadata": metadata,
        "ablation_runs": ablation_runs,
    }

    if trial or question_file is not None or question_set == "golden_only":
        json_path.write_text(json.dumps(full_payload, indent=2), encoding="utf-8")
        md_report = format_markdown_report(ablation_runs, metadata)
        md_path.write_text(md_report, encoding="utf-8")

    return full_payload


def _go_offline() -> None:
    """
    Make this process free and offline: no Gemini calls, and no database. Staying out of the
    database matters because seeding it here would replace real embeddings with offline ones.
    """
    os.environ["DISABLE_GEMINI_EMBEDDINGS"] = "1"
    os.environ["DISABLE_GEMINI_RERANKER"] = "1"
    settings = get_settings()
    settings.database_url = ""
    settings.use_embedded_pg = False


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.runner", description="Run the RAG evaluation and write a report."
    )
    parser.add_argument(
        "--answerer",
        choices=ANSWERER_NAMES,
        default="extractive",
        help="gemini: the real model (uses your API quota). extractive: free offline stand-in (default).",
    )
    parser.add_argument(
        "--reranker",
        choices=RERANKER_NAMES,
        help="Stops if the chosen one is unavailable. Default: cross-encoder with gemini, lexical with extractive.",
    )
    parser.add_argument(
        "--judge-model",
        default=DEFAULT_JUDGE_MODEL,
        help="Gemini model that scores the answers in a gemini run (default: %(default)s).",
    )
    parser.add_argument(
        "--config",
        choices=[cfg["name"] for cfg in ABLATION_CONFIGS],
        help="Run one retrieval configuration instead of all four.",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Ask Gemini again even if an answer is already stored."
    )
    parser.add_argument(
        "--questions",
        type=lambda text: [qid.strip() for qid in text.split(",") if qid.strip()],
        metavar="ID,ID",
        help="Trial run on these question ids only. Writes trial_eval_report* and leaves the main report alone.",
    )
    parser.add_argument(
        "--question-file",
        type=Path,
        metavar="PATH",
        help="Run the questions in this JSON file (for example eval/hard_questions_dev.json). "
        "Writes <file name>_eval_report* and leaves the main report alone.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show the maximum number of Gemini calls by type, then stop without making any.",
    )
    parser.add_argument("--output-dir", type=Path, help="Where to write the reports (default: eval/reports).")
    return parser


def _dry_run(args: argparse.Namespace, reranker: str) -> str:
    from eval.question_bank import get_eval_questions

    if args.question_file:
        dataset = load_question_file(args.question_file)
    else:
        dataset = _select_questions(args.questions) if args.questions else get_eval_questions()
    configs = [cfg for cfg in ABLATION_CONFIGS if args.config in (None, cfg["name"])]
    rows = max_gemini_calls(dataset, configs, reranker, args.judge_model)
    if args.answerer == "extractive":
        rows = [{**row, "calls": 0, "detail": "extractive runs are offline"} for row in rows]
    return format_call_plan(rows, len(dataset), [cfg["name"] for cfg in configs])


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    offline = args.answerer == "extractive"
    if offline and args.reranker == "gemini":
        parser.error("--reranker gemini calls the API, but the extractive answerer runs offline")
    # Go offline before anything else: loading the questions can already touch the search index.
    if offline or args.dry_run:
        _go_offline()
    if args.questions is not None and args.question_file is not None:
        parser.error("use --questions or --question-file, not both")
    if args.questions is not None:
        try:
            _select_questions(args.questions)
        except ValueError as exc:
            parser.error(str(exc))
    if args.question_file is not None:
        try:
            load_question_file(args.question_file)
        except (OSError, ValueError) as exc:
            parser.error(f"--question-file: {exc}")
    reranker = args.reranker or ("lexical" if offline else "cross-encoder")
    if args.dry_run:
        print(_dry_run(args, reranker))
        return 0
    try:
        suite = run_evaluation_suite(
            output_dir=args.output_dir,
            selected_config=args.config,
            answerer=args.answerer,
            reranker=reranker,
            seed=not offline,
            use_cache=not args.no_cache,
            judge_model=args.judge_model,
            question_ids=args.questions,
            question_file=args.question_file,
        )
    except (LLMGenerationError, EmbeddingError, RerankerUnavailableError) as exc:
        message = str(exc)
        key = (get_settings().gemini_api_key or "").strip()
        if key:
            message = message.replace(key, "***")
        print(f"Evaluation stopped, no report written: {message}", file=sys.stderr)
        return 1
    print(format_markdown_report(suite["ablation_runs"], suite.get("metadata")))
    return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    sys.exit(main())
