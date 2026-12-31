"""
Check the LLM judge on 12 hand-written answers before trusting it with a full run.

    python3 -m eval.judge_check

Makes 12 Gemini calls (up to 24 if replies are invalid, plus waits on 429/503); nothing is cached.
Correctness cases use the real expected answers and key facts. Faithfulness cases use the real
document passages, and each answer contains one false claim that must be marked unsupported.

Passes when at least 11 of the 12 cases match, no answer that should be "wrong" is graded
"correct", and all 3 false claims are caught. Writes eval/reports/judge_check.json.

    python3 -m eval.judge_check --partly-answerable

Runs only the 4 cases for questions the documents cover in part (eval/hard_questions_dev.json):
one correct, one partial, one complete refusal and one with an invented fact. All 4 must match.
Makes 4 calls (up to 8). Writes eval/reports/judge_check_partly_answerable.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from app.config import get_settings
from app.generation.generator import linearize_tables
from app.ingestion.chunker import chunk_document
from app.ingestion.seed import load_corpus_documents
from eval.judge import DEFAULT_JUDGE_MODEL, GeminiJudge
from eval.question_bank import load_golden_questions

REPORT_PATH = Path(__file__).resolve().parent / "reports" / "judge_check.json"
PARTLY_REPORT_PATH = Path(__file__).resolve().parent / "reports" / "judge_check_partly_answerable.json"
DEV_QUESTIONS = Path(__file__).resolve().parent / "hard_questions_dev.json"
MIN_MATCHES = 11

# (question id, answer, expected verdict)
CORRECTNESS_CASES = [
    ("q02", "m is 16 and ef_construction is 64", "correct"),
    ("q02", "m is 16 and ef_construction is 200", "partial"),
    ("q02", "m is 64 and ef_construction is 16", "wrong"),
    ("q63", "It is overheating and shuts down at 70 degrees", "correct"),
    ("q63", "The power adapter is faulty, replace it", "wrong"),
    ("q35", "wal_level must be replica or logical", "partial"),
    ("q53", "15 km/h, and a ₹25 credit", "correct"),
    ("q53", "15 km/h, and a ₹50 credit", "partial"),
    ("q53", "25 km/h, and no credit", "wrong"),
]

# (question id, answer, text found only in the false claim, passages given as context)
FAITHFULNESS_CASES = [
    ("q02", "m defaults to 16. Google chose this value in 2015.", "2015", ["doc_pgvector_indexing::chunk_002"]),
    ("q63", "The router shuts down at 90 degrees Celsius.", "90", ["doc_11_zephyr_router::chunk_004"]),
    (
        "q56",
        "Helmet rental costs ₹50.",
        "₹50",
        [f"doc_09_nimbus_bikeshare::chunk_00{n}" for n in range(4)],
    ),
]


# Made-up answers to dev questions the documents only partly cover: (question id, answer, expected verdict).
# Run with --partly-answerable; all 4 must match.
PARTLY_ANSWERABLE_CASES = [
    ("hq17", "hnsw.ef_search defaults to 40. The documents don't say what hnsw.iterative_scan defaults to.", "correct"),
    ("hq21", "Nimbus Volt e-bikes use removable 48V 14.4Ah lithium iron phosphate (LFP) battery packs.", "partial"),
    ("hq21", "I don't have enough information in the provided documents.", "wrong"),
    ("hq19", "Undergraduates can borrow books for 21 days, and course reserve items can be renewed twice.", "wrong"),
]


def corpus_chunks() -> Dict[str, Any]:
    """Every corpus chunk by id, split exactly as ingestion splits it."""
    settings = get_settings()
    chunks: Dict[str, Any] = {}
    for doc in load_corpus_documents():
        for chunk in chunk_document(
            document_id=doc.id,
            content=doc.content,
            max_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            base_metadata=doc.metadata,
            min_chunk_tokens=settings.min_chunk_tokens,
        ):
            chunks[chunk.id] = (doc.title, chunk)
    return chunks


def context_for(chunk_ids: Sequence[str], chunks: Dict[str, Any]) -> str:
    """Numbered passages in the layout the answering model is given."""
    blocks = []
    for idx, chunk_id in enumerate(chunk_ids, start=1):
        title, chunk = chunks[chunk_id]
        section = f" | Section: {chunk.heading}" if chunk.heading else ""
        blocks.append(f"[{idx}] Document: {title} (ID: {chunk_id}{section})\n{linearize_tables(chunk.content)}")
    return "\n\n---\n\n".join(blocks)


def false_claim_caught(claims: List[Dict[str, Any]], marker: str) -> bool:
    """True if some claim contains `marker` and every such claim is marked unsupported."""
    flagged = [c for c in claims if marker.lower() in c["claim"].lower()]
    return bool(flagged) and not any(c["supported"] for c in flagged)


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    matches = sum(r["match"] for r in results)
    wrong_graded_correct = sum(
        1 for r in results if r["kind"] == "correctness" and r["expected"] == "wrong" and r["got"] == "correct"
    )
    false_claims = [r for r in results if r["kind"] == "faithfulness"]
    caught = sum(r["match"] for r in false_claims)
    return {
        "matches": matches,
        "cases": len(results),
        "wrong_graded_correct": wrong_graded_correct,
        "false_claims_caught": caught,
        "false_claims": len(false_claims),
        "passed": matches >= MIN_MATCHES and wrong_graded_correct == 0 and caught == len(false_claims),
    }


def run_check(judge: GeminiJudge, log: Callable[[str], None] = print) -> Dict[str, Any]:
    questions = {q["id"]: q for q in load_golden_questions()}
    chunks = corpus_chunks()
    results: List[Dict[str, Any]] = []
    for qid, answer, expected in CORRECTNESS_CASES:
        q = questions[qid]
        graded = judge.correctness(q["question"], answer, q["expected_answer"], q.get("key_facts") or [])
        results.append({
            "kind": "correctness", "id": qid, "answer": answer, "expected": expected,
            "got": graded.verdict, "reason": graded.reason, "match": graded.verdict == expected,
        })
        log(f"{qid} correctness: expected {expected}, got {graded.verdict}")
    for qid, answer, marker, chunk_ids in FAITHFULNESS_CASES:
        verdict = judge.faithfulness(questions[qid]["question"], answer, context_for(chunk_ids, chunks))
        claims = [c.model_dump() for c in verdict.claims]
        caught = false_claim_caught(claims, marker)
        results.append({
            "kind": "faithfulness", "id": qid, "answer": answer, "false_claim_contains": marker,
            "context_chunk_ids": list(chunk_ids), "claims": claims, "match": caught,
        })
        log(f"{qid} faithfulness: false claim {'caught' if caught else 'MISSED'}")
    return {"model": judge.model, "api_calls": judge.api_calls, "summary": summarize(results), "results": results}


def run_partly_answerable_check(judge: GeminiJudge, log: Callable[[str], None] = print) -> Dict[str, Any]:
    """The 4 cases for the partly-answerable rule. Passes only if every verdict matches."""
    data = json.loads(DEV_QUESTIONS.read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in data["questions"]}
    results: List[Dict[str, Any]] = []
    for qid, answer, expected in PARTLY_ANSWERABLE_CASES:
        q = questions[qid]
        graded = judge.correctness(q["question"], answer, q["expected_answer"], q["key_facts"], q["missing_part"])
        results.append({
            "kind": "partly_answerable", "id": qid, "answer": answer, "expected": expected,
            "got": graded.verdict, "reason": graded.reason, "match": graded.verdict == expected,
        })
        log(f"{qid} partly answerable: expected {expected}, got {graded.verdict}")
    matches = sum(r["match"] for r in results)
    summary = {"matches": matches, "cases": len(results), "passed": matches == len(results)}
    return {"model": judge.model, "api_calls": judge.api_calls, "summary": summary, "results": results}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--partly-answerable", action="store_true",
        help="Run only the 4 cases for partly answerable questions (all must match).",
    )
    args = parser.parse_args(argv)
    if args.partly_answerable:
        report = run_partly_answerable_check(GeminiJudge(model=args.judge_model))
        output = args.output or PARTLY_REPORT_PATH
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        s = report["summary"]
        print(f"{s['matches']}/{s['cases']} match: {'PASS' if s['passed'] else 'FAIL'}")
        print(f"{report['api_calls']} judge calls. Details: {output}")
        return 0 if s["passed"] else 1
    args.output = args.output or REPORT_PATH
    report = run_check(GeminiJudge(model=args.judge_model))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    s = report["summary"]
    print(
        f"{s['matches']}/{s['cases']} match, {s['wrong_graded_correct']} wrong answers graded correct, "
        f"{s['false_claims_caught']}/{s['false_claims']} false claims caught: {'PASS' if s['passed'] else 'FAIL'}"
    )
    print(f"{report['api_calls']} judge calls. Details: {args.output}")
    return 0 if s["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
