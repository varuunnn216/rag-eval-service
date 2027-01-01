"""
Re-judge a fixed random sample of a report's correctness verdicts with a second judge model,
and report how often the two judges agree.

    python3 -m eval.judge_spot_check

Picks up to 16 questions: up to 5 per verdict (correct, partial, wrong), with any empty
places filled from the rest. The sample depends only on the seed and the report, so every run
picks the same questions. Refusals are left out, because no model graded them.

Never sends more than 18 requests (`--max-requests`), counting every retry after a 503 or an
invalid reply. If the limit is reached or a request fails, it stops and still writes the report,
listing the questions it didn't check. Replies are cached in eval/.cache/, so a repeat costs
nothing. Writes eval/reports/judge_spot_check.json.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from app.generation.generator import LLMGenerationError
from app.retry import request_limit
from eval.cache import ResponseCache
from eval.judge import GeminiJudge

EVAL_DIR = Path(__file__).resolve().parent
REPORT_PATH = EVAL_DIR / "reports" / "latest_eval_report_gemini.json"
OUTPUT_PATH = EVAL_DIR / "reports" / "judge_spot_check.json"
SPOT_MODEL = "gemini-3.6-flash"
CONFIG = "hybrid_rrf_rerank"
MAX_REQUESTS = 18
SAMPLE_SIZE = 16
PER_VERDICT = 5
SEED = 20260101
VERDICTS = ("correct", "partial", "wrong")


def judged_questions(report: Dict[str, Any], config: str = CONFIG) -> List[Dict[str, Any]]:
    """Questions the first judge graded, leaving out refusals, which no model graded."""
    questions = report["ablation_runs"][config]["questions"]
    return [
        q for q in questions
        if not q.get("abstained") and (q.get("judge") or {}).get("correctness") in VERDICTS
    ]


def pick_sample(questions: Sequence[Dict[str, Any]], size: int = SAMPLE_SIZE, seed: int = SEED) -> List[Dict[str, Any]]:
    """Up to PER_VERDICT questions per verdict, then random others until `size`. Same input, same pick."""
    rng = random.Random(seed)
    by_id = sorted(questions, key=lambda q: q["id"])
    picked: List[Dict[str, Any]] = []
    for verdict in VERDICTS:
        group = [q for q in by_id if q["judge"]["correctness"] == verdict]
        picked += rng.sample(group, min(PER_VERDICT, len(group)))
    rest = [q for q in by_id if q not in picked]
    picked += rng.sample(rest, min(max(0, size - len(picked)), len(rest)))
    return sorted(picked[:size], key=lambda q: q["id"])


def spot_check(
    report: Dict[str, Any], judge: GeminiJudge, config: str = CONFIG, max_requests: int = MAX_REQUESTS
) -> Dict[str, Any]:
    first_model = report["metadata"].get("judge_model")
    if not first_model:
        raise ValueError("The report has no judge verdicts to check.")
    if first_model == judge.model:
        raise ValueError(f"The report was judged by {judge.model} already; choose a different model.")
    sample = pick_sample(judged_questions(report, config))
    rows = []
    not_checked: List[str] = []
    stopped: Optional[str] = None
    with request_limit(judge.model, max_requests) as requests:
        for q in sample:
            if stopped:
                not_checked.append(q["id"])
                continue
            try:
                second = judge.correctness(q["question"], q["answer"], q["expected_answer"], q.get("key_facts") or [])
            except LLMGenerationError as exc:
                stopped = (
                    f"the limit of {max_requests} requests was reached" if requests.reached
                    else f"a request failed: {str(exc)[:300]}"
                )
                not_checked.append(q["id"])
                continue
            first = q["judge"]
            rows.append({
                "id": q["id"], "category": q.get("category"), "question": q["question"], "answer": q["answer"],
                "expected_answer": q["expected_answer"],
                "first": {"model": first_model, "verdict": first["correctness"], "reason": first["correctness_reason"]},
                "second": {"model": judge.model, "verdict": second.verdict, "reason": second.reason},
                "agree": first["correctness"] == second.verdict,
            })
    agreed = sum(r["agree"] for r in rows)
    by_first_verdict = {
        v: {"agree": sum(r["agree"] for r in rows if r["first"]["verdict"] == v),
            "checked": sum(1 for r in rows if r["first"]["verdict"] == v)}
        for v in VERDICTS
    }
    return {
        "report_date": report["metadata"].get("date"), "config": config, "seed": SEED,
        "first_judge": first_model, "second_judge": judge.model,
        "requests_sent": requests.sent, "max_requests": max_requests, "cached_verdicts": judge.cache_hits,
        "sampled": len(sample), "checked": len(rows), "not_checked": not_checked, "stopped_early": stopped,
        "agreed": agreed, "by_first_verdict": by_first_verdict,
        "disagreements": [r for r in rows if not r["agree"]], "rows": rows,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", type=Path, default=REPORT_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--no-cache", action="store_true", help="Ask Gemini even for stored verdicts.")
    parser.add_argument("--max-requests", type=int, default=MAX_REQUESTS,
                        help=f"Most requests to send, retries included (default {MAX_REQUESTS}).")
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    cache = None if args.no_cache else ResponseCache(EVAL_DIR / ".cache")
    result = spot_check(report, GeminiJudge(SPOT_MODEL, cache), max_requests=args.max_requests)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{result['first_judge']} and {result['second_judge']} agree on {result['agreed']} of {result['checked']}.")
    if result["not_checked"]:
        print(f"Stopped early because {result['stopped_early']}. Not checked: {', '.join(result['not_checked'])}")
    for verdict, counts in result["by_first_verdict"].items():
        print(f"  first judge said {verdict}: {counts['agree']} of {counts['checked']} agreed")
    for row in result["disagreements"]:
        print(f"\n{row['id']}: {row['question']}\n  Answer: {row['answer']}")
        for side in ("first", "second"):
            print(f"  {row[side]['model']}: {row[side]['verdict']} ({row[side]['reason']})")
    print(f"\n{result['requests_sent']} requests sent, {result['cached_verdicts']} verdicts from the cache. Details: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
