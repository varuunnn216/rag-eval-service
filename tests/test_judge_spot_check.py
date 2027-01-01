"""Offline checks for eval.judge_spot_check: the sample, the request limit and the agreement count."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from app import retry
from app.generation.generator import LLMGenerationError
from eval import judge_spot_check as spot


def question(qid: str, verdict, abstained: bool = False) -> dict:
    return {
        "id": qid, "category": "c", "question": f"question {qid}", "answer": f"answer {qid}",
        "expected_answer": "ref", "key_facts": ["k"], "abstained": abstained,
        "judge": {"correctness": verdict, "correctness_reason": f"first says {verdict}"},
    }


def report(questions, judge_model="gemini-3.5-flash-lite") -> dict:
    return {
        "metadata": {"judge_model": judge_model, "date": "d"},
        "ablation_runs": {spot.CONFIG: {"questions": questions}},
    }


class FakeJudge:
    """Sends its requests through `wait_for_turn`, as the real request code does, without a network."""

    model = spot.SPOT_MODEL
    cache_hits = 0

    def __init__(self, answers=None, requests_per_question: int = 1, fail_on=None) -> None:
        self.answers = answers or {}
        self.requests_per_question = requests_per_question
        self.fail_on = fail_on or {}
        self.asked = []

    def correctness(self, question, answer, expected_answer, key_facts):
        qid = question.split()[-1]
        self.asked.append(qid)
        for _ in range(self.requests_per_question):  # a 503 retried, or an invalid reply repeated
            try:
                retry.wait_for_turn(self.model)
            except retry.RequestLimitReached as exc:
                raise LLMGenerationError(f"Gemini SDK call failed ({self.model}): {exc}") from exc
        if qid in self.fail_on:
            raise LLMGenerationError(self.fail_on[qid])
        return SimpleNamespace(verdict=self.answers.get(qid, "correct"), reason="second")


QUESTIONS = (
    [question(f"c{n:02d}", "correct") for n in range(20)]
    + [question(f"p{n:02d}", "partial") for n in range(7)]
    + [question(f"w{n:02d}", "wrong") for n in range(2)]
    + [question("r00", "wrong", abstained=True), question("u00", None)]
)


class SampleTests(unittest.TestCase):
    def test_sample_is_fixed_covers_every_verdict_and_skips_refusals(self) -> None:
        sample = spot.pick_sample(spot.judged_questions(report(QUESTIONS)))
        self.assertEqual(sample, spot.pick_sample(spot.judged_questions(report(list(reversed(QUESTIONS))))))
        verdicts = [q["judge"]["correctness"] for q in sample]
        self.assertEqual(len(sample), 16)
        # 5 correct, 5 partial and both wrongs, then 4 more at random from the rest.
        self.assertEqual(verdicts.count("wrong"), 2)
        self.assertGreaterEqual(verdicts.count("partial"), 5)
        self.assertGreaterEqual(verdicts.count("correct"), 5)
        self.assertNotIn("r00", [q["id"] for q in sample])
        self.assertNotIn("u00", [q["id"] for q in sample])

    def test_small_report_uses_what_there_is(self) -> None:
        self.assertEqual(len(spot.pick_sample([question("c1", "correct"), question("w1", "wrong")])), 2)


class SpotCheckTests(unittest.TestCase):
    def test_sample_caps_each_verdict_at_five(self) -> None:
        many = [question(f"{v[0]}{n:02d}", v) for v in spot.VERDICTS for n in range(8)]
        verdicts = [q["judge"]["correctness"] for q in spot.pick_sample(many)]
        self.assertEqual(len(verdicts), 16)
        self.assertTrue(all(verdicts.count(v) >= 5 for v in spot.VERDICTS))
        self.assertEqual(sorted(verdicts.count(v) for v in spot.VERDICTS), [5, 5, 6])

    def test_agreement_and_disagreements(self) -> None:
        judge = FakeJudge({"p00": "partial", "p01": "wrong", "w00": "wrong", "w01": "partial"})
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual((result["sampled"], result["checked"]), (16, 16))
        self.assertEqual(result["not_checked"], [])
        self.assertLessEqual(result["requests_sent"], spot.MAX_REQUESTS)
        asked = set(judge.asked)
        expected_disagree = {q for q in asked if q.startswith(("p", "w"))} - {"p00", "w00"}
        self.assertEqual({r["id"] for r in result["disagreements"]}, expected_disagree)
        self.assertEqual(result["agreed"], 16 - len(expected_disagree))
        row = result["disagreements"][0]
        self.assertEqual(row["first"]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(row["second"]["model"], spot.SPOT_MODEL)

    def test_never_more_than_18_requests_counting_retries(self) -> None:
        # One request each: 16 requests, and every question checked.
        judge = FakeJudge()
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual((result["checked"], result["requests_sent"], result["stopped_early"]), (16, 16, None))
        # Three requests each, as after two 503s: 6 questions use 18; the 7th is stopped before
        # its first request, and the rest are listed as not checked.
        judge = FakeJudge(requests_per_question=3)
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual((result["checked"], result["requests_sent"], len(result["not_checked"])), (6, 18, 10))
        self.assertIn("limit of 18 requests", result["stopped_early"])
        self.assertEqual(len(judge.asked), 7)

    def test_limit_can_be_lowered_and_is_released_afterwards(self) -> None:
        result = spot.spot_check(report(QUESTIONS), FakeJudge(requests_per_question=2), max_requests=2)
        self.assertEqual((result["checked"], result["requests_sent"], result["max_requests"]), (1, 2, 2))
        retry.wait_for_turn(spot.SPOT_MODEL)  # no limit is left behind

    def test_a_failed_request_stops_but_keeps_what_it_has(self) -> None:
        sample_ids = [q["id"] for q in spot.pick_sample(spot.judged_questions(report(QUESTIONS)))]
        judge = FakeJudge(fail_on={sample_ids[3]: "Gemini returned 429: PerDay quota"})
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual(result["checked"], 3)
        self.assertEqual(result["not_checked"], sample_ids[3:])
        self.assertIn("PerDay", result["stopped_early"])

    def test_main_writes_the_report_when_it_stops_early(self) -> None:
        import json, tempfile
        from pathlib import Path
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            source, out = Path(tmp) / "r.json", Path(tmp) / "out.json"
            source.write_text(json.dumps(report(QUESTIONS)))
            with mock.patch.object(spot, "GeminiJudge", lambda model, cache: FakeJudge(requests_per_question=2)):
                self.assertEqual(spot.main(["--report", str(source), "--output", str(out), "--max-requests", "5"]), 0)
            written = json.loads(out.read_text())
        self.assertEqual((written["checked"], written["requests_sent"], len(written["not_checked"])), (2, 5, 14))

    def test_needs_a_different_first_judge(self) -> None:
        with self.assertRaisesRegex(ValueError, "already"):
            spot.spot_check(report(QUESTIONS, judge_model=spot.SPOT_MODEL), FakeJudge())
        with self.assertRaisesRegex(ValueError, "no judge"):
            spot.spot_check(report(QUESTIONS, judge_model=None), FakeJudge())


if __name__ == "__main__":
    unittest.main()
