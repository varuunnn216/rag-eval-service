"""Offline checks for eval.judge_spot_check: the sample, the call limit and the agreement count."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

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
    model = spot.SPOT_MODEL

    def __init__(self, answers=None, calls_per_question: int = 1) -> None:
        self.answers = answers or {}
        self.calls_per_question = calls_per_question
        self.api_calls = 0
        self.asked = []

    def correctness(self, question, answer, expected_answer, key_facts):
        self.api_calls += self.calls_per_question
        qid = question.split()[-1]
        self.asked.append(qid)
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
        self.assertEqual(result["not_checked_call_limit"], [])
        self.assertLessEqual(result["api_calls"], spot.MAX_CALLS)
        asked = set(judge.asked)
        expected_disagree = {q for q in asked if q.startswith(("p", "w"))} - {"p00", "w00"}
        self.assertEqual({r["id"] for r in result["disagreements"]}, expected_disagree)
        self.assertEqual(result["agreed"], 16 - len(expected_disagree))
        row = result["disagreements"][0]
        self.assertEqual(row["first"]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(row["second"]["model"], spot.SPOT_MODEL)

    def test_never_more_than_18_calls(self) -> None:
        # One call each: 16 calls, and every question checked.
        judge = FakeJudge()
        self.assertEqual((spot.spot_check(report(QUESTIONS), judge)["checked"], judge.api_calls), (16, 16))
        # Every reply repeated: 9 questions use 18 calls, and the other 7 are listed as not checked.
        judge = FakeJudge(calls_per_question=2)
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual((result["checked"], judge.api_calls, len(result["not_checked_call_limit"])), (9, 18, 7))

    def test_stops_before_a_question_could_pass_the_limit(self) -> None:
        # After 17 calls, one more question could need 2 more and reach 19, so it isn't asked.
        judge = FakeJudge()
        judge.api_calls = 17
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual((result["checked"], judge.api_calls), (0, 17))

    def test_needs_a_different_first_judge(self) -> None:
        with self.assertRaisesRegex(ValueError, "already"):
            spot.spot_check(report(QUESTIONS, judge_model=spot.SPOT_MODEL), FakeJudge())
        with self.assertRaisesRegex(ValueError, "no judge"):
            spot.spot_check(report(QUESTIONS, judge_model=None), FakeJudge())


if __name__ == "__main__":
    unittest.main()
