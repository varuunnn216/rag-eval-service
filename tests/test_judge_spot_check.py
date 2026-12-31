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
    + [question(f"p{n:02d}", "partial") for n in range(5)]
    + [question(f"w{n:02d}", "wrong") for n in range(2)]
    + [question("r00", "wrong", abstained=True), question("u00", None)]
)


class SampleTests(unittest.TestCase):
    def test_sample_is_fixed_covers_every_verdict_and_skips_refusals(self) -> None:
        sample = spot.pick_sample(spot.judged_questions(report(QUESTIONS)))
        self.assertEqual(sample, spot.pick_sample(spot.judged_questions(report(list(reversed(QUESTIONS))))))
        verdicts = [q["judge"]["correctness"] for q in sample]
        self.assertEqual(len(sample), 9)
        self.assertEqual((verdicts.count("partial"), verdicts.count("wrong")), (3, 2))
        self.assertNotIn("r00", [q["id"] for q in sample])
        self.assertNotIn("u00", [q["id"] for q in sample])

    def test_small_report_uses_what_there_is(self) -> None:
        self.assertEqual(len(spot.pick_sample([question("c1", "correct"), question("w1", "wrong")])), 2)


class SpotCheckTests(unittest.TestCase):
    def test_agreement_and_disagreements(self) -> None:
        judge = FakeJudge({"p00": "partial", "p01": "wrong", "w00": "wrong", "w01": "partial"})
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual(result["checked"], 9)
        self.assertLessEqual(result["api_calls"], spot.MAX_CALLS)
        asked = set(judge.asked)
        expected_disagree = {q for q in asked if q.startswith(("p", "w"))} - {"p00", "w00"}
        self.assertEqual({r["id"] for r in result["disagreements"]}, expected_disagree)
        self.assertEqual(result["agreed"], 9 - len(expected_disagree))
        row = result["disagreements"][0]
        self.assertEqual(row["first"]["model"], "gemini-3.5-flash-lite")
        self.assertEqual(row["second"]["model"], spot.SPOT_MODEL)

    def test_never_more_than_18_calls(self) -> None:
        judge = FakeJudge(calls_per_question=2)
        result = spot.spot_check(report(QUESTIONS), judge)
        self.assertEqual((result["checked"], judge.api_calls), (9, 18))

    def test_needs_a_different_first_judge(self) -> None:
        with self.assertRaisesRegex(ValueError, "already"):
            spot.spot_check(report(QUESTIONS, judge_model=spot.SPOT_MODEL), FakeJudge())
        with self.assertRaisesRegex(ValueError, "no judge"):
            spot.spot_check(report(QUESTIONS, judge_model=None), FakeJudge())


if __name__ == "__main__":
    unittest.main()
