"""Offline checks for eval.judge_check: its inputs are real, and its pass rule is applied right."""

from __future__ import annotations

from types import SimpleNamespace
import unittest

from eval import judge_check
from eval.judge import ClaimVerdict
from eval.question_bank import load_golden_questions


class FakeJudge:
    """Gives the expected verdict everywhere except where told otherwise."""

    model = "fake"

    def __init__(self, verdicts=None, supported_false_claims=()) -> None:
        self.verdicts = list(verdicts or [case[2] for case in judge_check.CORRECTNESS_CASES])
        self.supported_false_claims = set(supported_false_claims)
        self.api_calls = 0

    def correctness(self, question, answer, expected_answer, key_facts):
        self.api_calls += 1
        return SimpleNamespace(verdict=self.verdicts.pop(0), reason="r")

    def faithfulness(self, question, answer, context):
        self.api_calls += 1
        return SimpleNamespace(claims=[
            ClaimVerdict(claim=answer, supported=answer in self.supported_false_claims, evidence="e")
        ])


class InputsTests(unittest.TestCase):
    def test_questions_and_passages_are_real(self) -> None:
        questions = {q["id"]: q for q in load_golden_questions()}
        chunks = judge_check.corpus_chunks()
        for qid, *_ in judge_check.CORRECTNESS_CASES + judge_check.FAITHFULNESS_CASES:
            self.assertIn(qid, questions)
        self.assertEqual(questions["q56"]["expected_answer"], "ABSTAIN")
        contexts = {qid: judge_check.context_for(ids, chunks) for qid, _a, _m, ids in judge_check.FAITHFULNESS_CASES}
        self.assertIn("16", contexts["q02"])
        self.assertIn("70 degrees", contexts["q63"])
        self.assertIn("Nimbus Volt", contexts["q56"])
        for qid, _answer, marker, _ids in judge_check.FAITHFULNESS_CASES:
            self.assertNotIn(marker.lower(), contexts[qid].lower().replace("[1]", ""), qid)

    def test_twelve_cases(self) -> None:
        self.assertEqual(len(judge_check.CORRECTNESS_CASES) + len(judge_check.FAITHFULNESS_CASES), 12)


class PassRuleTests(unittest.TestCase):
    def run_with(self, judge: FakeJudge) -> dict:
        return judge_check.run_check(judge, log=lambda _line: None)["summary"]

    def test_all_matching_passes(self) -> None:
        judge = FakeJudge()
        self.assertEqual(self.run_with(judge)["matches"], 12)
        self.assertTrue(self.run_with(FakeJudge())["passed"])
        self.assertEqual(judge.api_calls, 12)

    def test_one_partial_mismatch_still_passes(self) -> None:
        verdicts = [case[2] for case in judge_check.CORRECTNESS_CASES]
        verdicts[1] = "wrong"
        summary = self.run_with(FakeJudge(verdicts))
        self.assertEqual(summary["matches"], 11)
        self.assertTrue(summary["passed"])

    def test_wrong_answer_graded_correct_fails(self) -> None:
        verdicts = [case[2] for case in judge_check.CORRECTNESS_CASES]
        verdicts[2] = "correct"
        summary = self.run_with(FakeJudge(verdicts))
        self.assertEqual((summary["matches"], summary["wrong_graded_correct"]), (11, 1))
        self.assertFalse(summary["passed"])

    def test_missed_false_claim_fails(self) -> None:
        summary = self.run_with(FakeJudge(supported_false_claims={"Helmet rental costs ₹50."}))
        self.assertEqual((summary["matches"], summary["false_claims_caught"]), (11, 2))
        self.assertFalse(summary["passed"])

    def test_false_claim_must_be_found_and_unsupported(self) -> None:
        claim = lambda text, ok: {"claim": text, "supported": ok}
        self.assertTrue(judge_check.false_claim_caught([claim("m is 16", True), claim("Set in 2015", False)], "2015"))
        self.assertFalse(judge_check.false_claim_caught([claim("m is 16", True)], "2015"))
        self.assertFalse(judge_check.false_claim_caught([claim("Set in 2015", True)], "2015"))


if __name__ == "__main__":
    unittest.main()
