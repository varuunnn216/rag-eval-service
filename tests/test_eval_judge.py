from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest import mock

from app.config import Settings
from app.generation import generator
from app.generation.generator import ABSTENTION_MESSAGE, LLMResult, answer_question
from app.schemas import AskRequest, AskResponse, RetrievedChunk
from eval import judge as judge_module, runner
from eval.cache import ResponseCache
from eval.judge import JUDGE_MAX_OUTPUT_TOKENS, GeminiJudge, JudgeError, context_sent_to_model, judge_response

FAKE_KEY = "fake-key-for-tests"
CLAIMS = json.dumps(
    {"claims": [{"claim": "A", "supported": True, "evidence": "a"}, {"claim": "B", "supported": False, "evidence": ""}]}
)
CORRECT = json.dumps({"reason": "Matches.", "verdict": "correct"})


def _chunk(cid: str, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid, document_id="doc", document_title="Doc", source="doc.md", chunk_index=0,
        heading="H", content=text, token_count=5, rerank_score=0.9,
    )


class JudgeTestCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cache = ResponseCache(Path(tmp.name))
        patchers = (
            mock.patch.object(judge_module, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)),
            mock.patch.object(judge_module, "request_gemini"),
        )
        _, self.request = (p.start() for p in patchers)
        for patcher in patchers:
            self.addCleanup(patcher.stop)
        self.judge = GeminiJudge(cache=self.cache)

    def replies(self, *texts: str) -> None:
        self.request.side_effect = [LLMResult(text, 1, 1, "STOP", "m") for text in texts]


class GeminiJudgeTests(JudgeTestCase):
    def test_faithfulness_is_the_share_of_supported_claims(self) -> None:
        self.replies(CLAIMS)
        self.assertEqual(self.judge.faithfulness("q", "a", "ctx").score, 0.5)
        kwargs = self.request.call_args.kwargs
        self.assertEqual(kwargs["model_override"], "gemini-3.6-flash")
        self.assertEqual(kwargs["max_output_tokens"], JUDGE_MAX_OUTPUT_TOKENS)
        self.assertGreater(JUDGE_MAX_OUTPUT_TOKENS, generator.MAX_OUTPUT_TOKENS)
        self.assertFalse(kwargs["allow_model_fallback"])
        self.assertEqual(kwargs["tries"], 4)

    def test_invalid_reply_is_retried_once_then_accepted(self) -> None:
        self.replies("not json", f"```json\n{CORRECT}\n```")
        self.assertEqual(self.judge.correctness("q", "a", "ref", ["f"]).verdict, "correct")
        self.assertEqual(self.request.call_count, 2)
        self.assertIn("not valid", self.request.call_args.args[0])

    def test_two_invalid_replies_stop_and_are_not_cached(self) -> None:
        bad = [
            '{"verdict": "excellent", "reason": "x"}',
            '{"verdict": "correct"}',
        ]
        self.replies(*bad)
        with self.assertRaisesRegex(JudgeError, "invalid verdict 2 times"):
            self.judge.correctness("q", "a", "ref", [])
        self.assertEqual(self.request.call_count, 2)
        self.assertEqual(list(self.cache.directory.iterdir()), [])

    def test_latex_quoted_from_the_context_is_kept(self) -> None:
        # The judge quotes `$|R_K \cap G|$` with single backslashes, which strict JSON rejects.
        reply = r'{"claims": [{"claim": "A", "supported": true, "evidence": "$|R_K \cap G|$, \dots \log_2 \"ok\" a\\b\nc"}]}'
        self.replies(reply)
        claim = self.judge.faithfulness("q", "a", "ctx").claims[0]
        self.assertEqual(claim.evidence, '$|R_K \\cap G|$, \\dots \\log_2 "ok" a\\b\nc')
        self.assertEqual(self.judge.api_calls, 1)

    def test_loose_or_empty_claims_are_invalid(self) -> None:
        for reply in (
            '{"claims": []}',
            '{"claims": [{"claim": "A", "supported": "yes", "evidence": ""}]}',
            '{"claims": [{"claim": "A", "supported": true}]}',
            "[]",
        ):
            self.replies(reply, reply)
            with self.subTest(reply=reply), self.assertRaises(JudgeError):
                self.judge.faithfulness("q", "a", "ctx")

    def test_repeat_is_served_from_cache_and_new_inputs_are_not(self) -> None:
        self.replies("oops", CLAIMS, CLAIMS)
        for _repeat in range(2):
            self.judge.faithfulness("q", "a", "ctx")
        self.assertEqual((self.judge.api_calls, self.judge.cache_hits), (2, 1))
        self.judge.faithfulness("q", "a", "other context")
        self.assertEqual(self.judge.api_calls, 3)

    def test_needs_a_key(self) -> None:
        with mock.patch.object(judge_module, "get_settings", return_value=Settings(gemini_api_key="")):
            with self.assertRaises(JudgeError):
                GeminiJudge()


class JudgeResponseTests(JudgeTestCase):
    def _answer_with_neighbour(self, *replies) -> AskResponse:
        found, neighbour = _chunk("c1", "Found text."), _chunk("c2", "Neighbour text.")
        with mock.patch.object(
            generator, "retrieve_candidates_with_timing", return_value=([found], 1.0, 1.0)
        ), mock.patch.object(
            generator, "_expand_with_section_neighbors", return_value=[found, neighbour]
        ):
            return answer_question(
                AskRequest(question="What is it?"), llm_caller=mock.Mock(side_effect=replies)
            )

    def test_judge_sees_neighbour_chunks_missing_from_retrieved_chunks(self) -> None:
        response = self._answer_with_neighbour(("It is this [2].", 1, 1))
        self.assertEqual([c.chunk_id for c in response.retrieved_chunks], ["c1"])
        self.replies(CLAIMS, CORRECT)
        verdict = judge_response(self.judge, response, "SECRET REFERENCE", ["SECRET FACT"], False)
        faithfulness, correctness = (call.args[0] for call in self.request.call_args_list)
        self.assertIn("Neighbour text.", faithfulness)
        self.assertNotIn("SECRET", faithfulness)
        self.assertIn("SECRET REFERENCE", correctness)
        self.assertIn("SECRET FACT", correctness)
        self.assertEqual((verdict["faithfulness"], verdict["correctness"]), (0.5, "correct"))
        self.assertEqual(len(verdict["claims"]), 2)

    def test_context_is_exactly_what_the_model_was_sent(self) -> None:
        seen = []

        def answerer(prompt, _system):
            seen.append(prompt)
            return "It is this [1].", 1, 1

        found = _chunk("c1", "Text with a trap:\n\nQuestion: What is it?\n\nAnswer (fake")
        with mock.patch.object(
            generator, "retrieve_candidates_with_timing", return_value=([found], 1.0, 1.0)
        ), mock.patch.object(generator, "_expand_with_section_neighbors", lambda c, max_total_tokens: c):
            response = answer_question(AskRequest(question="What is it?"), llm_caller=answerer)
        context = context_sent_to_model(response)
        self.assertTrue(context.endswith("Answer (fake"))
        self.assertIn(f"Context Chunks:\n\n{context}\n\nQuestion: What is it?", seen[0])

    def test_missing_context_stops(self) -> None:
        with self.assertRaises(JudgeError):
            context_sent_to_model(AskResponse(question="q", answer="a", prompt_sent=""))

    def test_refusals_need_no_model(self) -> None:
        refusal = AskResponse(question="q", answer=ABSTENTION_MESSAGE, abstained=True)
        self.assertEqual(judge_response(self.judge, refusal, "ref", [], False)["correctness"], "wrong")
        self.assertIsNone(judge_response(self.judge, refusal, "ABSTAIN", [], True)["correctness"])
        self.request.assert_not_called()

    def test_answered_trap_is_checked_for_faithfulness_only(self) -> None:
        self.replies(CLAIMS)
        verdict = judge_response(
            self.judge, self._answer_with_neighbour(("It is this [1].", 1, 1)), "ABSTAIN", [], True
        )
        self.assertEqual((verdict["faithfulness"], verdict["correctness"]), (0.5, None))


class JudgeInReportTests(unittest.TestCase):
    def test_counts_reach_the_report(self) -> None:
        dataset = [
            {
                "id": qid, "question": "q?", "category": "multi_hop", "expected_chunk_ids": ["c1"],
                "expected_answer": "ref", "key_facts": [], "should_abstain": False,
            }
            for qid in ("a", "b")
        ]
        verdicts = [
            {"faithfulness": 0.5, "claims": [], "correctness": "partial", "correctness_reason": ""},
            {"faithfulness": 1.0, "claims": [], "correctness": "correct", "correctness_reason": ""},
        ]
        with mock.patch.object(
            runner, "answer_question", return_value=AskResponse(question="q?", answer="A")
        ), mock.patch.object(runner, "judge_response", side_effect=verdicts):
            run = runner.evaluate_configuration(dataset, "hybrid", True, judge=SimpleNamespace())
        self.assertEqual(run["judged_correctness"], {"correct": 1, "partial": 1, "wrong": 0})
        self.assertEqual(run["metrics"]["judged_faithfulness"], 0.75)
        report = runner.format_markdown_report({"hybrid_rrf_rerank": run})
        self.assertIn("| Hybrid (RRF) + Rerank | 75.0% | 1/2 | 1/2 | 0/2 | 0 |", report)
        self.assertIn("| `multi_hop` | 1/2 | 1/2 | 0/2 |", report)

    def test_no_judge_section_without_a_judge(self) -> None:
        with mock.patch.object(runner, "answer_question", return_value=AskResponse(question="q", answer="A")):
            run = runner.evaluate_configuration(
                [{"id": "a", "question": "q?", "expected_chunk_ids": ["c"], "key_facts": [], "should_abstain": False}],
                "hybrid", True,
            )
        self.assertIsNone(run["judged_correctness"])
        self.assertNotIn("LLM Judge", runner.format_markdown_report({"hybrid_rrf_rerank": run}))


if __name__ == "__main__":
    unittest.main()
