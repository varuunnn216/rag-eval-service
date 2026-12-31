from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from app.config import Settings
from app.generation import generator
from app.generation.generator import ABSTENTION_MESSAGE, LLMGenerationError, LLMResult, answer_question
from app.schemas import AskRequest, AskResponse, RetrievedChunk
from eval import answerers, runner
from eval.cache import ResponseCache

FAKE_KEY = "fake-key-for-tests"
KEY_PARTS = dict(model="m", system_prompt="s", temperature=0.0, max_output_tokens=300, prompt="p")


class ResponseCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "cache"
        self.cache = ResponseCache(self.dir)

    def test_every_input_changes_the_key(self) -> None:
        base = ResponseCache.key(**KEY_PARTS)
        self.assertEqual(base, ResponseCache.key(**{**KEY_PARTS, "temperature": 0}))
        changes = dict(model="m2", system_prompt="s2", temperature=0.5, max_output_tokens=600, prompt="p2")
        for name, value in changes.items():
            with self.subTest(changed=name):
                self.assertNotEqual(base, ResponseCache.key(**{**KEY_PARTS, name: value}))

    def test_round_trip_and_unreadable_entries(self) -> None:
        self.assertIsNone(self.cache.get("k"))
        self.cache.put("k", {"text": "héllo"})
        self.assertEqual(self.cache.get("k")["text"], "héllo")
        (self.dir / "k.json").write_text('{"text": "cut', encoding="utf-8")
        self.assertIsNone(self.cache.get("k"))
        self.assertEqual([p.name for p in self.dir.iterdir()], ["k.json"])

    def _answerer(self, reply) -> tuple:
        settings = mock.patch.object(answerers, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY))
        request = mock.patch.object(answerers, "request_gemini", side_effect=reply)
        settings.start(), self.addCleanup(settings.stop)
        self.addCleanup(request.stop)
        return answerers.GeminiAnswerer(cache=self.cache), request.start()

    def test_second_call_is_free_and_keeps_the_cut_off_flag(self) -> None:
        answerer, request = self._answerer([LLMResult("Half an ans", 10, 300, "MAX_TOKENS", "m")])
        first, second = answerer("p", "s"), answerer("p", "s")
        self.assertEqual(first, second)
        self.assertTrue(second.truncated)
        self.assertEqual(request.call_count, 1)
        self.assertEqual((answerer.api_calls, answerer.cache_hits), (1, 1))

    def test_failures_and_empty_answers_are_not_stored(self) -> None:
        answerer, _ = self._answerer([LLMGenerationError("down"), LLMResult("", 1, 0, "SAFETY")])
        for _attempt in range(2):
            with self.assertRaises(LLMGenerationError):
                answerer("p", "s")
        self.assertFalse(self.dir.exists())

    def test_stored_entry_has_no_api_key(self) -> None:
        answerer, _ = self._answerer([LLMResult("Answer", 1, 1, "STOP", "m")])
        answerer("p", "s")
        self.assertNotIn(FAKE_KEY, next(self.dir.iterdir()).read_text(encoding="utf-8"))


class TruncationTests(unittest.TestCase):
    def _ask(self, *replies) -> AskResponse:
        chunks = [
            RetrievedChunk(
                chunk_id=f"doc::chunk_{n:03d}", document_id="doc", document_title="Doc", source="doc.md",
                chunk_index=n, heading="H", content=f"Fact {n} concerns topic{n}.", rerank_score=score,
            )
            for n, score in ((1, 0.9), (2, 0.3))
        ]
        with mock.patch.object(
            generator, "retrieve_candidates_with_timing", return_value=(chunks, 1.0, 1.0)
        ), mock.patch.object(generator, "_expand_with_section_neighbors", lambda c, max_total_tokens: c):
            return answer_question(AskRequest(question="What is it?"), llm_caller=mock.Mock(side_effect=replies))

    def test_flag_follows_the_reply_that_was_used(self) -> None:
        refusal = LLMResult(ABSTENTION_MESSAGE, 1, 1, "STOP")
        cut = LLMResult("Fact 1 [1].", 1, 300, "MAX_TOKENS")
        self.assertTrue(self._ask(cut).answer_truncated)
        self.assertTrue(self._ask(refusal, cut).answer_truncated)
        self.assertFalse(self._ask(LLMResult("Fact 1 [1].", 1, 5, "STOP")).answer_truncated)
        self.assertFalse(self._ask(("Fact 1 [1].", 1, 5)).answer_truncated)

    def test_finish_reason_is_read_from_the_sdk_response(self) -> None:
        response = SimpleNamespace(
            text="Half", usage_metadata=None,
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(name="MAX_TOKENS"))],
        )
        client = mock.Mock()
        client.models.generate_content.return_value = response
        with mock.patch.object(
            generator, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)
        ), mock.patch("google.genai.Client", return_value=client):
            self.assertTrue(generator.request_gemini("p", "s").truncated)


def _question(qid: str, should_abstain: bool = False) -> dict:
    return {
        "id": qid, "question": f"{qid}?", "expected_chunk_ids": [] if should_abstain else ["c1"],
        "key_facts": [], "should_abstain": should_abstain,
    }


def _response(abstained: bool, truncated: bool = False) -> AskResponse:
    return AskResponse(
        question="q", answer=ABSTENTION_MESSAGE if abstained else "Unsupported words", abstained=abstained,
        answer_truncated=truncated, effective_settings={"reranker_used": "lexical"},
    )


class FaithfulnessAndRefusalTests(unittest.TestCase):
    def _evaluate(self, dataset, responses) -> dict:
        with mock.patch.object(runner, "answer_question", side_effect=responses):
            return runner.evaluate_configuration(dataset, "hybrid", True)

    def test_refusals_do_not_raise_faithfulness(self) -> None:
        run = self._evaluate(
            [_question("a"), _question("b"), _question("trap", should_abstain=True)],
            [_response(False, truncated=True), _response(True), _response(True)],
        )
        # The only real answer has no citations, so it scores 0; refusals used to add 1.0 each.
        self.assertEqual(run["metrics"]["faithfulness"], 0.0)
        self.assertEqual(run["answered_questions"], 1)
        self.assertEqual(run["wrong_refusals"], 1)
        self.assertEqual(run["metrics"]["wrong_refusal_rate"], 0.5)
        self.assertEqual(run["truncated_answers"], 1)
        self.assertEqual(run["rerankers_used"], {"lexical": 3})
        self.assertEqual([q["faithfulness"] for q in run["questions"]], [0.0, None, None])

    def test_all_refused_has_no_faithfulness_score(self) -> None:
        run = self._evaluate([_question("a")], [_response(True)])
        self.assertIsNone(run["metrics"]["faithfulness"])
        self.assertIn("| N/A | 1/1 |", runner.format_markdown_report({"hybrid_rrf_rerank": run}))


class ReportTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for patcher in (
            mock.patch("eval.question_bank.get_eval_questions", return_value=[_question("a")]),
            mock.patch.object(runner, "answer_question", return_value=_response(False, truncated=True)),
            mock.patch.object(runner, "_current_commit", return_value="abc123"),
            mock.patch.object(runner, "_search_backend", return_value="in-memory"),
            mock.patch.object(runner, "embedding_label", return_value="offline-hash"),
            mock.patch(
                "app.ingestion.service.list_documents", return_value=[{"chunk_count": 5}, {"chunk_count": 2}]
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _run(self, config: str, reranker: str = "lexical", **kwargs) -> dict:
        return runner.run_evaluation_suite(
            output_dir=self.dir, selected_config=config, reranker=reranker, seed=False, **kwargs
        )

    def test_report_records_how_it_was_made(self) -> None:
        self._run("hybrid_rrf_rerank")
        payload = json.loads((self.dir / "latest_eval_report.json").read_text(encoding="utf-8"))
        meta = payload["metadata"]
        self.assertEqual(meta["answer_model"], "extractive-stand-in")
        self.assertIsNone(meta["judge_model"])
        self.assertEqual((meta["corpus_documents"], meta["corpus_chunks"]), (2, 7))
        self.assertEqual(meta["commit"], "abc123")
        self.assertTrue(meta["date"])
        report = (self.dir / "latest_eval_report.md").read_text(encoding="utf-8")
        for text in ("extractive stand-in", "abc123", "7 chunks", "lexical (1)", "Cut off by the 300-token limit: `a`"):
            self.assertIn(text, report)

    def test_gemini_report_is_a_separate_file(self) -> None:
        with mock.patch.object(
            answerers, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)
        ), mock.patch(
            "eval.judge.get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)
        ), mock.patch.object(
            runner,
            "judge_response",
            return_value={"faithfulness": 1.0, "claims": [], "correctness": "correct", "correctness_reason": ""},
        ), mock.patch.object(runner, "env_flag", return_value=False):
            self._run("sparse_only", answerer="gemini")
        self.assertEqual(
            sorted(p.name for p in self.dir.iterdir()),
            ["latest_eval_report_gemini.json", "latest_eval_report_gemini.md"],
        )
        report = (self.dir / "latest_eval_report_gemini.md").read_text(encoding="utf-8")
        self.assertNotIn("stand-in", report)
        self.assertIn("| Judge model | gemini-3.6-flash |", report)
        self.assertNotIn(FAKE_KEY, (self.dir / "latest_eval_report_gemini.json").read_text(encoding="utf-8"))

    def test_report_shows_the_model_versions_google_returned(self) -> None:
        metadata = {
            "answerer": "gemini", "date": "d", "commit": "c", "answer_model": "gemini-3.5-flash-lite",
            "judge_model": "gemini-3.5-flash-lite", "reranker_requested": "cross-encoder", "embeddings": "e",
            "search_backend": "postgres", "corpus_documents": 1, "corpus_chunks": 2,
            "answer_model_versions": {"gemini-3.5-flash-lite-001": 3, "not recorded": 1},
            "judge_model_versions": {"gemini-3.5-flash-lite-001": 4},
            "reranker_device": "cpu",
        }
        text = "\n".join(runner._format_metadata(metadata))
        self.assertIn("| Answer model versions returned | gemini-3.5-flash-lite-001 (3), not recorded (1) |", text)
        self.assertIn("| Judge model versions returned | gemini-3.5-flash-lite-001 (4) |", text)
        self.assertIn("| Cross-encoder device | cpu |", text)

    def test_runs_merge_only_under_the_same_settings(self) -> None:
        self._run("sparse_only")
        self.assertEqual(set(self._run("dense_only")["ablation_runs"]), {"sparse_only", "dense_only"})
        with mock.patch.object(runner, "embedding_label", return_value="gemini-embedding-001"):
            self.assertEqual(set(self._run("dense_only")["ablation_runs"]), {"dense_only"})

    def test_old_report_without_run_details_is_not_merged(self) -> None:
        (self.dir / "latest_eval_report.json").write_text(
            json.dumps({"dataset_size": 1, "ablation_runs": {"sparse_only": {}}}), encoding="utf-8"
        )
        self.assertEqual(set(self._run("dense_only")["ablation_runs"]), {"dense_only"})


if __name__ == "__main__":
    unittest.main()
