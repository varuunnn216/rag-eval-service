from __future__ import annotations

import contextlib
import io
import os
import unittest
from unittest import mock

from app.config import Settings
from app.ingestion import embedder
from app.ingestion.embedder import EmbeddingService
from eval import runner
from eval.budget import max_gemini_calls
from eval.question_bank import load_golden_questions

FAKE_KEY = "fake-key-for-tests"
CONFIGS = {cfg["name"]: cfg for cfg in runner.ABLATION_CONFIGS}


def _question(qid: str, text: str, should_abstain: bool = False) -> dict:
    return {"id": qid, "question": text, "should_abstain": should_abstain}


class MaxGeminiCallsTests(unittest.TestCase):
    DATASET = [
        _question("a", "What is alpha?"),
        _question("b", "Why is the helmet late?"),  # one synonym rewrite: two wordings
        _question("trap", "What is omega?", should_abstain=True),
    ]

    def _calls(self, config_names, reranker="cross-encoder") -> dict:
        with mock.patch("eval.budget._corpus_chunk_count", return_value=101):
            rows = max_gemini_calls(self.DATASET, [CONFIGS[n] for n in config_names], reranker, "judge")
        return {row["type"]: row["calls"] for row in rows}

    def test_one_configuration(self) -> None:
        # 3 batches of 50 + 4 wordings; 3 answers x 2; (3 faithfulness + 2 correctness) x 2.
        self.assertEqual(self._calls(["hybrid_rrf_rerank"]), {"Embeddings": 7, "Answers": 6, "Judge": 10})

    def test_question_embeddings_are_shared_between_configurations(self) -> None:
        self.assertEqual(self._calls(list(CONFIGS)), {"Embeddings": 7, "Answers": 24, "Judge": 40})

    def test_sparse_search_embeds_no_questions(self) -> None:
        self.assertEqual(self._calls(["sparse_only"])["Embeddings"], 3)

    def test_gemini_reranker_is_counted(self) -> None:
        self.assertEqual(self._calls(list(CONFIGS), reranker="gemini")["Reranking"], 3)


class DryRunCommandTests(unittest.TestCase):
    def _main(self, argv) -> str:
        out = io.StringIO()
        settings = Settings(gemini_api_key=FAKE_KEY)
        with mock.patch.dict(os.environ), mock.patch.object(
            runner, "get_settings", return_value=settings
        ), mock.patch.object(runner, "run_evaluation_suite") as suite, mock.patch(
            "socket.getaddrinfo", side_effect=AssertionError("network used")
        ), contextlib.redirect_stdout(out):
            self.assertEqual(runner.main(argv), 0)
        suite.assert_not_called()
        return out.getvalue()

    def test_gemini_dry_run_shows_calls_and_runs_nothing(self) -> None:
        text = self._main(["--answerer", "gemini", "--questions", "q01", "--config", "sparse_only", "--dry-run"])
        self.assertIn("Dry run: 1 questions", text)
        self.assertIn("| Answers | gemini-3.5-flash-lite | 2 |", text)
        self.assertIn("| Judge | gemini-3.6-flash | 4 |", text)

    def test_extractive_dry_run_is_zero(self) -> None:
        self.assertIn("**0**", self._main(["--dry-run"]))

    def test_offline_mode_starts_before_questions_are_loaded(self) -> None:
        order = []
        with mock.patch.object(runner, "_go_offline", side_effect=lambda: order.append("offline")), mock.patch.object(
            runner, "_select_questions", side_effect=lambda ids: order.append("questions") or []
        ), mock.patch.object(
            runner, "run_evaluation_suite", return_value={"ablation_runs": {}}
        ), mock.patch.object(runner, "format_markdown_report", return_value=""), contextlib.redirect_stdout(io.StringIO()):
            runner.main(["--questions", "q01"])
        self.assertEqual(order[0], "offline")


class NoHiddenEmbeddingTests(unittest.TestCase):
    def test_loading_golden_questions_does_not_build_the_search_index(self) -> None:
        with mock.patch("app.retrieval.hybrid._get_in_memory_corpus_index") as index:
            self.assertGreater(len(load_golden_questions()), 0)
        index.assert_not_called()

    def test_failures_are_not_cached_so_strict_mode_asks_again(self) -> None:
        with mock.patch.object(
            embedder, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)
        ), mock.patch.dict(os.environ, {"DISABLE_GEMINI_EMBEDDINGS": "0"}), mock.patch.dict(
            embedder._EMBEDDING_CACHE, {}, clear=True
        ), mock.patch(
            "google.genai.Client", side_effect=RuntimeError("down")
        ), mock.patch.object(embedder.urllib.request, "urlopen", side_effect=OSError("down")):
            with self.assertLogs("app.ingestion.embedder", level="WARNING"):
                self.assertEqual(EmbeddingService().embed_documents(["d"]), [None])
                self.assertIsNone(EmbeddingService().embed_query("q"))
            self.assertEqual(embedder._EMBEDDING_CACHE, {})
            strict = EmbeddingService(strict=True)
            real = lambda texts, _task: [[1.0] for _ in texts]
            with mock.patch.object(strict, "_embed_strict", side_effect=real) as request:
                self.assertEqual(strict.embed_documents(["d"]), [[1.0]])
                self.assertEqual(strict.embed_query("q"), [1.0])
                strict.embed_query("q")
            self.assertEqual(request.call_count, 2)

if __name__ == "__main__":
    unittest.main()
