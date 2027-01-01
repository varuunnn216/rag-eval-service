from __future__ import annotations

import contextlib
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from app.config import Settings
from app.generation import generator
from app.generation.generator import ABSTENTION_MESSAGE, LLMGenerationError, LLMResult, answer_question
from app.ingestion.embedder import EmbeddingError, EmbeddingService
from app.retrieval import hybrid, reranker
from app.retrieval.reranker import RerankerUnavailableError, rerank_chunks
from app.schemas import AskRequest, RetrievedChunk
from eval import answerers, runner

FAKE_KEY = "fake-key-for-tests"


def _chunk(n: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc::chunk_{n:03d}", document_id="doc", document_title="Doc", source="doc.md",
        chunk_index=n, heading=f"Part {n}", content=f"Fact number {n} is about topic{n} only.",
        token_count=10, rrf_score=0.03, final_score=score, rerank_score=score,
    )


def _retrieval(*_args, **kwargs):
    if kwargs.get("reranker_used_out") is not None:
        kwargs["reranker_used_out"].append("lexical")
    return [_chunk(1, 0.9), _chunk(2, 0.3)], 1.0, 1.0


@contextlib.contextmanager
def _patched_pipeline():
    """Fixed retrieval, so these tests exercise only the generation path."""
    with mock.patch.object(generator, "retrieve_candidates_with_timing", _retrieval), mock.patch.object(
        generator, "_expand_with_section_neighbors", lambda chunks, max_total_tokens: chunks
    ):
        yield


class PerCallAnswererTests(unittest.TestCase):
    def test_answerer_applies_to_one_call_only(self) -> None:
        with _patched_pipeline(), mock.patch.object(
            generator, "request_gemini", return_value=LLMResult("Live answer [1].", 1, 1)
        ):
            evaluated = answer_question(
                AskRequest(question="What is fact 1?"), llm_caller=lambda _p, _s: ("Eval answer [1].", 1, 1)
            )
            live = answer_question(AskRequest(question="What is fact 1?"))
        self.assertEqual(evaluated.answer, "Eval answer [1].")
        self.assertEqual(live.answer, "Live answer [1].")

    def test_live_ask_during_an_evaluation_still_uses_gemini(self) -> None:
        live_answers = []

        def answerer(_prompt, _system):
            live_answers.append(answer_question(AskRequest(question="Live question?")).answer)
            return "Eval answer [1].", 1, 1

        with _patched_pipeline(), mock.patch.object(
            generator, "request_gemini", return_value=LLMResult("Live answer [1].", 1, 1)
        ):
            answer_question(AskRequest(question="What is fact 1?"), llm_caller=answerer)
        self.assertEqual(live_answers, ["Live answer [1]."])

    def test_reranker_used_is_reported(self) -> None:
        with _patched_pipeline():
            resp = answer_question(AskRequest(question="What is fact 1?"), llm_caller=lambda _p, _s: ("A [1].", 1, 1))
        self.assertEqual(resp.effective_settings["reranker_used"], "lexical")


class StrictModeTests(unittest.TestCase):
    @staticmethod
    def _refuse_then_fail():
        replies = iter([(ABSTENTION_MESSAGE, 1, 1)])

        def caller(_prompt, _system):
            try:
                return next(replies)
            except StopIteration:
                raise LLMGenerationError("retry failed") from None

        return caller

    def test_first_call_failure_stops(self) -> None:
        caller = mock.Mock(side_effect=LLMGenerationError("down"))
        with _patched_pipeline(), self.assertRaises(LLMGenerationError):
            answer_question(AskRequest(question="What is fact 1?"), llm_caller=caller, strict=True)

    def test_adaptive_retry_failure_stops(self) -> None:
        with _patched_pipeline(), self.assertRaisesRegex(LLMGenerationError, "retry failed"):
            answer_question(
                AskRequest(question="What is fact 1?"), llm_caller=self._refuse_then_fail(), strict=True
            )

    def test_live_requests_still_refuse_when_the_retry_fails(self) -> None:
        with _patched_pipeline(), self.assertLogs("app.generation.generator", level="WARNING"):
            resp = answer_question(AskRequest(question="What is fact 1?"), llm_caller=self._refuse_then_fail())
        self.assertTrue(resp.abstained)
        self.assertIsNone(resp.error)

    def test_embedding_failure_stops_only_in_strict_mode(self) -> None:
        settings = Settings(gemini_api_key=FAKE_KEY)
        with mock.patch.dict(os.environ, {"DISABLE_GEMINI_EMBEDDINGS": "0"}), mock.patch(
            "app.ingestion.embedder.get_settings", return_value=settings
        ), mock.patch("google.genai.Client", side_effect=RuntimeError("down")), mock.patch(
            "app.ingestion.embedder.urllib.request.urlopen", side_effect=OSError("down")
        ), mock.patch.dict("app.ingestion.embedder._EMBEDDING_CACHE", {}, clear=True):
            strict = EmbeddingService(strict=True)
            with self.assertRaises(EmbeddingError):
                strict.embed_query("q")
            with self.assertRaises(EmbeddingError):
                strict.embed_documents(["d"])
            # Outside strict mode: keyword search only (None), never an offline vector.
            with self.assertLogs("app.ingestion.embedder", level="WARNING"):
                self.assertIsNone(EmbeddingService().embed_query("q"))

    def test_database_failure_stops_only_in_strict_mode(self) -> None:
        with mock.patch.object(hybrid, "get_db_connection", side_effect=RuntimeError("no db")):
            args = dict(query="helmet", mode="sparse", use_reranker=False)
            with self.assertRaisesRegex(RuntimeError, "no db"):
                hybrid.retrieve_candidates_with_timing(strict=True, **args)
            hybrid.retrieve_candidates_with_timing(**args)


class RerankerChoiceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.candidates = [_chunk(1, 0.0), _chunk(2, 0.0)]

    def _settings(self, key: str = "") -> mock._patch:
        return mock.patch.object(reranker, "get_settings", return_value=Settings(gemini_api_key=key))

    def test_unavailable_choice_raises(self) -> None:
        with self._settings(), mock.patch.object(reranker, "_get_cross_encoder", return_value=None):
            for name in ("cross-encoder", "gemini"):
                with self.subTest(name=name), self.assertRaises(RerankerUnavailableError):
                    rerank_chunks("topic1", self.candidates, reranker=name)
            with self.assertRaises(ValueError):
                rerank_chunks("topic1", self.candidates, reranker="typo")

    def test_failed_gemini_call_raises_when_chosen_and_falls_back_when_not(self) -> None:
        env = {"DISABLE_NEURAL_RERANKER": "0", "DISABLE_GEMINI_RERANKER": "0"}
        with self._settings(FAKE_KEY), mock.patch.dict(os.environ, env), mock.patch.object(
            reranker, "_get_cross_encoder", return_value=None
        ), mock.patch.object(reranker.urllib.request, "urlopen", side_effect=OSError("down")):
            with self.assertRaises(RerankerUnavailableError):
                rerank_chunks("topic1", self.candidates, reranker="gemini")
            used: list = []
            rerank_chunks("topic1", self.candidates, used_out=used)
        self.assertEqual(used, ["lexical"])

    def test_lexical_choice_skips_the_other_rerankers(self) -> None:
        used: list = []
        with mock.patch.object(reranker, "_get_cross_encoder") as cross, mock.patch.object(
            reranker, "_gemini_semantic_rerank"
        ) as gemini:
            rerank_chunks("topic1", self.candidates, reranker="lexical", used_out=used)
        cross.assert_not_called()
        gemini.assert_not_called()
        self.assertEqual(used, ["lexical"])

    def test_cross_encoder_choice_is_used(self) -> None:
        model = mock.Mock()
        model.predict.return_value = [0.1, 2.0]
        used: list = []
        with mock.patch.object(reranker, "_get_cross_encoder", return_value=model):
            out = rerank_chunks("q", self.candidates, reranker="cross-encoder", used_out=used)
        self.assertEqual(out[0].chunk_id, "doc::chunk_002")
        self.assertEqual(used, ["cross-encoder"])


class GeminiAnswererTests(unittest.TestCase):
    def test_missing_or_placeholder_key_raises(self) -> None:
        for key in ("", "your_gemini_api_key_here"):
            with self.subTest(key=key), mock.patch.object(
                answerers, "get_settings", return_value=Settings(gemini_api_key=key)
            ), self.assertRaises(LLMGenerationError):
                answerers.create_answerer("gemini")

    def test_never_switches_model_and_rejects_empty_answers(self) -> None:
        settings = Settings(gemini_api_key=FAKE_KEY, generation_model="model-x")
        with mock.patch.object(answerers, "get_settings", return_value=settings), mock.patch.object(
            answerers, "request_gemini", return_value=LLMResult("", 1, 0)
        ) as request:
            with self.assertRaisesRegex(LLMGenerationError, "empty"):
                answerers.create_answerer("gemini")("p", "s")
        self.assertEqual(request.call_args.kwargs["model_override"], "model-x")
        self.assertFalse(request.call_args.kwargs["allow_model_fallback"])

    def test_unknown_answerer(self) -> None:
        with self.assertRaises(ValueError):
            answerers.create_answerer("typo")


class RunnerCommandLineTests(unittest.TestCase):
    def test_gemini_run_without_key_stops_before_any_work(self) -> None:
        err = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            answerers, "get_settings", return_value=Settings(gemini_api_key="")
        ), mock.patch.object(runner, "evaluate_configuration") as evaluate, mock.patch(
            "app.ingestion.seed.seed_corpus"
        ) as seed, contextlib.redirect_stderr(err):
            code = runner.main(["--answerer", "gemini", "--output-dir", tmp])
            self.assertEqual(list(Path(tmp).iterdir()), [])
        self.assertEqual(code, 1)
        self.assertIn("GEMINI_API_KEY", err.getvalue())
        evaluate.assert_not_called()
        seed.assert_not_called()

    def test_error_output_never_contains_the_key(self) -> None:
        err = io.StringIO()
        with mock.patch.object(
            runner, "run_evaluation_suite", side_effect=LLMGenerationError(f"bad url ?key={FAKE_KEY}")
        ), mock.patch.object(
            runner, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)
        ), contextlib.redirect_stderr(err):
            self.assertEqual(runner.main(["--answerer", "gemini"]), 1)
        self.assertNotIn(FAKE_KEY, err.getvalue())

    def _main_kwargs(self, argv: list) -> dict:
        with mock.patch.object(runner, "_go_offline") as offline, mock.patch.object(
            runner, "run_evaluation_suite", return_value={"ablation_runs": {}}
        ) as suite, mock.patch.object(
            runner, "format_markdown_report", return_value=""
        ), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main(argv), 0)
        return {**suite.call_args.kwargs, "offline": offline.called}

    def test_defaults_are_offline_and_lexical(self) -> None:
        kwargs = self._main_kwargs([])
        self.assertEqual((kwargs["answerer"], kwargs["reranker"]), ("extractive", "lexical"))
        self.assertTrue(kwargs["offline"])
        self.assertFalse(kwargs["seed"])

    def test_gemini_defaults_to_the_cross_encoder(self) -> None:
        kwargs = self._main_kwargs(["--answerer", "gemini"])
        self.assertEqual((kwargs["answerer"], kwargs["reranker"]), ("gemini", "cross-encoder"))
        self.assertFalse(kwargs["offline"])

    def test_extractive_with_gemini_reranker_is_rejected(self) -> None:
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            runner.main(["--reranker", "gemini"])

    def test_go_offline_turns_off_gemini_and_the_database(self) -> None:
        settings = Settings(gemini_api_key=FAKE_KEY, database_url="postgresql://example/db")
        with mock.patch.dict(os.environ, {}), mock.patch.object(runner, "get_settings", return_value=settings):
            runner._go_offline()
            self.assertEqual(os.environ["DISABLE_GEMINI_EMBEDDINGS"], "1")
            self.assertEqual(os.environ["DISABLE_GEMINI_RERANKER"], "1")
        self.assertEqual(settings.database_url, "")
        self.assertFalse(settings.use_embedded_pg)


class EvalRunEndpointTests(unittest.TestCase):
    def test_endpoint_ignores_a_requested_gemini_answerer(self) -> None:
        from app.api import routes

        with mock.patch.object(routes, "_require_admin"), mock.patch.object(
            routes, "run_evaluation_suite", return_value={}
        ) as suite:
            routes.trigger_eval_run_endpoint(mock.Mock(), {"answerer": "gemini"})
        self.assertEqual(suite.call_args.kwargs["answerer"], "extractive")


if __name__ == "__main__":
    unittest.main()
