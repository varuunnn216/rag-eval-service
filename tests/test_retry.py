from __future__ import annotations

import io
import os
from types import SimpleNamespace
import unittest
from unittest import mock
import urllib.error

from app import retry
from app.config import Settings
from app.generation import generator
from app.generation.generator import LLMGenerationError
from app.ingestion.embedder import EmbeddingError, EmbeddingService
from app.retrieval import reranker
from app.retry import EVAL_TRIES, call_with_retries, status_code
from app.schemas import RetrievedChunk

FAKE_KEY = "fake-key-for-tests"


class ApiError(Exception):
    """Same shape as google.genai.errors.APIError, as far as the retry code cares."""

    def __init__(self, code: int, message: str = "") -> None:
        super().__init__(message or f"{code} error")
        self.code = code


class RetryTestCase(unittest.TestCase):
    def setUp(self) -> None:
        patcher = mock.patch.object(retry.time, "sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)

    def waits(self) -> list:
        return [call.args[0] for call in self.sleep.call_args_list]


class CallWithRetriesTests(RetryTestCase):
    def test_429_and_503_are_retried_until_success(self) -> None:
        call = mock.Mock(side_effect=[ApiError(429), ApiError(503), "ok"])
        with self.assertLogs("app.retry", level="WARNING"):
            self.assertEqual(call_with_retries(call, 4), "ok")
        self.assertEqual(self.waits(), [5.0, 20.0])

    def test_stops_after_the_last_try(self) -> None:
        call = mock.Mock(side_effect=ApiError(429))
        with self.assertLogs("app.retry", level="WARNING"), self.assertRaises(ApiError):
            call_with_retries(call, 4)
        self.assertEqual(call.call_count, 4)
        self.assertEqual(len(self.waits()), 3)

    def test_other_errors_are_not_retried(self) -> None:
        for error in (ApiError(400), ApiError(500), ValueError("x")):
            call = mock.Mock(side_effect=error)
            with self.subTest(error=error), self.assertRaises(type(error)):
                call_with_retries(call, 4)
            self.assertEqual(call.call_count, 1)

    def test_uses_the_delay_gemini_asks_for_within_a_cap(self) -> None:
        for asked, expected in (("37s", 38.0), ("1.5s", 5.0), ("86400s", 90.0)):
            self.sleep.reset_mock()
            call = mock.Mock(side_effect=[ApiError(429, f"{{'retryDelay': '{asked}'}}"), "ok"])
            with self.subTest(asked=asked), self.assertLogs("app.retry", level="WARNING"):
                call_with_retries(call, 4)
            self.assertEqual(self.waits(), [expected])

    def test_status_is_found_through_wrapped_errors(self) -> None:
        try:
            raise LLMGenerationError("wrapped") from ApiError(503)
        except LLMGenerationError as exc:
            self.assertEqual(status_code(exc), 503)
        self.assertIsNone(status_code(ValueError("x")))


class RetryPlacesTests(RetryTestCase):
    """Evaluation calls wait and retry; live ones fail straight away."""

    def _gemini(self, method: str, side_effect):
        client = mock.Mock()
        getattr(client.models, method).side_effect = side_effect
        for patcher in (
            mock.patch("google.genai.Client", return_value=client),
            mock.patch.object(generator, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)),
            mock.patch("app.ingestion.embedder.get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)),
            mock.patch.dict(os.environ, {"DISABLE_GEMINI_EMBEDDINGS": "0"}),
            mock.patch.dict("app.ingestion.embedder._EMBEDDING_CACHE", {}, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        return getattr(client.models, method)

    def test_answer_is_retried_and_each_try_is_one_request(self) -> None:
        reply = SimpleNamespace(text="Answer", usage_metadata=None, candidates=[])
        request = self._gemini("generate_content", [ApiError(429), reply])
        with self.assertLogs("app.retry", level="WARNING"):
            self.assertEqual(generator.request_gemini("p", tries=EVAL_TRIES).text, "Answer")
        self.assertEqual(request.call_count, 2)

    def test_live_answer_does_not_wait(self) -> None:
        self._gemini("generate_content", ApiError(429))
        with self.assertRaises(LLMGenerationError):
            generator.request_gemini("p")
        self.sleep.assert_not_called()

    def test_embeddings_are_retried_then_stop(self) -> None:
        good = SimpleNamespace(embeddings=[SimpleNamespace(values=[1.0, 0.0])])
        request = self._gemini("embed_content", [ApiError(503), good] + [ApiError(429)] * EVAL_TRIES)
        service = EmbeddingService(strict=True)
        with self.assertLogs("app.retry", level="WARNING"):
            self.assertEqual(service.embed_query("a"), [1.0, 0.0])
            with self.assertRaises(EmbeddingError):
                service.embed_documents(["b"])
        self.assertEqual(request.call_count, 2 + EVAL_TRIES)

    def test_missing_embeddings_stop_the_run(self) -> None:
        self._gemini("embed_content", [SimpleNamespace(embeddings=[])])
        with self.assertRaisesRegex(EmbeddingError, "0 embeddings for 1"):
            EmbeddingService(strict=True).embed_query("a")

    def test_chosen_gemini_reranker_is_retried_but_the_automatic_one_is_not(self) -> None:
        busy = urllib.error.HTTPError("u", 429, "busy", {}, io.BytesIO(b""))
        chunks = [
            RetrievedChunk(chunk_id="retry-c", document_id="d", document_title="D", source="s", chunk_index=0, content="t")
        ]
        settings = Settings(gemini_api_key=FAKE_KEY)
        env = {"DISABLE_NEURAL_RERANKER": "0", "DISABLE_GEMINI_RERANKER": "0"}
        with mock.patch.dict(os.environ, env), mock.patch.object(
            reranker, "get_settings", return_value=settings
        ), mock.patch.object(reranker, "_get_cross_encoder", return_value=None), mock.patch.object(
            reranker.urllib.request, "urlopen", side_effect=busy
        ) as urlopen:
            reranker.rerank_chunks("t", chunks)
            self.assertEqual(urlopen.call_count, 1)
            with self.assertLogs("app.retry", level="WARNING"), self.assertRaises(
                reranker.RerankerUnavailableError
            ):
                reranker.rerank_chunks("t", chunks, reranker="gemini")
        self.assertEqual(urlopen.call_count, 1 + EVAL_TRIES)


if __name__ == "__main__":
    unittest.main()
