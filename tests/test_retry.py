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
        spacing = mock.patch.dict(retry._last_request, clear=True)
        spacing.start()
        self.addCleanup(spacing.stop)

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
        for asked, expected in (("37s", 38.0), ("1.5s", 5.0), ("89.5s", 90.0)):
            self.sleep.reset_mock()
            call = mock.Mock(side_effect=[ApiError(429, f"{{'retryDelay': '{asked}'}}"), "ok"])
            with self.subTest(asked=asked), self.assertLogs("app.retry", level="WARNING"):
                call_with_retries(call, 4)
            self.assertEqual(self.waits(), [expected])

    def test_daily_quota_or_long_wait_stops_at_once(self) -> None:
        daily = (
            "429 RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
            "'retryDelay': '20s'}"
        )
        for message in (daily, "429 {'retryDelay': '56493s'}", "429 {'retryDelay': '91s'}"):
            call = mock.Mock(side_effect=[ApiError(429, message), "ok"])
            with self.subTest(message=message), self.assertLogs("app.retry", level="WARNING") as logs:
                with self.assertRaises(ApiError):
                    call_with_retries(call, 4)
            self.assertEqual(call.call_count, 1)
            self.assertIn("not retrying", logs.output[0])
        self.sleep.assert_not_called()

    def test_per_minute_quota_is_still_retried(self) -> None:
        message = "429 {'quotaId': 'GenerateRequestsPerMinutePerProjectPerModel-FreeTier', 'retryDelay': '40s'}"
        call = mock.Mock(side_effect=[ApiError(429, message), "ok"])
        with self.assertLogs("app.retry", level="WARNING"):
            self.assertEqual(call_with_retries(call, 4), "ok")
        self.assertEqual(self.waits(), [41.0])

    def test_status_is_found_through_wrapped_errors(self) -> None:
        try:
            raise LLMGenerationError("wrapped") from ApiError(503)
        except LLMGenerationError as exc:
            self.assertEqual(status_code(exc), 503)
        self.assertIsNone(status_code(ValueError("x")))


class SpacingTests(RetryTestCase):
    def test_flash_lite_requests_are_at_least_7_5_seconds_apart(self) -> None:
        clock = iter([100.0, 101.0, 120.0, 120.5])
        with mock.patch.object(retry.time, "monotonic", side_effect=lambda: next(clock)):
            for _ in range(4):
                retry.wait_for_turn("gemini-3.5-flash-lite")
        # At 101 the last request went at 100, so wait 6.5. The next went at 107.5, and 120 is late enough.
        # At 120.5 the last went at 120, so wait 7.
        self.assertEqual(self.waits(), [6.5, 7.0])

    def test_other_models_are_not_spaced(self) -> None:
        for _ in range(3):
            retry.wait_for_turn("gemini-3.6-flash")
            retry.wait_for_turn("gemini-embedding-001")
        self.sleep.assert_not_called()

    def test_live_requests_never_wait_but_evaluation_requests_do(self) -> None:
        reply = SimpleNamespace(text="Answer", usage_metadata=None, candidates=[], model_version="v1")
        for tries, waits in ((1, 0), (retry.EVAL_TRIES, 2)):
            client = mock.Mock()
            client.models.generate_content.side_effect = [ApiError(400), reply, reply]
            self.sleep.reset_mock()
            with self.subTest(tries=tries), mock.patch("google.genai.Client", return_value=client), mock.patch.object(
                generator, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY)
            ), mock.patch.object(generator, "_THINKING_CONFIG_REJECTED", set()), mock.patch.dict(
                retry._last_request, clear=True
            ):
                for _ in range(2):
                    generator.request_gemini("p", model_override="gemini-3.5-flash-lite", tries=tries)
                self.assertEqual(self.sleep.call_count, waits)

    def test_every_flash_lite_request_waits_its_turn(self) -> None:
        reply = SimpleNamespace(text="Answer", usage_metadata=None, candidates=[], model_version="v1")
        client = mock.Mock()
        client.models.generate_content.side_effect = [ApiError(400), reply, reply]
        settings = Settings(gemini_api_key=FAKE_KEY)
        with mock.patch("google.genai.Client", return_value=client), mock.patch.object(
            generator, "get_settings", return_value=settings
        ), mock.patch.object(generator, "_THINKING_CONFIG_REJECTED", set()), mock.patch.object(
            retry, "wait_for_turn"
        ) as turn, mock.patch.object(generator, "wait_for_turn", turn):
            self.assertEqual(generator.request_gemini("p", model_override="gemini-3.5-flash-lite").model_version, "v1")
            generator.request_gemini("p", model_override="gemini-3.5-flash-lite")
        self.assertEqual(turn.call_count, 3)  # The rejected thinking setting costs one request too.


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



class RequestLimitTests(unittest.TestCase):
    def test_counts_every_request_and_refuses_past_the_limit(self) -> None:
        from app import retry
        with retry.request_limit("gemini-3.6-flash", 2) as counter:
            retry.wait_for_turn("gemini-3.6-flash")
            retry.wait_for_turn("gemini-3.6-flash")
            retry.wait_for_turn("gemini-embedding-001")  # another model isn't counted
            with self.assertRaises(retry.RequestLimitReached):
                retry.wait_for_turn("gemini-3.6-flash")
        self.assertEqual((counter.sent, counter.reached), (2, True))
        retry.wait_for_turn("gemini-3.6-flash")  # no limit outside the block

    def test_retries_after_503_use_the_limit_too(self) -> None:
        from app import retry
        calls = []

        def call():
            retry.wait_for_turn("gemini-3.6-flash")
            calls.append(1)
            raise Overloaded()

        class Overloaded(Exception):
            code = 503

        with retry.request_limit("gemini-3.6-flash", 2), mock.patch.object(retry.time, "sleep"):
            with self.assertRaises(retry.RequestLimitReached):
                retry.call_with_retries(call, 4)
        self.assertEqual(len(calls), 2)

if __name__ == "__main__":
    unittest.main()
