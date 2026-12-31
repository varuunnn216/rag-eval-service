"""
Run the embedding, answer and judge steps through Google's real client library, against a
local HTTP server that replies like Gemini. Mocked clients can't catch connection or parsing bugs.
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock

from app import retry
from app.config import Settings
from app.generation import generator
from app.generation.generator import ABSTENTION_MESSAGE, LLMGenerationError
from app.ingestion import embedder
from app.ingestion.embedder import EmbeddingError, EmbeddingService, _deterministic_feature_embedding
from eval import answerers, judge as judge_module
from eval.answerers import GeminiAnswerer
from eval.judge import GeminiJudge

ROOT = Path(__file__).resolve().parent.parent
FAKE_KEY = "fake-key-for-tests"
SETTINGS = Settings(gemini_api_key=FAKE_KEY)
CLAIMS = {"claims": [{"claim": "m is 16", "supported": True, "evidence": "m defaults to 16"}]}
GRADE = {"reason": "Matches the reference.", "verdict": "correct"}


def text_reply(text: str, finish_reason: str = "STOP") -> dict:
    """A generateContent reply, including a thought part, which must not end up in the text."""
    return {
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "Let me think.", "thought": True}, {"text": text}]},
                "finishReason": finish_reason,
                "index": 0,
            }
        ],
        "usageMetadata": {
            "promptTokenCount": 11, "candidatesTokenCount": 7, "thoughtsTokenCount": 5, "totalTokenCount": 23,
        },
        "modelVersion": "fake",
        "responseId": "abc",
    }


def error_reply(code: int, status: str, details: list = ()) -> tuple:
    return code, {"error": {"code": code, "message": f"fake {status}", "status": status, "details": list(details)}}


BUSY = error_reply(
    429, "RESOURCE_EXHAUSTED", [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]
)


def default_reply(path: str, body: dict):
    if path.endswith(":batchEmbedContents"):
        texts = [r["content"]["parts"][0]["text"] for r in body["requests"]]
        return {"embeddings": [{"values": _deterministic_feature_embedding(t, 768)} for t in texts]}
    if body["generationConfig"].get("responseMimeType") == "application/json":
        prompt = body["contents"][0]["parts"][0]["text"]
        return text_reply(json.dumps(GRADE if "REFERENCE ANSWER" in prompt else CLAIMS))
    return text_reply("m defaults to 16 [1].")


class FakeGemini:
    """Local HTTP server. Queued replies are sent first, then `default_reply`."""

    def __init__(self) -> None:
        self.requests: list = []
        self.queue: list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append({"path": self.path, "body": body, "key": self.headers.get("x-goog-api-key")})
                reply = outer.queue.pop(0) if outer.queue else default_reply(self.path, body)
                code, payload = reply if isinstance(reply, tuple) else (200, reply)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=UTF-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *_args) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


class GeminiHttpTests(unittest.TestCase):
    def setUp(self) -> None:
        self.gemini = FakeGemini()
        self.addCleanup(self.gemini.close)
        env = {"GOOGLE_GEMINI_BASE_URL": self.gemini.url, "DISABLE_GEMINI_EMBEDDINGS": "0"}
        for patcher in (
            mock.patch.dict(os.environ, env),
            mock.patch.object(embedder, "get_settings", return_value=SETTINGS),
            mock.patch.object(generator, "get_settings", return_value=SETTINGS),
            mock.patch.object(answerers, "get_settings", return_value=SETTINGS),
            mock.patch.object(judge_module, "get_settings", return_value=SETTINGS),
            mock.patch.dict(embedder._EMBEDDING_CACHE, {}, clear=True),
            mock.patch.object(generator, "_THINKING_CONFIG_REJECTED", set()),
            mock.patch.dict(retry._last_request, clear=True),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        sleep = mock.patch.object(retry.time, "sleep")
        self.sleep = sleep.start()
        self.addCleanup(sleep.stop)

    def test_document_embeddings(self) -> None:
        texts = [f"text {n}" for n in range(embedder.EMBED_BATCH_SIZE + 1)]
        vectors = EmbeddingService(strict=True).embed_documents(texts)
        self.assertEqual([len(v) for v in vectors], [768] * len(texts))
        self.assertAlmostEqual(vectors[-1][5], _deterministic_feature_embedding(texts[-1], 768)[5], places=6)
        self.assertEqual([len(r["body"]["requests"]) for r in self.gemini.requests], [50, 1])
        first = self.gemini.requests[0]
        self.assertTrue(first["path"].endswith("/models/gemini-embedding-001:batchEmbedContents"))
        self.assertEqual(first["key"], FAKE_KEY)
        self.assertEqual(first["body"]["requests"][0]["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(first["body"]["requests"][0]["outputDimensionality"], 768)

    def test_query_embedding_waits_and_retries_when_busy(self) -> None:
        self.gemini.queue = [BUSY]
        with self.assertLogs("app.retry", level="WARNING"):
            self.assertEqual(len(EmbeddingService(strict=True).embed_query("q")), 768)
        self.sleep.assert_called_once_with(38.0)
        self.assertEqual(len(self.gemini.requests), 2)
        self.assertEqual(self.gemini.requests[1]["body"]["requests"][0]["taskType"], "RETRIEVAL_QUERY")

    def test_embedding_error_stops(self) -> None:
        self.gemini.queue = [error_reply(400, "INVALID_ARGUMENT")]
        with self.assertRaisesRegex(EmbeddingError, "INVALID_ARGUMENT"):
            EmbeddingService(strict=True).embed_query("q")

    def test_answer(self) -> None:
        result = GeminiAnswerer()("the prompt", "the system prompt")
        # "fake" is the modelVersion the server reports.
        self.assertEqual(result, ("m defaults to 16 [1].", 11, 7, "STOP", "gemini-3.5-flash-lite", "fake"))
        request = self.gemini.requests[0]
        self.assertTrue(request["path"].endswith("/models/gemini-3.5-flash-lite:generateContent"))
        self.assertEqual(request["body"]["systemInstruction"]["parts"][0]["text"], "the system prompt")
        self.assertEqual(request["body"]["generationConfig"]["maxOutputTokens"], 300)
        self.assertEqual(request["body"]["generationConfig"]["temperature"], 0.0)

    def test_daily_quota_stops_without_retrying(self) -> None:
        self.gemini.queue = [error_reply(429, "RESOURCE_EXHAUSTED", [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "56493s"},
        ])]
        with self.assertLogs("app.retry", level="WARNING"), self.assertRaises(LLMGenerationError):
            GeminiAnswerer()("p", "s")
        self.assertEqual(len(self.gemini.requests), 1)
        self.sleep.assert_not_called()

    def test_flash_lite_answers_are_spaced(self) -> None:
        answerer = GeminiAnswerer()
        answerer("p1", "s")
        answerer("p2", "s")
        self.assertEqual(len(self.sleep.call_args_list), 1)
        self.assertGreater(self.sleep.call_args.args[0], 7.0)
        self.assertEqual(answerer.model_versions, {"fake": 2})

    def test_cut_off_answer_is_flagged(self) -> None:
        self.gemini.queue = [text_reply("m defaults", "MAX_TOKENS")]
        self.assertTrue(GeminiAnswerer()("p", "s").truncated)

    def test_answer_retries_when_busy_then_stops(self) -> None:
        self.gemini.queue = [BUSY, error_reply(503, "UNAVAILABLE")]
        with self.assertLogs("app.retry", level="WARNING"):
            GeminiAnswerer()("p", "s")
        self.assertEqual(len(self.gemini.requests), 3)
        self.gemini.queue = [BUSY] * 4
        with self.assertLogs("app.retry", level="WARNING"), self.assertRaises(LLMGenerationError):
            GeminiAnswerer()("p", "s")
        self.assertEqual(len(self.gemini.requests), 7)

    def test_rejected_thinking_setting_costs_one_extra_request_only_once(self) -> None:
        self.gemini.queue = [error_reply(400, "INVALID_ARGUMENT")]
        answerer = GeminiAnswerer()
        answerer("p1", "s")
        answerer("p2", "s")
        sent = ["thinkingConfig" in r["body"]["generationConfig"] for r in self.gemini.requests]
        self.assertEqual(sent, [True, False, False])

    def test_blocked_answer_stops(self) -> None:
        self.gemini.queue = [{"promptFeedback": {"blockReason": "SAFETY"}}]
        with self.assertRaisesRegex(LLMGenerationError, "empty answer"):
            GeminiAnswerer()("p", "s")

    def test_judge(self) -> None:
        judge = GeminiJudge()
        self.assertEqual(judge.faithfulness("q", "a", "ctx").score, 1.0)
        self.assertEqual(judge.correctness("q", "a", "ref", ["16"]).verdict, "correct")
        self.assertEqual(judge.model_versions, {"fake": 2})
        for request in self.gemini.requests:
            self.assertTrue(request["path"].endswith("/models/gemini-3.6-flash:generateContent"))
            config = request["body"]["generationConfig"]
            self.assertEqual(config["responseMimeType"], "application/json")
            self.assertEqual(config["maxOutputTokens"], 8192)

    def test_judge_repeats_once_after_a_cut_off_reply(self) -> None:
        self.gemini.queue = [text_reply('{"claims": [{"claim": "m', "MAX_TOKENS")]
        self.assertEqual(GeminiJudge().faithfulness("q", "a", "ctx").score, 1.0)
        self.assertEqual(len(self.gemini.requests), 2)
        self.assertIn("cut off", self.gemini.requests[1]["body"]["contents"][0]["parts"][0]["text"])


FULL_RUN = """
import sys
from app.config import get_settings
get_settings().database_url = ""
from eval import runner
sys.exit(runner.main(sys.argv[1:]))
"""


@unittest.skipUnless(os.getenv("RUN_LOCAL_BACKENDS") == "1", "set RUN_LOCAL_BACKENDS=1 to run")
class FullRunOverHttpTests(unittest.TestCase):
    """The whole evaluation command with real Postgres, cross-encoder and Google library."""

    def test_trial_command_finishes(self) -> None:
        gemini = FakeGemini()
        self.addCleanup(gemini.close)
        with tempfile.TemporaryDirectory() as tmp:
            env = {
                **os.environ,
                "GEMINI_API_KEY": FAKE_KEY, "GOOGLE_GEMINI_BASE_URL": gemini.url, "USE_EMBEDDED_PG": "true",
                "EMBEDDED_PG_DATA_DIR": str(Path(tmp) / "pg"), "DISABLE_GEMINI_EMBEDDINGS": "0",
                "DISABLE_NEURAL_RERANKER": "0",
            }
            args = ["--answerer", "gemini", "--config", "hybrid_rrf_rerank", "--questions", "q02,q63,q35,q53,q56"]
            done = subprocess.run(
                # --no-cache keeps fake answers out of the real cache.
                [sys.executable, "-W", "ignore", "-c", FULL_RUN, *args, "--no-cache", "--output-dir", tmp],
                cwd=ROOT, env=env, capture_output=True, text=True, timeout=300,
            )
            self.assertEqual(done.returncode, 0, done.stderr[-2000:])
            report = json.loads((Path(tmp) / "trial_eval_report_gemini.json").read_text(encoding="utf-8"))
        run = report["ablation_runs"]["hybrid_rrf_rerank"]
        self.assertEqual(run["rerankers_used"], {"cross-encoder": 5})
        self.assertEqual(report["metadata"]["embeddings"], "gemini-embedding-001")
        self.assertEqual(set(report["metadata"]["answer_model_versions"]), {"fake"})
        self.assertEqual(set(report["metadata"]["judge_model_versions"]), {"fake"})
        self.assertRegex(report["metadata"]["reranker_device"], r"^(cpu|mps|cuda)")
        self.assertEqual(report["metadata"]["search_backend"], "postgres")
        self.assertEqual(sum(run["judged_correctness"].values()), 4)
        self.assertTrue(all(q["judge"]["claims"] for q in run["questions"] if not q["abstained"]))
        self.assertLessEqual(len(gemini.requests), 37)
        self.assertEqual({r["key"] for r in gemini.requests}, {FAKE_KEY})


if __name__ == "__main__":
    unittest.main()
