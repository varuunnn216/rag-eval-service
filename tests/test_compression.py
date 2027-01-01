"""Large responses are compressed; streamed answers are not, so they still arrive piece by piece."""

from __future__ import annotations

import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.schemas import AskResponse
from app.security import reset_rate_limits


class CompressionTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_rate_limits()
        self.addCleanup(reset_rate_limits)
        self.client = TestClient(app, headers={"Accept-Encoding": "gzip"})

    def test_evaluation_report_is_compressed_and_keeps_security_headers(self) -> None:
        response = self.client.get("/api/v1/eval/report")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-encoding"], "gzip")
        self.assertIn("content-security-policy", response.headers)
        self.assertIn("ablation_runs", response.json())

    def test_streamed_answers_are_not_compressed(self) -> None:
        answer = AskResponse(question="q", answer="word " * 1000)
        with mock.patch.object(routes, "answer_question", return_value=answer):
            response = self.client.post("/api/v1/ask/stream", json={"question": "What time does it open?"})
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertNotIn("content-encoding", response.headers)


if __name__ == "__main__":
    unittest.main()
