"""/health reports what this deployment really runs, and the page doesn't claim more."""

from __future__ import annotations

import logging
import os
import re
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.config import Settings, get_settings
from app.ingestion import embedder
from app.main import app
from app.retrieval import reranker
from app.security import reset_rate_limits

logging.getLogger().setLevel(logging.WARNING)

LIVE_DEMO = {  # as on Vercel, but with no real key
    "DISABLE_GEMINI_EMBEDDINGS": "1",
    "DISABLE_GEMINI_RERANKER": "1",
    "DISABLE_NEURAL_RERANKER": "1",
}


class HealthTests(unittest.TestCase):
    def setUp(self) -> None:
        reset_rate_limits()
        self.client = TestClient(app, raise_server_exceptions=False)
        for patch in (
            mock.patch("app.main.get_db_connection", side_effect=RuntimeError("no db")),
            mock.patch("app.ingestion.service.get_db_connection", side_effect=RuntimeError("no db")),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_live_demo_setup_is_reported_as_it_is(self) -> None:
        with mock.patch.dict(os.environ, LIVE_DEMO), mock.patch.object(reranker, "_cross_encoder_instance", None):
            data = self.client.get("/health").json()
        self.assertEqual(data["search_backend"]["name"], "in-memory-hybrid")
        self.assertIn("In-memory", data["search_backend"]["label"])
        self.assertEqual(data["reranker"]["name"], "lexical")
        self.assertEqual(data["reranker"]["label"], "Word-overlap scorer")
        self.assertEqual(data["embeddings"]["model"], "offline-hash")

    def test_real_key_reports_saved_corpus_vectors(self) -> None:
        settings = Settings(gemini_api_key="fake-key-for-tests")
        with mock.patch.dict(os.environ, {**LIVE_DEMO, "DISABLE_GEMINI_EMBEDDINGS": "0"}), mock.patch.object(
            embedder, "get_settings", return_value=settings
        ), mock.patch.object(embedder, "_failed_requests", 0):
            status = embedder.embedding_status()
        self.assertEqual((status["model"], status["corpus_vectors"]), ("gemini-embedding-001", "saved"))
        self.assertEqual(status["saved_vectors"], 71)
        self.assertIn("saved in advance", status["label"])

    def test_cross_encoder_is_named_only_when_it_can_run(self) -> None:
        with mock.patch.dict(os.environ, {"DISABLE_NEURAL_RERANKER": "0", "DISABLE_GEMINI_RERANKER": "1"}), \
                mock.patch.object(reranker, "_cross_encoder_instance", object()):
            self.assertEqual(reranker.reranker_status()["name"], "cross-encoder")
        with mock.patch.dict(os.environ, {"DISABLE_NEURAL_RERANKER": "0", "DISABLE_GEMINI_RERANKER": "1"}), \
                mock.patch.object(reranker, "_cross_encoder_instance", None), \
                mock.patch.object(reranker, "_cross_encoder_failed", True):
            self.assertEqual(reranker.reranker_status()["name"], "lexical")

    def test_gemini_reranker_is_reported_when_it_would_run(self) -> None:
        settings = Settings(gemini_api_key="fake-key-for-tests")
        with mock.patch.dict(os.environ, {"DISABLE_NEURAL_RERANKER": "0", "DISABLE_GEMINI_RERANKER": "0"}), \
                mock.patch.object(reranker, "get_settings", return_value=settings), \
                mock.patch.object(reranker, "_cross_encoder_instance", None), \
                mock.patch.object(reranker, "_cross_encoder_failed", True):
            self.assertEqual(reranker.reranker_status()["name"], "gemini")


class PageTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.html = (get_settings().project_root / "app" / "static" / "index.html").read_text(encoding="utf-8")

    def test_no_fixed_claim_of_postgres_or_a_cross_encoder(self) -> None:
        footer = re.search(r'<p class="site-footer__stack"[^>]*>(.*?)</p>', self.html).group(1)
        self.assertNotRegex(footer, r"(?i)postgres|pgvector|cross-encoder")
        self.assertNotIn("A cross-encoder re-scores every candidate", self.html)
        self.assertIn("otherwise Gemini, with a word-overlap scorer as the backup", self.html)

    def test_footer_and_settings_are_filled_from_health(self) -> None:
        for element_id in ("site-footer-stack", "search-backend-helper", "embeddings-helper", "reranker-model-helper"):
            self.assertIn(f'id="{element_id}"', self.html)


if __name__ == "__main__":
    unittest.main()
