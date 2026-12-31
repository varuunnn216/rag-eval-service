import logging
import os
import unittest
from unittest import mock

from fastapi.testclient import TestClient

from app.main import app
from app.security import reset_rate_limits

# Importing app.main turns on INFO logs, which would bury the test results.
logging.getLogger().setLevel(logging.WARNING)

OFFLINE = {
    "DISABLE_GEMINI_EMBEDDINGS": "1",
    "DISABLE_GEMINI_RERANKER": "1",
    "DISABLE_NEURAL_RERANKER": "1",
}


class FastApiSearchTests(unittest.TestCase):
    """Send real HTTP requests to the FastAPI app, which the other tests bypass."""

    def setUp(self) -> None:
        env = mock.patch.dict(os.environ, OFFLINE)
        env.start()
        self.addCleanup(env.stop)
        reset_rate_limits()
        # No `with`: skips the startup hook, so the test never touches a database.
        self.client = TestClient(app, raise_server_exceptions=False)
        no_db = mock.patch("app.retrieval.hybrid.get_db_connection", side_effect=RuntimeError("no db"))
        no_db.start()
        self.addCleanup(no_db.stop)

    def _search(self, **extra):
        return self.client.post(
            "/api/v1/search", json={"query": "default ef_construction for HNSW", "top_k": 3, **extra}
        )

    def test_search_returns_results(self) -> None:
        response = self._search()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["results"][0]["chunk_id"], "doc_pgvector_indexing::chunk_002")

    def test_scope_is_applied(self) -> None:
        self.assertEqual(len(self._search(scope_mode="sample").json()["results"]), 3)
        # A new visitor has uploaded nothing.
        self.assertEqual(self._search(scope_mode="mine").json()["results"], [])

    def test_unknown_scope_is_rejected(self) -> None:
        self.assertEqual(self._search(scope_mode="everyone").status_code, 422)


if __name__ == "__main__":
    unittest.main()
