"""
Saved corpus vectors (data/corpus_embeddings.npz) and keyword-only search when embedding fails.

No test sends a request: with a real-looking key every Gemini call is either forbidden or
made to fail with a 429.
"""

from __future__ import annotations

import logging
import os
import unittest
from unittest import mock

import numpy as np

from app.config import Settings, get_settings
from app.ingestion import embedder
from app.ingestion.embedder import EmbeddingError, EmbeddingService, load_saved_vectors, saved_vectors_path, text_key
from app.ingestion.seed import corpus_embedding_texts, load_corpus_documents
from app.retrieval import hybrid
from app.schemas import DocumentInput

FAKE_KEY = "fake-key-for-tests"
UPLOAD = DocumentInput(
    id="upload_doc",
    title="Visitor notes",
    source="upload",
    content="# Parking\n\nThe blue garage opens at seven and charges four dollars per hour for visitors.",
    session_id="visitor-1",
)


class RateLimited(Exception):
    code = 429


def _forbidden(*_args, **_kwargs):
    raise AssertionError("No embedding request should be sent.")


def _no_offline_vectors(*_args, **_kwargs):
    raise AssertionError("An offline hash vector was made while a real key is set.")


class SavedVectorFileTests(unittest.TestCase):
    """Fails when a corpus document, the chunker or the chunk settings change: rerun scripts/embed_corpus.py."""

    def test_every_corpus_chunk_has_a_saved_vector(self) -> None:
        model, dim, vectors = load_saved_vectors()
        settings = get_settings()
        self.assertEqual((model, dim), (settings.embedding_model, settings.embedding_dim))
        missing = [t[:60] for t in corpus_embedding_texts() if text_key(t) not in vectors]
        self.assertEqual(missing, [], "Run `python -m scripts.embed_corpus` to save vectors for these chunks.")

    def test_file_is_plain_float32_and_never_needs_pickle(self) -> None:
        with np.load(saved_vectors_path(), allow_pickle=False) as data:
            self.assertEqual(data["vectors"].dtype, np.float32)
            self.assertEqual(data["vectors"].shape, (len(data["keys"]), int(data["dim"])))
            self.assertEqual(data["keys"].dtype.kind, "U")
            norms = np.linalg.norm(data["vectors"], axis=1)
            self.assertTrue(np.allclose(norms, 1.0, atol=1e-3))

    def test_vercel_bundle_includes_the_file(self) -> None:
        import json

        root = get_settings().project_root
        functions = json.loads((root / "vercel.json").read_text())["functions"]
        self.assertIn("data/**", functions["api/index.py"].get("includeFiles", ""))
        ignored = (root / ".vercelignore").read_text().split()
        self.assertFalse({"data", "data/", "*.npz", "data/*"} & set(ignored))


class _RealKey(unittest.TestCase):
    """A real-looking key, an empty embedding cache and a fresh in-memory index, with no database."""

    def setUp(self) -> None:
        settings = Settings(gemini_api_key=FAKE_KEY)
        patches = [
            mock.patch.dict(os.environ, {"DISABLE_GEMINI_EMBEDDINGS": "0"}),
            mock.patch.object(embedder, "get_settings", return_value=settings),
            mock.patch.dict(embedder._EMBEDDING_CACHE, {}, clear=True),
            mock.patch.object(embedder, "_failed_requests", 0),
            mock.patch.object(hybrid, "_in_memory_cache", None),
            mock.patch.object(hybrid, "_extra_ingested_docs", []),
            mock.patch.object(hybrid, "_deleted_doc_ids", set()),
            mock.patch.object(hybrid, "get_db_connection", side_effect=RuntimeError("no db")),
            mock.patch("app.ingestion.service.get_db_connection", side_effect=RuntimeError("no db")),
            mock.patch.object(embedder, "_deterministic_feature_embedding", side_effect=_no_offline_vectors),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)


class ColdStartTests(_RealKey):
    def test_cold_start_makes_no_embedding_requests_for_the_corpus(self) -> None:
        from app.ingestion.service import ingest_documents

        with mock.patch.object(EmbeddingService, "_request", side_effect=_forbidden), mock.patch(
            "google.genai.Client", side_effect=_forbidden
        ):
            # What the app does at start-up without a database: seed, then build the index.
            ingest_documents(load_corpus_documents())
            entries = hybrid._get_in_memory_corpus_index()
        self.assertEqual(len(entries), len(corpus_embedding_texts()))
        self.assertTrue(all(vec is not None and len(vec) == 768 for _chunk, vec in entries))
        self.assertEqual(embedder._EMBEDDING_CACHE, {})  # saved vectors never enter the shared cache

    def test_strict_mode_never_uses_the_saved_vectors(self) -> None:
        text = corpus_embedding_texts()[0]
        strict = EmbeddingService(strict=True)
        with mock.patch.object(strict, "_embed_strict", return_value=[[1.0, 0.0]]) as request:
            self.assertEqual(strict.embed_documents([text]), [[1.0, 0.0]])
        request.assert_called_once_with([text], "RETRIEVAL_DOCUMENT")

    def test_only_new_text_is_sent(self) -> None:
        corpus_text = corpus_embedding_texts()[0]
        new = [0.0] * 767 + [1.0]
        with mock.patch.object(EmbeddingService, "_request", return_value=[new]) as request:
            vectors = EmbeddingService().embed_documents([corpus_text, "a visitor's new text"])
        request.assert_called_once_with(["a visitor's new text"], "RETRIEVAL_DOCUMENT", 1)
        self.assertEqual(vectors[1], new)
        self.assertEqual(len(vectors[0]), 768)

    def test_vectors_for_another_model_are_ignored(self) -> None:
        other = Settings(gemini_api_key=FAKE_KEY, embedding_model="another-model")
        with mock.patch.object(embedder, "get_settings", return_value=other), self.assertLogs(
            "app.ingestion.embedder", level="WARNING"
        ):
            self.assertEqual(EmbeddingService()._saved(), {})


class RateLimitTests(_RealKey):
    """A 429 leaves the query or upload to keyword search; no offline vector is ever made."""

    def _rate_limited(self):
        return mock.patch("google.genai.Client", side_effect=RateLimited("429 RESOURCE_EXHAUSTED"))

    def test_429_on_the_query_gives_keyword_only_search(self) -> None:
        keyword_only: list = []
        with self._rate_limited(), self.assertLogs("app.ingestion.embedder", level="WARNING"):
            results, _, _ = hybrid.retrieve_candidates_with_timing(
                "default ef_construction for HNSW", mode="hybrid", top_k=5, use_reranker=False,
                query_expansion=False, keyword_only_out=keyword_only,
            )
        self.assertEqual(keyword_only, ["default ef_construction for HNSW"])
        self.assertTrue(results)
        self.assertTrue(all(r.dense_score is None and r.sparse_score is not None for r in results))
        self.assertEqual(results[0].document_id, "doc_pgvector_indexing")

    def test_dense_mode_also_falls_back_to_keywords(self) -> None:
        keyword_only: list = []
        with self._rate_limited(), self.assertLogs("app.ingestion.embedder", level="WARNING"):
            results, _, _ = hybrid.retrieve_candidates_with_timing(
                "default ef_construction for HNSW", mode="dense", use_reranker=False,
                query_expansion=False, keyword_only_out=keyword_only,
            )
        self.assertTrue(results and all(r.sparse_score is not None for r in results))
        self.assertEqual(len(keyword_only), 1)

    def test_a_failed_query_is_not_cached(self) -> None:
        good = mock.Mock()
        good.models.embed_content.return_value = mock.Mock(embeddings=[mock.Mock(values=[1.0] + [0.0] * 767)])
        with self._rate_limited(), self.assertLogs("app.ingestion.embedder", level="WARNING"):
            self.assertIsNone(EmbeddingService().embed_query("q"))
        with mock.patch("google.genai.Client", return_value=good):
            self.assertEqual(len(EmbeddingService().embed_query("q")), 768)
        self.assertEqual(embedder._failed_requests, 1)

    def test_429_on_an_upload_leaves_it_to_keyword_search_and_never_mixes_vectors(self) -> None:
        with self._rate_limited(), self.assertLogs("app.ingestion.embedder", level="WARNING"):
            hybrid.register_in_memory_documents([UPLOAD])
            entries = hybrid._get_in_memory_corpus_index()
        upload = [vec for chunk, vec in entries if chunk.document_id == "upload_doc"]
        corpus = [vec for chunk, vec in entries if chunk.document_id != "upload_doc"]
        self.assertTrue(upload and all(vec is None for vec in upload))
        self.assertTrue(corpus and all(vec is not None for vec in corpus))
        self.assertEqual(embedder._EMBEDDING_CACHE, {})
        # The upload is still found by its words, and dense search skips it instead of failing.
        query_vec = corpus[0]
        dense = hybrid._in_memory_dense_search(query_vec, limit=200, session_id="visitor-1")
        self.assertNotIn("upload_doc", {c.document_id for c in dense})
        sparse = hybrid._in_memory_sparse_search("blue garage parking", session_id="visitor-1")
        self.assertEqual(sparse[0].document_id, "upload_doc")

    def test_strict_mode_still_raises(self) -> None:
        with self._rate_limited(), mock.patch("app.retry.time.sleep"), self.assertLogs("app.retry", level="WARNING"):
            with self.assertRaises(EmbeddingError):
                EmbeddingService(strict=True).embed_query("q")


class OfflinePreviewTests(unittest.TestCase):
    """Without a key, documents and queries both use offline hash vectors, as before."""

    def test_no_key_uses_offline_vectors_for_both(self) -> None:
        settings = Settings(gemini_api_key="your_gemini_api_key_here")
        with mock.patch.object(embedder, "get_settings", return_value=settings), mock.patch(
            "google.genai.Client", side_effect=_forbidden
        ):
            text = corpus_embedding_texts()[0]
            doc_vec = EmbeddingService().embed_documents([text])[0]
            self.assertEqual(doc_vec, embedder._deterministic_feature_embedding(text, 768))
            self.assertNotEqual(doc_vec, load_saved_vectors()[2][text_key(text)])
            self.assertEqual(EmbeddingService().embed_query("q"), embedder._deterministic_feature_embedding("q", 768))
            self.assertEqual(embedder.embedding_status()["model"], "offline-hash")


class SearchRouteTests(_RealKey):
    def test_search_and_ask_report_keyword_only(self) -> None:
        from fastapi.testclient import TestClient

        from app.main import app
        from app.security import reset_rate_limits

        logging.getLogger().setLevel(logging.WARNING)
        reset_rate_limits()
        client = TestClient(app, raise_server_exceptions=False)
        with mock.patch.dict(os.environ, {"DISABLE_GEMINI_RERANKER": "1", "DISABLE_NEURAL_RERANKER": "1"}), \
                self._rate_limited_client(), self.assertLogs("app.ingestion.embedder", level="WARNING"):
            body = client.post("/api/v1/search", json={"query": "default ef_construction for HNSW"}).json()
        self.assertTrue(body["keyword_only"])
        self.assertTrue(body["results"])

    def _rate_limited_client(self):
        return mock.patch("google.genai.Client", side_effect=RateLimited("429"))


if __name__ == "__main__":
    unittest.main()
