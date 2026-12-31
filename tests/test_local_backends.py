"""Load the real cross-encoder and embedded Postgres. Opt in with RUN_LOCAL_BACKENDS=1."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parent.parent

CROSS_ENCODER = """
from app.retrieval.reranker import rerank_chunks
from app.schemas import RetrievedChunk
chunks = [
    RetrievedChunk(chunk_id=str(n), document_id="d", document_title="D", source="s", chunk_index=n, content=text)
    for n, text in enumerate(["Cafes open at nine.", "The default ef_construction for HNSW is 64."])
]
ranked = rerank_chunks("What is the default ef_construction?", chunks, reranker="cross-encoder")
assert ranked[0].chunk_id == "1", ranked
"""

POSTGRES = """
from app.config import get_settings
get_settings().database_url = ""
from app.ingestion.seed import seed_corpus
from app.retrieval.hybrid import retrieve_candidates_with_timing
seed_corpus(strict=True)
for mode in ("dense", "sparse", "hybrid"):
    found, _, _ = retrieve_candidates_with_timing(
        "default ef_construction for HNSW", mode=mode, use_reranker=False, strict=True
    )
    ids = [c.chunk_id for c in found[:3]]
    assert "doc_pgvector_indexing::chunk_002" in ids, (mode, ids)
"""


@unittest.skipUnless(os.getenv("RUN_LOCAL_BACKENDS") == "1", "set RUN_LOCAL_BACKENDS=1 to run")
class LocalBackendTests(unittest.TestCase):
    def _run(self, code: str, **env: str) -> None:
        # A separate process, so the loaded model and database don't leak into other tests.
        offline = {"GEMINI_API_KEY": "your_gemini_api_key_here", "DISABLE_GEMINI_EMBEDDINGS": "1"}
        done = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            cwd=ROOT, env={**os.environ, **offline, **env}, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])

    def test_cross_encoder_ranks_the_answer_first(self) -> None:
        self._run(CROSS_ENCODER, DISABLE_NEURAL_RERANKER="0")

    def test_embedded_postgres_seeds_and_searches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._run(POSTGRES, USE_EMBEDDED_PG="true", EMBEDDED_PG_DATA_DIR=str(Path(tmp) / "pg"))


if __name__ == "__main__":
    unittest.main()
