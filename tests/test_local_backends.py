"""Load the real cross-encoder and embedded Postgres. Opt in with RUN_LOCAL_BACKENDS=1."""

import json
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

# A whole Gemini-mode run with a fake Gemini that always takes the longest path: every first
# answer is a refusal and every first verdict is invalid. Counts the requests it receives.
WORST_CASE_RUN = """
import collections, json, os
from types import SimpleNamespace as NS
from unittest import mock
from app.config import get_settings
get_settings().database_url = ""
from app.generation.generator import ABSTENTION_MESSAGE
from eval import budget, runner

requests = collections.Counter()
seen = set()

class FakeModels:
    def embed_content(self, model, contents, config):
        requests["Embeddings"] += 1
        return NS(embeddings=[NS(values=[1.0] + [0.0] * 767) for _ in contents])

    def generate_content(self, model, contents, config):
        judging = config.response_mime_type == "application/json"
        requests["Judge" if judging else "Answers"] += 1
        if judging:
            if "previous reply was not valid" not in contents:
                text = "not json"
            elif "REFERENCE ANSWER" in contents:
                text = json.dumps({"reason": "r", "verdict": "partial"})
            else:
                text = json.dumps({"claims": [{"claim": "c", "supported": True, "evidence": "e"}]})
        else:
            question = contents.rsplit("Question: ", 1)[1]
            text = ABSTENTION_MESSAGE if question not in seen else "An answer [1]."
            seen.add(question)
        return NS(text=text, usage_metadata=None, candidates=[NS(finish_reason=NS(name="STOP"))])

ids = os.environ["QUESTION_IDS"].split(",")
configs = [c for c in runner.ABLATION_CONFIGS if c["name"] == "hybrid_rrf_rerank"]
limit = {
    r["type"]: r["calls"]
    for r in budget.max_gemini_calls(runner._select_questions(ids), configs, "lexical", "gemini-3.6-flash")
}
with mock.patch("google.genai.Client", return_value=NS(models=FakeModels())), mock.patch(
    "socket.getaddrinfo", side_effect=AssertionError("network used")
):
    payload = runner.run_evaluation_suite(
        output_dir=__import__("pathlib").Path(os.environ["OUT"]), selected_config="hybrid_rrf_rerank",
        answerer="gemini", reranker="lexical", use_cache=False, question_ids=ids,
    )
print(json.dumps({"requests": requests, "limit": limit, "metadata": payload["metadata"],
                  "judged": payload["ablation_runs"]["hybrid_rrf_rerank"]["judged_correctness"]}))
"""


@unittest.skipUnless(os.getenv("RUN_LOCAL_BACKENDS") == "1", "set RUN_LOCAL_BACKENDS=1 to run")
class LocalBackendTests(unittest.TestCase):
    def _run(self, code: str, **env: str) -> str:
        # A separate process, so the loaded model and database don't leak into other tests.
        offline = {"GEMINI_API_KEY": "your_gemini_api_key_here", "DISABLE_GEMINI_EMBEDDINGS": "1"}
        done = subprocess.run(
            [sys.executable, "-W", "ignore", "-c", code],
            cwd=ROOT, env={**os.environ, **offline, **env}, capture_output=True, text=True, timeout=300,
        )
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])
        return done.stdout

    def test_cross_encoder_ranks_the_answer_first(self) -> None:
        self._run(CROSS_ENCODER, DISABLE_NEURAL_RERANKER="0")

    def test_embedded_postgres_seeds_and_searches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self._run(POSTGRES, USE_EMBEDDED_PG="true", EMBEDDED_PG_DATA_DIR=str(Path(tmp) / "pg"))

    def test_gemini_run_stays_within_the_dry_run_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = self._run(
                WORST_CASE_RUN, GEMINI_API_KEY="fake-key", DISABLE_GEMINI_EMBEDDINGS="0", USE_EMBEDDED_PG="true",
                EMBEDDED_PG_DATA_DIR=str(Path(tmp) / "pg"), OUT=str(Path(tmp) / "out"), QUESTION_IDS="q01,q02,q35",
            )
            result = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(set(result["requests"]), set(result["limit"]))
        for kind, sent in result["requests"].items():
            self.assertLessEqual(sent, result["limit"][kind], kind)
        # Embeddings don't depend on the replies, so that count must match exactly.
        self.assertEqual(result["requests"]["Embeddings"], result["limit"]["Embeddings"])
        self.assertEqual(sum(result["judged"].values()), 3)
        self.assertEqual(result["metadata"]["search_backend"], "postgres")
        self.assertEqual(result["metadata"]["embeddings"], "gemini-embedding-001")


if __name__ == "__main__":
    unittest.main()
