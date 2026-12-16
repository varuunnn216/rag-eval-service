"""Offline unit tests for Settings.validate()."""

import unittest
from dataclasses import replace

from app.config import Settings


class TestConfigValidation(unittest.TestCase):
    def test_defaults_are_valid(self) -> None:
        self.assertIsInstance(Settings().validate(), Settings)

    def test_overlap_must_be_smaller_than_chunk_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "CHUNK_OVERLAP_TOKENS"):
            replace(Settings(), chunk_size_tokens=100, chunk_overlap_tokens=100).validate()

    def test_candidate_pool_must_cover_top_k(self) -> None:
        with self.assertRaisesRegex(ValueError, "DEFAULT_CANDIDATE_POOL"):
            replace(Settings(), default_candidate_pool=3, default_top_k=5).validate()

    def test_weights_cannot_both_be_zero(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot both be 0"):
            replace(Settings(), dense_weight=0.0, sparse_weight=0.0).validate()

    def test_reports_all_errors_at_once(self) -> None:
        bad = replace(Settings(), rrf_k=0, rerank_max_chunks=0)
        with self.assertRaises(ValueError) as ctx:
            bad.validate()
        self.assertIn("RRF_K", str(ctx.exception))
        self.assertIn("RERANK_MAX_CHUNKS", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
