"""Offline unit tests for Settings.validate()."""

import os
import unittest
from unittest import mock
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

    def test_rerank_scores_must_be_in_unit_interval(self) -> None:
        for field, name in (("rerank_min_score", "RERANK_MIN_SCORE"), ("rerank_abstain_score", "RERANK_ABSTAIN_SCORE")):
            for bad in (-0.1, 1.5):
                with self.subTest(field=field, value=bad):
                    with self.assertRaisesRegex(ValueError, name):
                        replace(Settings(), **{field: bad}).validate()
            replace(Settings(), **{field: 0.0}).validate()
            replace(Settings(), **{field: 1.0}).validate()

    def test_embedding_and_floor_settings_are_checked(self) -> None:
        cases = (
            ({"embedding_dim": 0}, "EMBEDDING_DIM"),
            ({"min_sparse_score": -0.01}, "MIN_SPARSE_SCORE"),
            ({"min_chunk_tokens": -1}, "MIN_CHUNK_TOKENS"),
        )
        for overrides, name in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, name):
                    replace(Settings(), **overrides).validate()

    def test_reports_all_errors_at_once(self) -> None:
        bad = replace(Settings(), rrf_k=0, rerank_max_chunks=0)
        with self.assertRaises(ValueError) as ctx:
            bad.validate()
        self.assertIn("RRF_K", str(ctx.exception))
        self.assertIn("RERANK_MAX_CHUNKS", str(ctx.exception))


class TestConfigFromEnv(unittest.TestCase):
    def _from_env(self, **env: str) -> Settings:
        # Skip the repo's .env so the test only sees the variables it sets.
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch("app.config._load_dotenv_file"):
            return Settings.from_env()

    def test_unparseable_int_names_the_variable(self) -> None:
        with self.assertRaisesRegex(ValueError, r"CHUNK_SIZE_TOKENS must be an integer, got 'abc'"):
            self._from_env(CHUNK_SIZE_TOKENS="abc")

    def test_unparseable_float_names_the_variable(self) -> None:
        with self.assertRaisesRegex(ValueError, r"DENSE_WEIGHT must be a number, got 'heavy'"):
            self._from_env(DENSE_WEIGHT="heavy")

    def test_non_finite_float_is_rejected(self) -> None:
        for raw in ("nan", "inf", "-Infinity"):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, r"DENSE_WEIGHT must be a finite number"):
                    self._from_env(DENSE_WEIGHT=raw)

    def test_bool_accepts_on_and_off(self) -> None:
        self.assertTrue(self._from_env(DEMO_MODE="on").demo_mode)
        self.assertFalse(self._from_env(USE_EMBEDDED_PG="OFF").use_embedded_pg)
        self.assertFalse(self._from_env(USE_EMBEDDED_PG="0").use_embedded_pg)

    def test_unrecognised_bool_names_the_variable(self) -> None:
        with self.assertRaisesRegex(ValueError, r"USE_EMBEDDED_PG must be one of .*got 'ture'"):
            self._from_env(USE_EMBEDDED_PG="ture")

    def test_blank_values_fall_back_to_defaults(self) -> None:
        s = self._from_env(CHUNK_SIZE_TOKENS="", RERANK_MIN_SCORE="  ", USE_EMBEDDED_PG="")
        self.assertEqual(s.chunk_size_tokens, 350)
        self.assertEqual(s.rerank_min_score, 0.25)
        self.assertTrue(s.use_embedded_pg)

    def test_values_are_stripped_and_parsed(self) -> None:
        s = self._from_env(DEFAULT_TOP_K=" 7 ", DEFAULT_CANDIDATE_POOL="30", DEMO_MODE=" Yes ")
        self.assertEqual(s.default_top_k, 7)
        self.assertEqual(s.default_candidate_pool, 30)
        self.assertTrue(s.demo_mode)

    def test_abstain_score_defaults_to_min_rerank_score(self) -> None:
        s = self._from_env(RERANK_MIN_SCORE="0.4")
        self.assertEqual(s.rerank_abstain_score, 0.4)


class TestEnvFlag(unittest.TestCase):
    def test_truthy_spellings_enable_the_switch(self) -> None:
        from app.config import env_flag

        for raw in ("1", "true", "YES", "on", " On "):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {"DISABLE_GEMINI_RERANKER": raw}):
                self.assertTrue(env_flag("DISABLE_GEMINI_RERANKER"))

    def test_other_values_leave_the_switch_off(self) -> None:
        from app.config import env_flag

        for raw in ("", "0", "off", "no", "maybe"):
            with self.subTest(raw=raw), mock.patch.dict(os.environ, {"DISABLE_GEMINI_RERANKER": raw}):
                self.assertFalse(env_flag("DISABLE_GEMINI_RERANKER"))
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertFalse(env_flag("DISABLE_GEMINI_RERANKER"))


if __name__ == "__main__":
    unittest.main()
