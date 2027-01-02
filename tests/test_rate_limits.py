import os
import unittest
from unittest import mock

from app import security
from app.security import (
    check_ask_rate_limit,
    check_daily_ingest_cap,
    check_daily_llm_cap,
    check_ingest_rate_limit,
    check_login_rate_limit,
    check_rate_limit,
    reset_rate_limits,
)


class TestSlidingWindowRateLimits(unittest.TestCase):
    def setUp(self) -> None:
        reset_rate_limits()

    def tearDown(self) -> None:
        reset_rate_limits()

    def test_blocks_after_limit_and_recovers_after_window(self) -> None:
        clock = [1000.0]
        with mock.patch.object(security.time, "monotonic", side_effect=lambda: clock[0]):
            self.assertTrue(check_rate_limit("1.2.3.4", limit=2, window_seconds=60))
            self.assertTrue(check_rate_limit("1.2.3.4", limit=2, window_seconds=60))
            self.assertFalse(check_rate_limit("1.2.3.4", limit=2, window_seconds=60))
            clock[0] += 61
            self.assertTrue(check_rate_limit("1.2.3.4", limit=2, window_seconds=60))

    def test_limits_are_per_ip_and_per_bucket(self) -> None:
        self.assertTrue(check_login_rate_limit("10.0.0.1", limit=1))
        self.assertFalse(check_login_rate_limit("10.0.0.1", limit=1))
        # Another IP and other buckets are unaffected.
        self.assertTrue(check_login_rate_limit("10.0.0.2", limit=1))
        self.assertTrue(check_rate_limit("10.0.0.1", limit=1))
        self.assertTrue(check_ingest_rate_limit("10.0.0.1", limit=1))
        self.assertTrue(check_ask_rate_limit("10.0.0.1", limit=1))

    def test_missing_ip_shares_unknown_bucket(self) -> None:
        self.assertTrue(check_rate_limit("", limit=1))
        self.assertFalse(check_rate_limit("", limit=1))


class TestDailyCaps(unittest.TestCase):
    def setUp(self) -> None:
        reset_rate_limits()

    def tearDown(self) -> None:
        reset_rate_limits()

    def test_cap_from_env_is_enforced(self) -> None:
        with mock.patch.dict(os.environ, {"DEMO_DAILY_LLM_CAP": "2"}):
            self.assertEqual(check_daily_llm_cap(), (True, ""))
            self.assertEqual(check_daily_llm_cap(), (True, ""))
            ok, msg = check_daily_llm_cap()
        self.assertFalse(ok)
        self.assertIn("Daily demo limit", msg)

    def test_zero_cap_disables_limit(self) -> None:
        with mock.patch.dict(os.environ, {"DEMO_DAILY_LLM_CAP": "0"}):
            for _ in range(5):
                self.assertTrue(check_daily_llm_cap()[0])

    def test_malformed_cap_falls_back_to_default(self) -> None:
        for raw in ("abc", "-3", "1.5", "\u00b2"):
            with self.subTest(raw=raw):
                reset_rate_limits()
                with mock.patch.dict(os.environ, {"DEMO_DAILY_LLM_CAP": raw}):
                    # Default LLM cap is 500, so a couple of calls must succeed.
                    with self.assertLogs("app.security", level="WARNING") as logs:
                        self.assertTrue(check_daily_llm_cap()[0])
                    self.assertIn("DEMO_DAILY_LLM_CAP", logs.output[0])
                    self.assertIn("using 500", logs.output[0])
                    self.assertTrue(check_daily_llm_cap()[0])

    def test_unset_or_blank_cap_uses_default_without_warning(self) -> None:
        for raw in ("", "   "):
            with self.subTest(raw=raw):
                with mock.patch.dict(os.environ, {"DEMO_DAILY_INGEST_CAP": raw}):
                    with self.assertNoLogs("app.security", level="WARNING"):
                        self.assertTrue(check_daily_ingest_cap()[0])


if __name__ == "__main__":
    unittest.main()
