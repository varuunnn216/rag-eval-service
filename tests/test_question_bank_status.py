import unittest
from unittest.mock import patch

from eval import question_bank


class BulkUpdateStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic = [
            {"id": "syn_1", "status": "draft", "needs_review": True},
            {"id": "syn_2", "status": "draft", "needs_review": True},
        ]
        self.golden = [{"id": "q01", "status": "approved"}]
        patches = [
            patch.object(question_bank, "load_synthetic_questions", side_effect=lambda: self.synthetic),
            patch.object(question_bank, "load_golden_questions", side_effect=lambda: self.golden),
            patch.object(question_bank, "_save_synthetic_questions"),
            patch.object(question_bank, "_save_golden_questions"),
        ]
        self.mocks = [p.start() for p in patches]
        for p in patches:
            self.addCleanup(p.stop)

    def test_unknown_status_is_rejected_without_writing(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            question_bank.bulk_update_status(["syn_1"], "aproved")
        message = str(ctx.exception)
        self.assertIn("aproved", message)
        for status in question_bank.VALID_STATUSES:
            self.assertIn(status, message)
        self.assertEqual(self.synthetic[0]["status"], "draft")
        self.mocks[2].assert_not_called()
        self.mocks[3].assert_not_called()

    def test_approving_clears_needs_review_and_counts_matches(self) -> None:
        count = question_bank.bulk_update_status(["syn_1", "q01", "missing"], "approved")
        self.assertEqual(count, 2)
        self.assertEqual(self.synthetic[0]["status"], "approved")
        self.assertFalse(self.synthetic[0]["needs_review"])
        self.assertEqual(self.synthetic[1]["status"], "draft")
        self.mocks[2].assert_called_once()
        self.mocks[3].assert_called_once()

    def test_no_matches_skips_saving(self) -> None:
        self.assertEqual(question_bank.bulk_update_status(["nope"], "rejected"), 0)
        self.mocks[2].assert_not_called()
        self.mocks[3].assert_not_called()


if __name__ == "__main__":
    unittest.main()
