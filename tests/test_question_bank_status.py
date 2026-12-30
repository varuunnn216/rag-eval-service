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


class AddManualQuestionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic = [{"id": "syn_1", "status": "draft", "question": "Existing?"}]
        self.golden = [{"id": "q01", "status": "approved", "question": "Golden?"}]
        patches = [
            patch.object(question_bank, "load_synthetic_questions", side_effect=lambda: list(self.synthetic)),
            patch.object(question_bank, "load_golden_questions", side_effect=lambda: list(self.golden)),
            patch.object(question_bank, "_resolve_chunk_lookup", return_value={}),
            patch.object(question_bank, "_save_synthetic_questions"),
        ]
        started = [p.start() for p in patches]
        self.save = started[-1]
        for p in patches:
            self.addCleanup(p.stop)

    def test_blank_question_is_rejected(self) -> None:
        for blank in ("", "   ", None):
            with self.subTest(question=blank):
                with self.assertRaises(ValueError):
                    question_bank.add_manual_question({"question": blank})
        self.save.assert_not_called()

    def test_duplicate_id_is_rejected(self) -> None:
        for taken in ("q01", "syn_1", " syn_1 "):
            with self.subTest(id=taken):
                with self.assertRaises(ValueError) as ctx:
                    question_bank.add_manual_question({"id": taken, "question": "New question?"})
                self.assertIn(taken.strip(), str(ctx.exception))
        self.save.assert_not_called()

    def test_valid_question_is_saved_with_requested_id(self) -> None:
        rec = question_bank.add_manual_question({"id": " manual_1 ", "question": " How long is the warranty? "})
        self.assertEqual(rec["id"], "manual_1")
        self.assertEqual(rec["question"], "How long is the warranty?")
        self.save.assert_called_once()

    def test_generated_id_when_none_supplied(self) -> None:
        rec = question_bank.add_manual_question({"question": "What is RRF?"})
        self.assertTrue(rec["id"].startswith("syn_"))


class UpdateQuestionValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic = [{"id": "syn_1", "status": "draft", "question": "Existing?"}]
        patches = [
            patch.object(question_bank, "load_synthetic_questions", side_effect=lambda: [dict(q) for q in self.synthetic]),
            patch.object(question_bank, "load_golden_questions", return_value=[]),
            patch.object(question_bank, "_resolve_chunk_lookup", return_value={}),
            patch.object(question_bank, "_save_synthetic_questions"),
            patch.object(question_bank, "_save_golden_questions"),
        ]
        started = [p.start() for p in patches]
        self.save_syn, self.save_gold = started[-2], started[-1]
        for p in patches:
            self.addCleanup(p.stop)

    def test_unknown_status_is_rejected_without_writing(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            question_bank.update_question("syn_1", {"status": "aproved"})
        self.assertIn("aproved", str(ctx.exception))
        self.save_syn.assert_not_called()
        self.save_gold.assert_not_called()

    def test_blank_question_is_rejected_without_writing(self) -> None:
        for blank in ("", "   "):
            with self.subTest(question=blank):
                with self.assertRaises(ValueError):
                    question_bank.update_question("syn_1", {"question": blank})
        self.save_syn.assert_not_called()

    def test_valid_status_update_is_saved(self) -> None:
        rec = question_bank.update_question("syn_1", {"status": "approved", "question": None})
        self.assertEqual(rec["status"], "approved")
        self.assertEqual(rec["question"], "Existing?")
        self.save_syn.assert_called_once()


class BulkUpdateIdsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.synthetic = [{"id": "syn_1", "status": "draft", "needs_review": True}]
        patches = [
            patch.object(question_bank, "load_synthetic_questions", side_effect=lambda: self.synthetic),
            patch.object(question_bank, "load_golden_questions", return_value=[]),
            patch.object(question_bank, "_save_synthetic_questions"),
            patch.object(question_bank, "_save_golden_questions"),
        ]
        started = [p.start() for p in patches]
        self.save_syn = started[2]
        for p in patches:
            self.addCleanup(p.stop)

    def test_single_string_id_is_one_id(self) -> None:
        self.assertEqual(question_bank.bulk_update_status("syn_1", "approved"), 1)
        self.assertEqual(self.synthetic[0]["status"], "approved")

    def test_missing_ids_update_nothing(self) -> None:
        self.assertEqual(question_bank.bulk_update_status(None, "approved"), 0)
        self.save_syn.assert_not_called()

    def test_non_list_ids_are_rejected(self) -> None:
        for bad in ({"id": "syn_1"}, 7):
            with self.subTest(ids=bad):
                with self.assertRaises(ValueError) as ctx:
                    question_bank.bulk_update_status(bad, "approved")
                self.assertIn("ids", str(ctx.exception))
        self.save_syn.assert_not_called()
