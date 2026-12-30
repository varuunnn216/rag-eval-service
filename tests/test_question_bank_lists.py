import unittest
from unittest.mock import patch

from eval import question_bank


class ListFieldCoercionTests(unittest.TestCase):
    """key_facts / expected_chunk_ids given as a bare string must not be split into characters."""

    def setUp(self) -> None:
        self.synthetic = [{"id": "syn_1", "status": "draft", "question": "Existing?", "key_facts": ["old"]}]
        patches = [
            patch.object(question_bank, "load_synthetic_questions", side_effect=lambda: [dict(q) for q in self.synthetic]),
            patch.object(question_bank, "load_golden_questions", return_value=[]),
            patch.object(question_bank, "_resolve_chunk_lookup", return_value={}),
            patch.object(question_bank, "_save_synthetic_questions"),
            patch.object(question_bank, "_save_golden_questions"),
        ]
        started = [p.start() for p in patches]
        self.save_syn = started[3]
        for p in patches:
            self.addCleanup(p.stop)

    def test_add_manual_question_keeps_string_key_fact_whole(self) -> None:
        rec = question_bank.add_manual_question(
            {"question": "How long is the warranty?", "key_facts": "12 days", "expected_chunk_ids": "doc_a::chunk_001"}
        )
        self.assertEqual(rec["key_facts"], ["12 days"])
        self.assertEqual(rec["expected_chunk_ids"], ["doc_a::chunk_001"])
        self.assertEqual(rec["gold_refs"][0]["doc_id"], "doc_a")

    def test_add_manual_question_drops_blank_entries(self) -> None:
        rec = question_bank.add_manual_question(
            {"question": "Q?", "key_facts": [" 12 days ", "", None, "   "], "expected_chunk_ids": ["", "c1"]}
        )
        self.assertEqual(rec["key_facts"], ["12 days"])
        self.assertEqual(rec["expected_chunk_ids"], ["c1"])

    def test_add_manual_question_rejects_non_list_types(self) -> None:
        with self.assertRaises(ValueError):
            question_bank.add_manual_question({"question": "Q?", "key_facts": {"a": 1}})
        self.save_syn.assert_not_called()

    def test_update_question_accepts_string_fields(self) -> None:
        rec = question_bank.update_question("syn_1", {"key_facts": "30 days", "expected_chunk_ids": "doc_b::chunk_002"})
        self.assertEqual(rec["key_facts"], ["30 days"])
        self.assertEqual(rec["expected_chunk_ids"], ["doc_b::chunk_002"])

    def test_update_question_rejects_non_list_types_without_writing(self) -> None:
        with self.assertRaises(ValueError):
            question_bank.update_question("syn_1", {"expected_chunk_ids": 42})
        self.save_syn.assert_not_called()

    def test_stored_string_key_facts_load_as_one_fact(self) -> None:
        rec = question_bank.normalize_question_record({"id": "x", "question": "Q?", "key_facts": "5 GHz"})
        self.assertEqual(rec["key_facts"], ["5 GHz"])

    def test_stored_malformed_list_field_does_not_raise(self) -> None:
        rec = question_bank.normalize_question_record({"id": "x", "question": "Q?", "key_facts": {"bad": True}})
        self.assertEqual(rec["key_facts"], [])


if __name__ == "__main__":
    unittest.main()
