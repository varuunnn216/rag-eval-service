"""The hard question files, running them through the runner, and judging partly answerable questions."""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
import unicodedata
from unittest import mock

from app.config import Settings
from app.schemas import AskResponse
from eval import judge as judge_module
from eval import judge_check, runner
from eval.cache import ResponseCache
from eval.judge import (
    CORRECTNESS_SYSTEM_PROMPT,
    FAITHFULNESS_SYSTEM_PROMPT,
    PARTLY_ANSWERABLE_SYSTEM_PROMPT,
    GeminiJudge,
    judge_response,
)

EVAL_DIR = Path(__file__).resolve().parent.parent / "eval"
FILES = {split: EVAL_DIR / f"hard_questions_{split}.json" for split in ("dev", "held_out")}
FAKE_KEY = "fake-key-for-tests"


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower().replace("`", "")
    return re.sub(r"\s+", " ", re.sub(r"(\d),(?=\d{3})", r"\1", text))


class QuestionFileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.splits = {split: runner.load_question_file(path) for split, path in FILES.items()}
        cls.chunks = judge_check.corpus_chunks()

    def test_combined_file_is_gone(self) -> None:
        self.assertFalse((EVAL_DIR / "hard_questions.json").exists())

    def test_splits_have_the_same_mix_and_no_shared_ids(self) -> None:
        mixes = {
            split: sorted((q["category"], q["chained"]) for q in qs) for split, qs in self.splits.items()
        }
        self.assertEqual(mixes["dev"], mixes["held_out"])
        ids = [q["id"] for qs in self.splits.values() for q in qs]
        self.assertEqual(len(ids), len(set(ids)))
        for split, qs in self.splits.items():
            self.assertTrue(all(q["split"] == split for q in qs))

    def test_chunks_exist_and_key_facts_are_in_them(self) -> None:
        for q in (q for qs in self.splits.values() for q in qs):
            with self.subTest(q=q["id"]):
                for cid in q["expected_chunk_ids"]:
                    self.assertIn(cid, self.chunks)
                docs = {cid.split("::")[0] for cid in q["expected_chunk_ids"]}
                if q["category"] == "cross_document":
                    self.assertGreaterEqual(len(docs), 2)
                text = _norm(" ".join(self.chunks[c][1].heading + " " + self.chunks[c][1].content
                                      for c in q["expected_chunk_ids"]))
                for fact in q["key_facts"]:
                    if fact not in q.get("derived_facts", {}):
                        self.assertIn(_norm(fact), text)

    def test_partly_answerable_questions_name_the_missing_part(self) -> None:
        for q in (q for qs in self.splits.values() for q in qs):
            self.assertEqual(q["category"] == "partly_answerable", bool(q.get("missing_part")), q["id"])
            self.assertFalse(q["should_abstain"])

    def test_edited_questions(self) -> None:
        held = {q["id"]: q for q in self.splits["held_out"]}
        self.assertIn("replace a word in a chunk's body text with a different searchable word", held["hq08"]["question"])
        self.assertIn("points balance in an app", held["hq22"]["question"])
        self.assertEqual(held["hq22"]["key_facts"], ["10 points"])

    def test_incomplete_file_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.json"
            path.write_text(json.dumps({"questions": [{"id": "x", "question": "?"}]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "lacks"):
                runner.load_question_file(path)


class QuestionFileRunTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        sent = (
            "[System Instruction]\nS\n\n[User Prompt]\nContext Chunks:\n\n"
            "[1] Document: A (ID: doc_a::chunk_001 | Section: H)\ntext\n\n---\n\n"
            "[2] Document: B (ID: doc_b::chunk_002)\ntext\n\nQuestion: q?\n\nAnswer (concise):"
        )
        for patcher in (
            mock.patch.object(runner, "answer_question", return_value=AskResponse(question="q", answer="A", prompt_sent=sent)),
            mock.patch.object(runner, "_search_backend", return_value="in-memory"),
            mock.patch("app.ingestion.service.list_documents", return_value=[]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.file = self.dir / "hard_questions_dev.json"
        questions = [
            {"id": "h1", "question": "q?", "expected_answer": "a", "key_facts": [], "should_abstain": False,
             "category": "cross_document", "expected_chunk_ids": ["doc_a::chunk_001", "doc_b::chunk_002"]},
            {"id": "h2", "question": "q?", "expected_answer": "a", "key_facts": [], "should_abstain": False,
             "category": "partly_answerable", "expected_chunk_ids": ["doc_c::chunk_003"], "missing_part": "m"},
        ]
        self.file.write_text(json.dumps({"questions": questions}), encoding="utf-8")

    def test_writes_its_own_report_and_leaves_the_main_one_alone(self) -> None:
        for name in ("latest_eval_report.json", "latest_eval_report.md"):
            (self.dir / name).write_text("main report", encoding="utf-8")
        payload = runner.run_evaluation_suite(
            output_dir=self.dir, selected_config="hybrid_rrf_rerank", seed=False, question_file=self.file
        )
        for name in ("latest_eval_report.json", "latest_eval_report.md"):
            self.assertEqual((self.dir / name).read_text(encoding="utf-8"), "main report")
        saved = json.loads((self.dir / "hard_questions_dev_eval_report.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["question_set"], saved["dataset_size"]), ("hard_questions_dev", 2))
        md = (self.dir / "hard_questions_dev_eval_report.md").read_text(encoding="utf-8")
        self.assertIn("(2-Question `hard_questions_dev`)", md)
        self.assertIn("`partly_answerable`", md)
        rows = {q["id"]: q for q in payload["ablation_runs"]["hybrid_rrf_rerank"]["questions"]}
        self.assertEqual(rows["h1"]["sent_chunk_ids"], ["doc_a::chunk_001", "doc_b::chunk_002"])
        self.assertTrue(rows["h1"]["expected_chunks_sent"])
        self.assertFalse(rows["h2"]["expected_chunks_sent"])

    def test_cli_rejects_both_question_options(self) -> None:
        err = io.StringIO()
        with mock.patch.object(runner, "run_evaluation_suite") as suite, contextlib.redirect_stderr(err), \
                self.assertRaises(SystemExit):
            runner.main(["--questions", "q1", "--question-file", str(self.file)])
        suite.assert_not_called()

    def test_nothing_was_sent_for_a_threshold_refusal(self) -> None:
        refusal = AskResponse(question="q", answer="x", abstained=True, prompt_sent="(Skipped LLM call: ...)")
        self.assertEqual(runner.chunk_ids_sent(refusal), [])


class PartlyAnswerableJudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        settings = mock.patch.object(judge_module, "get_settings", return_value=Settings(gemini_api_key=FAKE_KEY))
        settings.start()
        self.addCleanup(settings.stop)
        self.cache = ResponseCache(Path(tmp.name))
        self.judge = GeminiJudge("m", self.cache)
        request = mock.patch.object(
            judge_module, "request_gemini",
            return_value=SimpleNamespace(text='{"reason": "r", "verdict": "partial"}', truncated=False,
                                         _asdict=lambda: {"text": '{"reason": "r", "verdict": "partial"}'},
                                         model_version="v"),
        )
        self.request = request.start()
        self.addCleanup(request.stop)

    def test_existing_prompts_are_unchanged_so_cached_verdicts_stay_valid(self) -> None:
        self.assertEqual(hashlib.sha256(CORRECTNESS_SYSTEM_PROMPT.encode()).hexdigest(),
                         "5fbf16c529cf17352eb1a57668be884984029aabddb1eb6ee0aa7388cd0387e1")
        self.assertEqual(hashlib.sha256(FAITHFULNESS_SYSTEM_PROMPT.encode()).hexdigest(),
                         "be9810a3e25ee010243780f144a033d7e6ec72e875dc050d525294043e5e4ee4")

    def test_ordinary_question_sends_the_same_prompt_as_before(self) -> None:
        self.judge.correctness("Q", "A", "R", ["k"])
        prompt, system = self.request.call_args.args[:2]
        self.assertEqual(system, CORRECTNESS_SYSTEM_PROMPT)
        self.assertEqual(prompt, "BEGIN QUESTION\nQ\nEND QUESTION\n\nBEGIN REFERENCE ANSWER\nR\nEND REFERENCE ANSWER"
                                 "\n\nBEGIN KEY FACTS\n- k\nEND KEY FACTS\n\nBEGIN ANSWER\nA\nEND ANSWER")

    def test_partly_answerable_question_uses_its_own_rule_and_names_the_missing_part(self) -> None:
        self.judge.correctness("Q", "A", "R", ["k"], "the recharge time")
        prompt, system = self.request.call_args.args[:2]
        self.assertEqual(system, PARTLY_ANSWERABLE_SYSTEM_PROMPT)
        self.assertIn("BEGIN MISSING PART\nthe recharge time\nEND MISSING PART\n\nBEGIN ANSWER", prompt)
        for rule in ('"correct": gives the covered part', '"partial": gives the covered part but doesn\'t say',
                     '"wrong": refuses to answer at all', "states something about the missing part"):
            self.assertIn(rule, PARTLY_ANSWERABLE_SYSTEM_PROMPT)

    def test_judge_response_passes_the_missing_part_on(self) -> None:
        response = AskResponse(question="Q", answer="A")
        with mock.patch.object(judge_module, "context_sent_to_model", return_value="ctx"), \
                mock.patch.object(self.judge, "faithfulness", return_value=SimpleNamespace(score=1.0, claims=[])), \
                mock.patch.object(self.judge, "correctness", wraps=self.judge.correctness) as correctness:
            judge_response(self.judge, response, "R", ["k"], False, "m")
        self.assertEqual(correctness.call_args.args[-1], "m")

    def test_refusal_of_a_partly_answerable_question_is_wrong_without_a_call(self) -> None:
        verdict = judge_response(self.judge, AskResponse(question="Q", answer="x", abstained=True), "R", [], False, "m")
        self.assertEqual(verdict["correctness"], "wrong")
        self.request.assert_not_called()


class PartlyAnswerableCheckTests(unittest.TestCase):
    def test_four_cases_on_dev_questions_cover_each_verdict(self) -> None:
        dev = {q["id"]: q for q in runner.load_question_file(FILES["dev"])}
        cases = judge_check.PARTLY_ANSWERABLE_CASES
        self.assertEqual(len(cases), 4)
        self.assertTrue(all(dev[qid]["category"] == "partly_answerable" for qid, _a, _v in cases))
        self.assertEqual(sorted(v for *_x, v in cases), ["correct", "partial", "wrong", "wrong"])

    def test_passes_only_when_all_four_match(self) -> None:
        verdicts = [v for *_x, v in judge_check.PARTLY_ANSWERABLE_CASES]
        for replies, passed in ((verdicts, True), (["partial"] + verdicts[1:], False)):
            judge = mock.Mock(model="m", api_calls=4)
            judge.correctness.side_effect = [SimpleNamespace(verdict=v, reason="r") for v in replies]
            result = judge_check.run_partly_answerable_check(judge, log=lambda _l: None)
            self.assertEqual(result["summary"]["passed"], passed)
            self.assertTrue(all(call.args[4] for call in judge.correctness.call_args_list))


if __name__ == "__main__":
    unittest.main()
