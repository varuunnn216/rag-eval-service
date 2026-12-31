import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from app.schemas import AskResponse
from eval import runner

QUESTIONS = [
    {"id": qid, "question": f"{qid}?", "expected_chunk_ids": ["c"], "key_facts": [], "should_abstain": False}
    for qid in ("q1", "q2", "q3")
]


class TrialRunTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for patcher in (
            mock.patch("eval.question_bank.get_eval_questions", return_value=QUESTIONS),
            mock.patch.object(runner, "answer_question", return_value=AskResponse(question="q", answer="A")),
            mock.patch.object(runner, "_search_backend", return_value="in-memory"),
            mock.patch("app.ingestion.service.list_documents", return_value=[]),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _run(self, ids):
        return runner.run_evaluation_suite(
            output_dir=self.dir, selected_config="sparse_only", seed=False, question_ids=ids
        )

    def test_trial_leaves_the_main_report_alone(self) -> None:
        main = {name: self.dir / name for name in ("latest_eval_report.json", "latest_eval_report.md")}
        for path in main.values():
            path.write_text("main report", encoding="utf-8")
        payload = self._run(["q3", "q1", "q3"])
        self.assertEqual([q["id"] for q in payload["ablation_runs"]["sparse_only"]["questions"]], ["q3", "q1"])
        for path in main.values():
            self.assertEqual(path.read_text(encoding="utf-8"), "main report")
        saved = json.loads((self.dir / "trial_eval_report.json").read_text(encoding="utf-8"))
        self.assertEqual((saved["dataset_size"], saved["question_set"]), (2, "trial"))
        self.assertIn("(2-Question Trial)", (self.dir / "trial_eval_report.md").read_text(encoding="utf-8"))

    def test_trials_on_different_questions_are_not_mixed(self) -> None:
        self._run(["q1"])
        payload = runner.run_evaluation_suite(
            output_dir=self.dir, selected_config="dense_only", seed=False, question_ids=["q2"]
        )
        self.assertEqual(set(payload["ablation_runs"]), {"dense_only"})

    def test_unknown_ids_are_rejected_before_any_work(self) -> None:
        for argv in (["--questions", "q1,nope"], ["--questions", ","]):
            err = io.StringIO()
            with self.subTest(argv=argv), mock.patch.object(
                runner, "run_evaluation_suite"
            ) as suite, contextlib.redirect_stderr(err), self.assertRaises(SystemExit):
                runner.main(argv)
            suite.assert_not_called()
            self.assertIn("question ids", err.getvalue())


if __name__ == "__main__":
    unittest.main()
