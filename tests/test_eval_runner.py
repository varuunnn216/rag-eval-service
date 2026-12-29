import unittest
from unittest.mock import patch

from eval import runner


class TestRunEvaluationSuiteConfig(unittest.TestCase):
    def test_unknown_config_is_rejected_before_any_work(self) -> None:
        with patch.object(runner, "evaluate_configuration") as evaluate, patch.object(
            runner, "get_settings"
        ) as settings:
            with self.assertRaises(ValueError) as ctx:
                runner.run_evaluation_suite(selected_config="hybrid_typo")
        message = str(ctx.exception)
        self.assertIn("hybrid_typo", message)
        for cfg in runner.ABLATION_CONFIGS:
            self.assertIn(cfg["name"], message)
        evaluate.assert_not_called()
        settings.assert_not_called()

    def test_known_config_runs_only_that_config(self) -> None:
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            runner, "evaluate_configuration", return_value={"stub": True}
        ) as evaluate, patch("eval.question_bank.get_eval_questions", return_value=[]), patch(
            "app.ingestion.seed.seed_corpus"
        ):
            payload = runner.run_evaluation_suite(
                output_dir=Path(tmp), selected_config="sparse_only", question_set="all"
            )
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.kwargs["mode"], "sparse")
        self.assertEqual(payload["ablation_runs"], {"sparse_only": {"stub": True}})


def _run(total_questions: int) -> dict:
    metrics = {
        key: 0.5
        for key in (
            "recall_at_1", "recall_at_3", "recall_at_5", "mrr_at_5", "ndcg_at_5",
            "answer_accuracy", "faithfulness", "citation_recall", "abstention_accuracy",
            "avg_latency_ms",
        )
    }
    return {"total_questions": total_questions, "metrics": metrics, "by_category": {}}


class TestFormatMarkdownReport(unittest.TestCase):
    def test_heading_reports_actual_question_count(self) -> None:
        report = runner.format_markdown_report({"hybrid_rrf_rerank": _run(72)})
        self.assertTrue(report.startswith("# RAG Evaluation Harness Report (72-Question Golden Dataset)"))

    def test_heading_uses_first_run_when_rerank_config_missing(self) -> None:
        report = runner.format_markdown_report({"sparse_only": _run(15)})
        self.assertIn("(15-Question Golden Dataset)", report.splitlines()[0])

    def test_heading_without_count_omits_number(self) -> None:
        run = _run(0)
        del run["total_questions"]
        report = runner.format_markdown_report({"dense_only": run})
        self.assertEqual(report.splitlines()[0], "# RAG Evaluation Harness Report (Golden Dataset)")


if __name__ == "__main__":
    unittest.main()
