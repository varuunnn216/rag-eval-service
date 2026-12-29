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


class TestPercentile(unittest.TestCase):
    def test_empty_is_zero(self) -> None:
        self.assertEqual(runner._percentile([], 95.0), 0.0)

    def test_median_of_even_sample_is_consistent(self) -> None:
        # round() rounded 0.5 down to 0 but 2.5 down to 2 and 1.5 up to 2,
        # so the median flipped between lower and upper neighbours by size.
        self.assertEqual(runner._percentile([1.0, 2.0], 50.0), 1.0)
        self.assertEqual(runner._percentile([1.0, 2.0, 3.0, 4.0], 50.0), 2.0)
        self.assertEqual(runner._percentile([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 50.0), 3.0)

    def test_p95_nearest_rank(self) -> None:
        values = [float(v) for v in range(1, 21)]  # 1..20
        self.assertEqual(runner._percentile(values, 95.0), 19.0)
        self.assertEqual(runner._percentile(list(reversed(values)), 100.0), 20.0)
        self.assertEqual(runner._percentile(values, 0.0), 1.0)


if __name__ == "__main__":
    unittest.main()
