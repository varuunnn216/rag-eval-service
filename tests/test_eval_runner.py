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


if __name__ == "__main__":
    unittest.main()
