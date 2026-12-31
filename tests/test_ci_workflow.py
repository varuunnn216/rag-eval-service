import re
import unittest
from pathlib import Path

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"


class CiWorkflowTests(unittest.TestCase):
    def setUp(self) -> None:
        self.text = WORKFLOW.read_text(encoding="utf-8")

    def test_runs_tests_and_extractive_evaluation_on_pull_requests(self) -> None:
        self.assertRegex(self.text, r"(?m)^  pull_request:")
        self.assertIn("unittest discover -s tests", self.text)
        self.assertIn("eval.runner --answerer extractive", self.text)

    def test_stays_offline_and_uses_no_secrets(self) -> None:
        self.assertNotIn("secrets.", self.text)
        self.assertNotIn("--answerer gemini", self.text)
        self.assertRegex(self.text, r'GEMINI_API_KEY: ""')
        for switch in ("DISABLE_GEMINI_EMBEDDINGS", "DISABLE_GEMINI_RERANKER", "DISABLE_NEURAL_RERANKER"):
            self.assertTrue(re.search(rf'{switch}: "1"', self.text), switch)


if __name__ == "__main__":
    unittest.main()
