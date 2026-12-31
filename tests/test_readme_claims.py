import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class ReadmeClaimsTests(unittest.TestCase):
    """Keep the README honest about what produced the published answer scores."""

    def setUp(self) -> None:
        self.readme = (ROOT / "README.md").read_text(encoding="utf-8")

    def test_results_say_scores_came_from_the_stand_in(self) -> None:
        results = self.readme.split("## Results", 1)[1].split("\n## ", 1)[0]
        note, table = results.split("| Configuration |", 1)
        self.assertIn("extractive stand-in", note)
        self.assertIn("do not come from Gemini", note)
        self.assertIn("did not use Gemini embeddings", note)
        self.assertNotIn("Cross-Encoder", table)

    def test_reranker_note_matches_default_requirements(self) -> None:
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertNotIn("sentence-transformers", requirements)
        self.assertIn("does not include `sentence-transformers`", self.readme)


if __name__ == "__main__":
    unittest.main()
