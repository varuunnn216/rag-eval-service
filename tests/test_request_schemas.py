import unittest

try:
    import pydantic  # noqa: F401

    HAS_PYDANTIC = True
except ImportError:  # pragma: no cover - fallback dataclass schemas do no validation
    HAS_PYDANTIC = False

from app.schemas import AskRequest, SearchRequest


@unittest.skipUnless(HAS_PYDANTIC, "pydantic not installed")
class RequestTextValidationTests(unittest.TestCase):
    def test_question_is_stripped(self):
        self.assertEqual(AskRequest(question="  what is RRF?\n").question, "what is RRF?")

    def test_whitespace_only_question_rejected(self):
        with self.assertRaises(pydantic.ValidationError):
            AskRequest(question="    ")

    def test_question_too_short_after_strip_rejected(self):
        with self.assertRaises(pydantic.ValidationError):
            AskRequest(question=" a ")

    def test_query_is_stripped(self):
        self.assertEqual(SearchRequest(query="\tpgvector index ").query, "pgvector index")

    def test_whitespace_only_query_rejected(self):
        with self.assertRaises(pydantic.ValidationError):
            SearchRequest(query=" \n\t ")


@unittest.skipUnless(HAS_PYDANTIC, "pydantic not installed")
class AskOverrideBoundsTests(unittest.TestCase):
    def test_in_range_overrides_accepted(self):
        req = AskRequest(
            question="what is RRF?",
            rerank_min_score=0.0,
            rerank_relative_factor=1.0,
            rerank_max_chunks=1,
            temperature=0.7,
        )
        self.assertEqual(req.rerank_max_chunks, 1)
        self.assertEqual(req.rerank_relative_factor, 1.0)

    def test_out_of_range_overrides_rejected(self):
        bad = [
            {"rerank_max_chunks": 0},
            {"rerank_max_chunks": -2},
            {"rerank_relative_factor": 0.0},
            {"rerank_relative_factor": 1.5},
            {"rerank_min_score": -0.1},
            {"rerank_min_score": float("nan")},
            {"temperature": -1.0},
            {"temperature": float("inf")},
        ]
        for override in bad:
            with self.subTest(override=override), self.assertRaises(pydantic.ValidationError):
                AskRequest(question="what is RRF?", **override)


if __name__ == "__main__":
    unittest.main()
