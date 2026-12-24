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


if __name__ == "__main__":
    unittest.main()
