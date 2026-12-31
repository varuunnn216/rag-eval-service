import unittest
from types import SimpleNamespace
from unittest import mock

from app.config import Settings
from app.ingestion import service


class SandboxSuggestionsTests(unittest.TestCase):
    def test_blank_or_placeholder_key_makes_no_request(self) -> None:
        for key in ("", "your_gemini_api_key_here"):
            with self.subTest(key=key), mock.patch.object(
                service, "get_settings", return_value=Settings(gemini_api_key=key)
            ), mock.patch.object(service.urllib.request, "urlopen") as urlopen:
                self.assertEqual(
                    service._generate_sandbox_suggestions("Title", [SimpleNamespace(content="Text")]), []
                )
                urlopen.assert_not_called()


if __name__ == "__main__":
    unittest.main()
