import unittest

from app.schemas import extract_h1_title, normalize_document_fields


class ExtractH1TitleTests(unittest.TestCase):
    def test_returns_first_h1(self):
        self.assertEqual(extract_h1_title("intro\n# Real Title\n## Sub\n"), "Real Title")

    def test_empty_content(self):
        self.assertEqual(extract_h1_title(""), "")

    def test_h2_is_not_a_title(self):
        self.assertEqual(extract_h1_title("## Only a subsection\n"), "")

    def test_skips_shell_comment_inside_backtick_fence(self):
        content = "```bash\n# install deps\npip install x\n```\n\n# Setup Guide\n"
        self.assertEqual(extract_h1_title(content), "Setup Guide")

    def test_skips_comment_inside_tilde_fence(self):
        content = "~~~\n# not a title\n~~~\n# Actual\n"
        self.assertEqual(extract_h1_title(content), "Actual")

    def test_unclosed_fence_hides_following_lines(self):
        self.assertEqual(extract_h1_title("```\n# comment\n"), "")

    def test_strips_atx_closing_hashes(self):
        self.assertEqual(extract_h1_title("# Release Notes ##\nbody\n"), "Release Notes")

    def test_keeps_hash_that_is_part_of_the_title(self):
        self.assertEqual(extract_h1_title("# Intro to C#\n"), "Intro to C#")

    def test_skips_h1_that_is_only_a_closing_sequence(self):
        self.assertEqual(extract_h1_title("# #\n# Actual\n"), "Actual")

    def test_fallback_uses_filename_when_only_h1_is_in_code(self):
        _, title, _ = normalize_document_fields(
            filename="deploy_notes.md",
            content="```sh\n# run this first\n```\nbody text\n",
        )
        self.assertEqual(title, "deploy notes")


if __name__ == "__main__":
    unittest.main()
