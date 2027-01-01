"""Offline tests for scripts/ingest_remote.py argument handling (no network)."""

import contextlib
import importlib.util
import io
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "ingest_remote.py"
_spec = importlib.util.spec_from_file_location("ingest_remote", _SCRIPT)
ingest_remote = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ingest_remote)


class TestIngestRemoteCli(unittest.TestCase):
    def _run(self, argv, side_effect=None, env=None):
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["ingest_remote.py", *argv]), \
                mock.patch.dict(os.environ, {"ADMIN_TOKEN": "t", **(env or {})}), \
                mock.patch.object(ingest_remote, "_ingest_one") as ingest, \
                contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            ingest.return_value = {"chunks_created": 1, "document_ids": ["doc_x"]}
            ingest.side_effect = side_effect
            try:
                code = ingest_remote.main()
            except SystemExit as exc:
                code = exc.code
        return code, stderr.getvalue(), ingest

    def test_per_file_options_rejected_with_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "only.md").write_text("# Only\n", encoding="utf-8")
            for flag in ("--doc-id", "--title", "--source"):
                with self.subTest(flag=flag):
                    code, err, ingest = self._run(["--dir", tmp, flag, "x"])
                    self.assertEqual(code, 2)
                    self.assertIn(f"{flag} can only be used with --file", err)
                    ingest.assert_not_called()

    def test_per_file_options_passed_through_with_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "one.md")
            path.write_text("# One\n", encoding="utf-8")
            code, _, ingest = self._run(["--file", str(path), "--doc-id", "doc_custom", "--title", "T"])
            self.assertEqual(code, 0)
            kwargs = ingest.call_args.kwargs
            self.assertEqual(kwargs["doc_id"], "doc_custom")
            self.assertEqual(kwargs["title"], "T")
            self.assertIsNone(kwargs["source"])

    def test_dir_without_per_file_options_ingests_each_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.md", "b.txt", "skip.json"):
                Path(tmp, name).write_text("x", encoding="utf-8")
            code, _, ingest = self._run(["--dir", tmp])
            self.assertEqual(code, 0)
            self.assertEqual(ingest.call_count, 2)

    def test_failed_upload_reports_file_and_progress_instead_of_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("a.md", "b.md", "c.md"):
                Path(tmp, name).write_text("x", encoding="utf-8")
            ok = {"chunks_created": 3, "document_ids": ["doc_a"]}
            failure = RuntimeError("HTTP 401 from http://x/api/v1/ingest: bad token")
            code, err, ingest = self._run(["--dir", tmp], side_effect=[ok, failure, ok])
            self.assertEqual(code, 1)
            self.assertEqual(ingest.call_count, 2)
            self.assertIn("could not ingest", err)
            self.assertIn("b.md: HTTP 401", err)
            self.assertIn("Stopped after 1 of 3 file(s) (3 chunk(s) created)", err)

    def test_non_utf8_file_reported_clearly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "latin1.txt")
            path.write_bytes(b"caf\xe9\n")
            err = io.StringIO()
            with mock.patch("sys.argv", ["ingest_remote.py", "--file", str(path)]), \
                    mock.patch.dict(os.environ, {"ADMIN_TOKEN": "t"}), \
                    mock.patch.object(ingest_remote.urllib.request, "urlopen") as urlopen, \
                    contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                code = ingest_remote.main()
            self.assertEqual(code, 1)
            self.assertIn("latin1.txt: not a UTF-8 text file", err.getvalue())
            urlopen.assert_not_called()

    def test_blank_base_url_env_falls_back_to_default(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "one.md")
            path.write_text("# One\n", encoding="utf-8")
            for raw in ("", "   "):
                with self.subTest(raw=raw):
                    code, _, ingest = self._run(["--file", str(path)], env={"RAG_BASE_URL": raw})
                    self.assertEqual(code, 0)
                    self.assertEqual(ingest.call_args.args[0], ingest_remote.DEFAULT_BASE_URL)

    def test_base_url_is_stripped(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "one.md")
            path.write_text("# One\n", encoding="utf-8")
            code, _, ingest = self._run(["--file", str(path), "--base-url", " https://rag.example.com/\n"])
            self.assertEqual(code, 0)
            self.assertEqual(ingest.call_args.args[0], "https://rag.example.com/")

    def test_invalid_base_url_rejected_before_any_upload(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "one.md")
            path.write_text("# One\n", encoding="utf-8")
            for bad in ("rag.example.com", "ftp://rag.example.com", "https://"):
                with self.subTest(bad=bad):
                    code, err, ingest = self._run(["--file", str(path), "--base-url", bad])
                    self.assertEqual(code, 2)
                    self.assertIn("--base-url must be an http:// or https:// URL", err)
                    ingest.assert_not_called()


class TestDeriveDocIdAndTitle(unittest.TestCase):
    def test_doc_id_from_file_name(self) -> None:
        self.assertEqual(ingest_remote._derive_doc_id(Path("My Notes (v2).md")), "doc_my_notes_v2")
        self.assertEqual(ingest_remote._derive_doc_id(Path("doc_alpha.md")), "doc_alpha")

    def test_doc_id_rejects_name_without_usable_characters(self) -> None:
        for name in ("!!!.md", "___.txt", "éé.md"):
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, "pass --doc-id"):
                    ingest_remote._derive_doc_id(Path(name))

    def test_title_skips_blank_heading(self) -> None:
        self.assertEqual(ingest_remote._derive_title("# \n\n# Real title\n", "f"), "Real title")
        self.assertEqual(ingest_remote._derive_title("#   \nbody\n", "my-file_name"), "My File Name")
        self.assertEqual(ingest_remote._derive_title("## Sub\n# Top\n", "f"), "Top")


if __name__ == "__main__":
    unittest.main()
