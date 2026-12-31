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
    def _run(self, argv):
        stderr = io.StringIO()
        with mock.patch("sys.argv", ["ingest_remote.py", *argv]), \
                mock.patch.dict(os.environ, {"ADMIN_TOKEN": "t"}), \
                mock.patch.object(ingest_remote, "_ingest_one") as ingest, \
                contextlib.redirect_stderr(stderr), contextlib.redirect_stdout(io.StringIO()):
            ingest.return_value = {"chunks_created": 1, "document_ids": ["doc_x"]}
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


if __name__ == "__main__":
    unittest.main()
