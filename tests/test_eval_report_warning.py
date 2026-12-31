import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

STATIC = Path(__file__).resolve().parent.parent / "app" / "static"
JSC = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc"
ENGINE = shutil.which("node") or (JSC if os.path.exists(JSC) else None)


@unittest.skipUnless(ENGINE, "no JavaScript engine available")
class EvalReportWarningTests(unittest.TestCase):
    def _warning(self, report) -> str:
        source = (STATIC / "app.js").read_text(encoding="utf-8")
        function = re.search(r"function evalReportWarning\(report\) \{.*?\n\}\n", source, re.DOTALL).group(0)
        script = f"{function}\n(typeof print === 'function' ? print : console.log)(evalReportWarning({json.dumps(report)}));"
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "check.js"
            path.write_text(script, encoding="utf-8")
            return subprocess.run([ENGINE, str(path)], capture_output=True, text=True, check=True).stdout.strip()

    def test_warns_when_the_report_has_no_metadata(self) -> None:
        self.assertIn("doesn't record how it was made", self._warning({"ablation_runs": {}}))
        self.assertIn("doesn't record how it was made", self._warning({"metadata": {}}))

    def test_warns_for_the_extractive_stand_in(self) -> None:
        self.assertIn("No AI model wrote these answers", self._warning({"metadata": {"answerer": "extractive"}}))

    def test_no_warning_for_gemini(self) -> None:
        self.assertEqual(self._warning({"metadata": {"answerer": "gemini"}}), "")

    def test_page_has_a_place_for_the_warning(self) -> None:
        self.assertIn('id="eval-report-warning"', (STATIC / "index.html").read_text(encoding="utf-8"))

    def test_a_missing_setup_never_falls_back_to_another_one(self) -> None:
        source = (STATIC / "app.js").read_text(encoding="utf-8")
        self.assertNotIn("|| runs.hybrid_rrf_rerank", source)
        self.assertIn("renderMissingConfig(selectedKey)", source)
        self.assertIn('id="eval-config-missing"', (STATIC / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
