"""Tests for the missing-label reporter.

The reporter must stay behaviour-neutral: it records and prints, nothing else.
These tests also pin the flooding guard, because a wrong --root would otherwise
emit one line per image.
"""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common import labels  # noqa: E402


class WarnMissingLabelTest(unittest.TestCase):
    def setUp(self):
        labels.reset_missing_labels()

    def tearDown(self):
        labels.reset_missing_labels()

    def test_records_the_path(self):
        buf = io.StringIO()
        path = Path("a") / "labels" / "x.txt"
        with redirect_stderr(buf):
            labels.warn_missing_label(path)
        self.assertEqual(labels.missing_labels(), [str(path)])
        self.assertEqual(labels.missing_label_count(), 1)
        self.assertIn("x.txt", buf.getvalue())

    def test_includes_context_when_given(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            labels.warn_missing_label(Path("x.txt"), context="demo.jpg")
        self.assertIn("[demo.jpg]", buf.getvalue())

    def test_returns_none_so_callers_keep_their_control_flow(self):
        with redirect_stderr(io.StringIO()):
            self.assertIsNone(labels.warn_missing_label(Path("x.txt")))

    def test_missing_labels_returns_a_copy(self):
        with redirect_stderr(io.StringIO()):
            labels.warn_missing_label(Path("x.txt"))
        labels.missing_labels().append("injected")
        self.assertEqual(labels.missing_label_count(), 1)

    def test_stops_printing_individual_lines_after_the_cap(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            for i in range(labels.MAX_INDIVIDUAL_WARNINGS + 5):
                labels.warn_missing_label(Path(f"l{i}.txt"))
        output = buf.getvalue()
        self.assertEqual(output.count("missing label, treated as empty"), labels.MAX_INDIVIDUAL_WARNINGS)
        self.assertIn("suppressing further", output)
        self.assertEqual(labels.missing_label_count(), labels.MAX_INDIVIDUAL_WARNINGS + 5)

    def test_every_path_is_recorded_even_when_suppressed(self):
        with redirect_stderr(io.StringIO()):
            for i in range(labels.MAX_INDIVIDUAL_WARNINGS + 3):
                labels.warn_missing_label(Path(f"l{i}.txt"))
        self.assertEqual(len(labels.missing_labels()), labels.MAX_INDIVIDUAL_WARNINGS + 3)


class ReportTest(unittest.TestCase):
    def setUp(self):
        labels.reset_missing_labels()

    def tearDown(self):
        labels.reset_missing_labels()

    def test_silent_when_nothing_missing(self):
        buf = io.StringIO()
        self.assertEqual(labels.report_missing_labels(buf), 0)
        self.assertEqual(buf.getvalue(), "")

    def test_prints_a_summary_and_the_count(self):
        buf = io.StringIO()
        with redirect_stderr(io.StringIO()):
            labels.warn_missing_label(Path("a.txt"))
            labels.warn_missing_label(Path("b.txt"))
        self.assertEqual(labels.report_missing_labels(buf), 2)
        self.assertIn("2 label file(s) missing", buf.getvalue())

    def test_summary_is_printed_only_once(self):
        buf = io.StringIO()
        with redirect_stderr(io.StringIO()):
            labels.warn_missing_label(Path("a.txt"))
        labels.report_missing_labels(buf)
        labels.report_missing_labels(buf)
        self.assertEqual(buf.getvalue().count("label file(s) missing"), 1)

    def test_reset_allows_a_fresh_summary(self):
        first = io.StringIO()
        with redirect_stderr(io.StringIO()):
            labels.warn_missing_label(Path("a.txt"))
        labels.report_missing_labels(first)

        labels.reset_missing_labels()
        second = io.StringIO()
        with redirect_stderr(io.StringIO()):
            labels.warn_missing_label(Path("b.txt"))
        labels.report_missing_labels(second)

        self.assertEqual(first.getvalue().count("label file(s) missing"), 1)
        self.assertEqual(second.getvalue().count("label file(s) missing"), 1)


class ShimTest(unittest.TestCase):
    def test_scripts_shim_reexports_the_same_function(self):
        # ``scripts/*.py`` run with scripts/ on sys.path, not the repo root.
        sys.path.insert(0, str(REPO / "scripts"))
        try:
            import _labels
        finally:
            sys.path.remove(str(REPO / "scripts"))
        self.assertIs(_labels.warn_missing_label, labels.warn_missing_label)
        self.assertIs(_labels.report_missing_labels, labels.report_missing_labels)


class AtexitRegistrationTest(unittest.TestCase):
    def test_summary_is_printed_at_interpreter_exit_without_any_explicit_call(self):
        # Guards the "no caller has to remember to report" promise.
        import subprocess

        code = (
            "import sys; sys.path.insert(0, r'%s')\n"
            "from pathlib import Path\n"
            "from common.labels import warn_missing_label\n"
            "warn_missing_label(Path('ghost.txt'))\n"
        ) % REPO
        proc = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=60
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("1 label file(s) missing", proc.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
