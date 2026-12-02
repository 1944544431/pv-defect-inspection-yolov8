"""Tests for the swallowed-exception reporter.

The helper must stay control-flow neutral: it records and warns, but never
raises and never changes what the caller does next.
"""

from __future__ import annotations

import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common import errors  # noqa: E402


class NoteSwallowedTest(unittest.TestCase):
    def setUp(self):
        errors.reset_swallowed()

    def tearDown(self):
        errors.reset_swallowed()

    def test_records_counts_per_site(self):
        with redirect_stderr(io.StringIO()):
            errors.note_swallowed("site.a", ValueError("bad"))
            errors.note_swallowed("site.a", TypeError("worse"))
            errors.note_swallowed("site.b", KeyError("x"))
        self.assertEqual(errors.swallowed_counts(), {"site.a": 2, "site.b": 1})

    def test_keeps_the_first_sample(self):
        with redirect_stderr(io.StringIO()):
            errors.note_swallowed("site.a", ValueError("first"))
            errors.note_swallowed("site.a", TypeError("second"))
        self.assertEqual(errors.swallowed_samples()["site.a"], "ValueError: first")

    def test_caps_individual_lines(self):
        buf = io.StringIO()
        with redirect_stderr(buf):
            for i in range(errors.MAX_INDIVIDUAL_WARNINGS + 4):
                errors.note_swallowed("site.a", ValueError(str(i)))
        self.assertEqual(
            buf.getvalue().count("[WARN] swallowed in site.a"),
            errors.MAX_INDIVIDUAL_WARNINGS,
        )

    def test_reset_clears_everything(self):
        with redirect_stderr(io.StringIO()):
            errors.note_swallowed("site.a", ValueError("x"))
        errors.reset_swallowed()
        self.assertEqual(errors.swallowed_counts(), {})
        self.assertEqual(errors.swallowed_samples(), {})


class ReportTest(unittest.TestCase):
    def setUp(self):
        errors.reset_swallowed()

    def tearDown(self):
        errors.reset_swallowed()

    def test_silent_when_nothing_swallowed(self):
        buf = io.StringIO()
        self.assertEqual(errors.report_swallowed(buf), 0)
        self.assertEqual(buf.getvalue(), "")

    def test_summary_reports_total_and_per_site(self):
        buf = io.StringIO()
        with redirect_stderr(io.StringIO()):
            errors.note_swallowed("site.a", ValueError("x"))
            errors.note_swallowed("site.b", TypeError("y"))
        self.assertEqual(errors.report_swallowed(buf), 2)
        self.assertIn("2 exception(s)", buf.getvalue())
        self.assertIn("site.a=1", buf.getvalue())

    def test_summary_printed_only_once(self):
        buf = io.StringIO()
        with redirect_stderr(io.StringIO()):
            errors.note_swallowed("site.a", ValueError("x"))
        errors.report_swallowed(buf)
        errors.report_swallowed(buf)
        self.assertEqual(buf.getvalue().count("exception(s) were swallowed"), 1)


class ShimTest(unittest.TestCase):
    def test_experiments_shim_reexports_the_same_function(self):
        sys.path.insert(0, str(REPO / "experiments"))
        try:
            import _errors
        finally:
            sys.path.remove(str(REPO / "experiments"))
        self.assertIs(_errors.note_swallowed, errors.note_swallowed)
        self.assertIs(_errors.report_swallowed, errors.report_swallowed)


if __name__ == "__main__":
    unittest.main(verbosity=2)
