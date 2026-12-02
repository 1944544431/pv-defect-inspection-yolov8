"""Tests for predict.ensure_safe_output().

Regression lock for the bug where ``--output`` pointing at ``--source``
silently overwrote the original images with annotated copies.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import predict  # noqa: E402


class EnsureSafeOutputTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.source = self.tmp / "images"
        self.source.mkdir()
        self.original = self.source / "demo.jpg"
        self.original.write_bytes(b"original-bytes")

    def tearDown(self):
        self._tmp.cleanup()

    def test_refuses_output_equal_to_source_directory(self):
        with self.assertRaises(SystemExit):
            predict.ensure_safe_output(self.source, self.source)
        self.assertEqual(self.original.read_bytes(), b"original-bytes")

    def test_refuses_output_inside_source_directory(self):
        with self.assertRaises(SystemExit):
            predict.ensure_safe_output(self.source, self.source / "annotated")

    def test_refuses_output_that_is_a_parent_of_source(self):
        with self.assertRaises(SystemExit):
            predict.ensure_safe_output(self.source, self.tmp)

    def test_refuses_single_image_written_back_to_its_own_folder(self):
        with self.assertRaises(SystemExit):
            predict.ensure_safe_output(self.original, self.source)
        self.assertEqual(self.original.read_bytes(), b"original-bytes")

    def test_allows_separate_output_directory(self):
        out = self.tmp / "prediction_results"
        self.assertEqual(predict.ensure_safe_output(self.source, out), out)

    def test_allows_single_image_into_another_folder(self):
        out = self.tmp / "prediction_results"
        self.assertEqual(predict.ensure_safe_output(self.original, out), out)

    def test_relative_and_absolute_forms_are_compared_after_resolution(self):
        # ``source/../images`` must still be recognised as the source itself.
        sneaky = self.source / ".." / "images"
        with self.assertRaises(SystemExit):
            predict.ensure_safe_output(self.source, sneaky)


class MainWiringTest(unittest.TestCase):
    """The guard is useless if main() never calls it."""

    def test_main_calls_the_guard_before_creating_the_output(self):
        from types import SimpleNamespace
        from unittest import mock

        args = SimpleNamespace(source="images", output="images", model=__file__)
        with mock.patch.object(predict, "parse_args", return_value=args), \
                mock.patch.object(predict, "collect_images", return_value=[Path("a.jpg")]), \
                mock.patch.object(predict, "ensure_safe_output",
                                  side_effect=SystemExit("blocked")) as guard:
            with self.assertRaises(SystemExit):
                predict.main()
            guard.assert_called_once_with("images", "images")


if __name__ == "__main__":
    unittest.main(verbosity=2)
