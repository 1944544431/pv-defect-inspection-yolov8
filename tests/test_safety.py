"""Tests for the shared output-path guard used by the destructive scripts.

Run from the repository root:

    python -m unittest discover -s tests -v

Only the standard library plus PyYAML (already a project dependency) is used.
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

from _safety import check_output_path, safe_rmtree  # noqa: E402
from build_final_clean_dataset import prepare_output  # noqa: E402


class _TempDirCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name).resolve()
        self.input_dir = self.tmp / "dataset"
        self.input_dir.mkdir()

    def tearDown(self):
        self._tmp.cleanup()


class CheckOutputPathTest(_TempDirCase):
    def assertRefused(self, out, *inputs):
        with self.assertRaises(SystemExit):
            check_output_path(out, *inputs)

    def test_refuses_output_equal_to_input(self):
        self.assertRefused(self.input_dir, self.input_dir)

    def test_refuses_output_inside_input(self):
        self.assertRefused(self.input_dir / "out", self.input_dir)

    def test_refuses_output_that_is_a_parent_of_input(self):
        self.assertRefused(self.tmp, self.input_dir)

    def test_refuses_home_directory(self):
        self.assertRefused(Path.home())

    @unittest.skipUnless(os.name == "nt", "drive-root check is Windows-specific")
    def test_refuses_drive_root(self):
        self.assertRefused(Path("C:/"))

    def test_allows_sibling_directory(self):
        out = self.tmp / "processed"
        self.assertEqual(check_output_path(out, self.input_dir), out)

    def test_allows_output_when_input_is_unrelated(self):
        other = self.tmp / "raw" / "v3"
        other.mkdir(parents=True)
        out = self.tmp / "processed" / "v1_clean"
        self.assertEqual(check_output_path(out, other), out)


class SafeRmtreeTest(_TempDirCase):
    def test_refuses_to_delete_the_input(self):
        victim = self.input_dir / "images"
        victim.mkdir()
        (victim / "a.jpg").write_bytes(b"original")
        with self.assertRaises(SystemExit):
            safe_rmtree(victim, self.input_dir)
        self.assertEqual((victim / "a.jpg").read_bytes(), b"original")

    def test_deletes_an_unrelated_existing_directory(self):
        out = self.tmp / "out"
        out.mkdir()
        (out / "old.txt").write_text("stale", encoding="utf-8")
        safe_rmtree(out, self.input_dir)
        self.assertFalse(out.exists())

    def test_missing_directory_is_validated_but_not_created(self):
        out = self.tmp / "not_built"
        self.assertEqual(safe_rmtree(out, self.input_dir), out)
        self.assertFalse(out.exists())

    def test_refuses_a_file_path(self):
        target = self.tmp / "out.txt"
        target.write_text("keep me", encoding="utf-8")
        with self.assertRaises(SystemExit):
            safe_rmtree(target, self.input_dir)
        self.assertTrue(target.exists())

    def test_bad_location_fails_even_when_directory_is_missing(self):
        with self.assertRaises(SystemExit):
            safe_rmtree(self.input_dir / "out", self.input_dir)


class PrepareOutputTest(_TempDirCase):
    """prepare_output() is the stricter original guard; keep it locked too."""

    def test_refuses_input_as_output(self):
        with self.assertRaises(SystemExit):
            prepare_output(self.input_dir, self.input_dir, force=True)

    def test_refuses_output_inside_input(self):
        with self.assertRaises(SystemExit):
            prepare_output(self.input_dir / "out", self.input_dir, force=True)

    def test_refuses_parent_of_input(self):
        with self.assertRaises(SystemExit):
            prepare_output(self.tmp, self.input_dir, force=True)

    def test_unknown_existing_directory_needs_force(self):
        out = self.tmp / "out"
        out.mkdir()
        (out / "notes.txt").write_text("do not delete", encoding="utf-8")
        with self.assertRaises(SystemExit):
            prepare_output(out, self.input_dir, force=False)
        self.assertTrue((out / "notes.txt").exists())

    def test_force_removes_unknown_existing_directory(self):
        out = self.tmp / "out"
        out.mkdir()
        (out / "notes.txt").write_text("stale", encoding="utf-8")
        prepare_output(out, self.input_dir, force=True)
        self.assertFalse(out.exists())

    def test_built_dataset_is_replaced_without_force(self):
        out = self.tmp / "out"
        (out / "train" / "images").mkdir(parents=True)
        prepare_output(out, self.input_dir, force=False)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
