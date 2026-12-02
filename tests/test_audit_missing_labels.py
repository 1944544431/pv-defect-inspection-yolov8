"""Tests for scripts/audit_missing_labels.py.

This script is the build-time gate that makes the "missing label = no objects"
bias impossible to ship unnoticed, so its counting must be exact.
"""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))

import audit_missing_labels as audit  # noqa: E402


class AuditTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name).resolve() / "v1_clean"
        self.add_split("train", images=3, labels=3)
        self.add_split("valid", images=2, labels=2)
        self.add_split("test", images=1, labels=1)

    def tearDown(self):
        self._tmp.cleanup()

    def add_split(self, split, images, labels):
        image_dir = self.root / split / "images"
        label_dir = self.root / split / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for i in range(images):
            (image_dir / f"{split}{i}.jpg").write_bytes(b"img")
        for i in range(labels):
            (label_dir / f"{split}{i}.txt").write_text("0 0.5 0.5 0.1 0.1", encoding="utf-8")

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = audit.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_clean_dataset_passes(self):
        code, out, _ = self.run_main("--root", str(self.root))
        self.assertEqual(code, 0)
        self.assertIn("OK: every image has a label file.", out)

    def test_missing_label_fails_and_is_counted(self):
        (self.root / "train" / "images" / "train3.jpg").write_bytes(b"img")
        code, out, err = self.run_main("--root", str(self.root))
        self.assertEqual(code, 1)
        self.assertIn("missing_labels=1", out)
        self.assertIn("FAIL", err)

    def test_orphan_label_alone_passes_without_strict(self):
        (self.root / "valid" / "labels" / "ghost.txt").write_text("", encoding="utf-8")
        code, out, _ = self.run_main("--root", str(self.root))
        self.assertEqual(code, 0)
        self.assertIn("orphan_labels=1", out)

    def test_orphan_label_fails_with_strict(self):
        (self.root / "valid" / "labels" / "ghost.txt").write_text("", encoding="utf-8")
        code, _, err = self.run_main("--root", str(self.root), "--strict")
        self.assertEqual(code, 1)
        self.assertIn("--strict", err)

    def test_missing_split_is_ignored_not_fatal(self):
        import shutil

        shutil.rmtree(self.root / "test")
        code, out, _ = self.run_main("--root", str(self.root))
        self.assertEqual(code, 0)
        self.assertNotIn("test", out)

    def test_no_dataset_returns_2(self):
        empty = Path(self._tmp.name) / "empty"
        empty.mkdir()
        code, _, err = self.run_main("--root", str(empty))
        self.assertEqual(code, 2)
        self.assertIn("No train/valid/test splits", err)

    def test_audit_split_reports_exact_counts(self):
        row = audit.audit_split(self.root, "train")
        self.assertEqual((row.images, row.labels, row.missing, row.orphan), (3, 3, 0, 0))
        self.assertEqual(row.split, "train")
        self.assertEqual(row.root, "v1_clean")


class DiscoverRootsTest(unittest.TestCase):
    def test_finds_directories_that_contain_a_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            good = base / "v2_blur_aug"
            (good / "train").mkdir(parents=True)
            (base / "not_a_dataset").mkdir()
            (base / "file.txt").write_text("x", encoding="utf-8")
            self.assertEqual(audit.discover_roots(base), [good])


if __name__ == "__main__":
    unittest.main(verbosity=2)
