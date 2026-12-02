"""Tests for the dataset yaml files.

Locks the fix for the stale ``path: D:/Other/...`` lines that made every
training command fail on a fresh clone.

Skipped automatically when ``dataset/`` is absent (it is gitignored, so a clean
clone has no data).
"""

from __future__ import annotations

import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
PROCESSED = REPO / "dataset" / "processed"


@unittest.skipUnless(PROCESSED.is_dir(), "dataset/processed is not present (gitignored)")
class DatasetYamlTest(unittest.TestCase):
    def yaml_files(self):
        files = sorted(PROCESSED.glob("*/data.yaml"))
        self.assertTrue(files, f"no data.yaml found under {PROCESSED}")
        return files

    def test_no_yaml_pins_a_dataset_root(self):
        """A ``path:`` entry is either absolute (breaks on move) or CWD-relative.

        Leaving it out makes Ultralytics resolve the root from the yaml's own
        directory, which is the only portable option.
        """
        for path in self.yaml_files():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            with self.subTest(yaml=path.parent.name):
                self.assertNotIn(
                    "path",
                    data,
                    f"{path} pins a dataset root; remove the 'path:' line",
                )

    def test_split_directories_exist(self):
        for path in self.yaml_files():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            for key in ("train", "val", "test"):
                value = data.get(key)
                if not value:
                    continue
                resolved = (path.parent / value).resolve()
                with self.subTest(yaml=path.parent.name, split=key):
                    self.assertTrue(resolved.is_dir(), f"{path}: {key} -> {resolved} is missing")

    def test_class_names_match_nc(self):
        for path in self.yaml_files():
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            names = data.get("names")
            nc = data.get("nc")
            if names is None:
                continue
            with self.subTest(yaml=path.parent.name):
                self.assertEqual(len(names), nc if nc is not None else len(names))
                self.assertIn("cracked", [str(n) for n in (names.values() if isinstance(names, dict) else names)])


if __name__ == "__main__":
    unittest.main(verbosity=2)
