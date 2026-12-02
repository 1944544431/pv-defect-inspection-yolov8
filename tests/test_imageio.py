"""Tests for common/imageio.py.

The whole point is paths that ``cv2.imread`` silently fails on: Chinese folder
names, spaces, and anything outside the ANSI code page. These tests build a
real image on a non-ASCII path and round-trip it.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common.imageio import imread_unicode, imwrite_unicode  # noqa: E402


def make_image(height=32, width=48):
    """A deterministic non-uniform image, so encode/decode errors are visible."""
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = np.arange(width, dtype=np.uint8) * 5
    image[:, :, 1] = np.arange(height, dtype=np.uint8)[:, None] * 7
    image[:, :, 2] = 123
    return image


class ImreadUnicodeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.non_ascii_dir = self.tmp / "光伏 缺陷 数据"
        self.non_ascii_dir.mkdir()
        self.image = make_image()

    def tearDown(self):
        self._tmp.cleanup()

    def test_reads_a_file_under_a_non_ascii_directory(self):
        path = self.non_ascii_dir / "组件_裂纹_01.png"
        self.assertTrue(imwrite_unicode(path, self.image))
        loaded = imread_unicode(path)
        self.assertIsNotNone(loaded)
        np.testing.assert_array_equal(loaded, self.image)

    def test_matches_cv2_imread_on_an_ascii_path(self):
        path = self.tmp / "plain.png"
        self.assertTrue(cv2.imwrite(str(path), self.image))
        np.testing.assert_array_equal(imread_unicode(path), cv2.imread(str(path)))

    def test_missing_file_returns_none_instead_of_raising(self):
        self.assertIsNone(imread_unicode(self.tmp / "does_not_exist.jpg"))

    def test_empty_file_returns_none(self):
        path = self.tmp / "empty.jpg"
        path.write_bytes(b"")
        self.assertIsNone(imread_unicode(path))

    def test_non_image_content_returns_none(self):
        path = self.tmp / "notes.jpg"
        path.write_text("this is not a jpeg", encoding="utf-8")
        self.assertIsNone(imread_unicode(path))

    def test_accepts_a_string_path(self):
        path = self.non_ascii_dir / "字符串路径.png"
        self.assertTrue(imwrite_unicode(path, self.image))
        self.assertIsNotNone(imread_unicode(str(path)))


class ImwriteUnicodeTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.image = make_image()

    def tearDown(self):
        self._tmp.cleanup()

    def test_writes_to_a_non_ascii_directory(self):
        path = self.tmp / "中文目录" / "输出.png"
        path.parent.mkdir()
        self.assertTrue(imwrite_unicode(path, self.image))
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 0)

    def test_png_bytes_match_cv2_imwrite(self):
        ours = self.tmp / "ours.png"
        theirs = self.tmp / "theirs.png"
        self.assertTrue(imwrite_unicode(ours, self.image))
        self.assertTrue(cv2.imwrite(str(theirs), self.image))
        self.assertEqual(ours.read_bytes(), theirs.read_bytes())

    def test_jpeg_bytes_match_cv2_imwrite(self):
        ours = self.tmp / "ours.jpg"
        theirs = self.tmp / "theirs.jpg"
        self.assertTrue(imwrite_unicode(ours, self.image))
        self.assertTrue(cv2.imwrite(str(theirs), self.image))
        self.assertEqual(ours.read_bytes(), theirs.read_bytes())

    def test_jpeg_quality_parameter_is_honoured(self):
        low = self.tmp / "low.jpg"
        high = self.tmp / "high.jpg"
        self.assertTrue(imwrite_unicode(low, self.image, [cv2.IMWRITE_JPEG_QUALITY, 10]))
        self.assertTrue(imwrite_unicode(high, self.image, [cv2.IMWRITE_JPEG_QUALITY, 95]))
        self.assertLess(low.stat().st_size, high.stat().st_size)

    def test_uppercase_extension_still_works(self):
        path = self.tmp / "upper.JPG"
        self.assertTrue(imwrite_unicode(path, self.image))
        self.assertIsNotNone(imread_unicode(path))

    def test_missing_extension_returns_false_and_writes_nothing(self):
        path = self.tmp / "no_extension"
        self.assertFalse(imwrite_unicode(path, self.image))
        self.assertFalse(path.exists())

    def test_unsupported_extension_returns_false(self):
        path = self.tmp / "photo.xyz"
        self.assertFalse(imwrite_unicode(path, self.image))
        self.assertFalse(path.exists())

    def test_unwritable_directory_returns_false(self):
        path = self.tmp / "missing_parent" / "a.png"
        self.assertFalse(imwrite_unicode(path, self.image))


class ShimTest(unittest.TestCase):
    def test_both_subdirectory_shims_export_the_same_functions(self):
        for folder in ("scripts", "experiments"):
            with self.subTest(folder=folder):
                sys.path.insert(0, str(REPO / folder))
                try:
                    module = __import__("_imageio")
                finally:
                    sys.path.remove(str(REPO / folder))
                    sys.modules.pop("_imageio", None)
                self.assertIs(module.imread_unicode, imread_unicode)
                self.assertIs(module.imwrite_unicode, imwrite_unicode)


if __name__ == "__main__":
    unittest.main(verbosity=2)
