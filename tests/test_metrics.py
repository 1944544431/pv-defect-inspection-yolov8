"""Pin the canonical IoU implementation used by the entry points."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from common.metrics import box_iou  # noqa: E402


class BoxIouTest(unittest.TestCase):
    def test_identical_boxes(self):
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)

    def test_no_overlap(self):
        self.assertEqual(box_iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

    def test_edge_touching_is_zero(self):
        self.assertEqual(box_iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)

    def test_contained_box(self):
        # inner 5x5 inside outer 10x10 -> 25 / 100
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (2, 2, 7, 7)), 0.25)

    def test_half_overlap(self):
        # 10x10 and 10x10 shifted half a side -> 50 / 150
        self.assertAlmostEqual(box_iou((0, 0, 10, 10), (5, 0, 15, 10)), 1.0 / 3.0)

    def test_degenerate_box_is_zero(self):
        self.assertEqual(box_iou((5, 5, 5, 5), (0, 0, 10, 10)), 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
