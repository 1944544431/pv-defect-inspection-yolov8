"""Tests for tile streaming and batching.

Regression lock for the memory fix: ``make_tiles`` must stay a generator, and
the tile geometry must not drift, because every tiled prediction depends on it.
"""

from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import predict  # noqa: E402
from common.batching import batched  # noqa: E402


class MakePositionsTest(unittest.TestCase):
    def test_short_side_returns_a_single_origin(self):
        self.assertEqual(predict.make_positions(100, 320, 256), [0])
        self.assertEqual(predict.make_positions(320, 320, 256), [0])

    def test_covers_both_edges(self):
        positions = predict.make_positions(1000, 320, 256)
        self.assertEqual(positions[0], 0)
        self.assertEqual(positions[-1], 1000 - 320)
        self.assertTrue(all(0 <= p <= 1000 - 320 for p in positions))

    def test_positions_are_sorted_and_unique(self):
        positions = predict.make_positions(1920, 320, 256)
        self.assertEqual(positions, sorted(set(positions)))

    def test_rejects_non_positive_arguments(self):
        for args in [(0, 320, 256), (100, 0, 256), (100, 320, 0)]:
            with self.assertRaises(ValueError):
                predict.make_positions(*args)


class MakeTilesTest(unittest.TestCase):
    def test_returns_a_generator(self):
        image = np.zeros((320, 320, 3), dtype=np.uint8)
        tiles = predict.make_tiles(image)
        self.assertIsInstance(tiles, types.GeneratorType)
        self.assertEqual(len(list(tiles)), 1)

    def test_generator_is_lazy(self):
        image = np.zeros((4000, 6000, 3), dtype=np.uint8)
        tiles = predict.make_tiles(image)
        first = next(tiles)
        self.assertEqual((first['x'], first['y']), (0, 0))
        tiles.close()

    def test_tile_counts_match_the_documented_memory_table(self):
        # 1920x1080 -> 32 tiles, 6000x4000 -> 384 tiles.
        for shape, expected in [((1080, 1920), 32), ((4000, 6000), 384)]:
            image = np.zeros((*shape, 3), dtype=np.uint8)
            with self.subTest(shape=shape):
                self.assertEqual(sum(1 for _ in predict.make_tiles(image)), expected)

    def test_tiles_are_resized_to_imgsz(self):
        image = np.zeros((800, 900, 3), dtype=np.uint8)
        tile = next(predict.make_tiles(image, tile_size=320, overlap=0.2, imgsz=640))
        self.assertEqual(tile['image'].shape, (640, 640, 3))

    def test_offsets_and_sizes_stay_inside_the_image(self):
        height, width = 700, 1000
        image = np.zeros((height, width, 3), dtype=np.uint8)
        for tile in predict.make_tiles(image, tile_size=320, overlap=0.2, imgsz=640):
            with self.subTest(x=tile['x'], y=tile['y']):
                self.assertGreaterEqual(tile['x'], 0)
                self.assertGreaterEqual(tile['y'], 0)
                self.assertLessEqual(tile['x'] + tile['tile_w'], width)
                self.assertLessEqual(tile['y'] + tile['tile_h'], height)
                self.assertEqual(tile['tile_w'], 320)
                self.assertEqual(tile['tile_h'], 320)

    def test_rejects_invalid_overlap(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            list(predict.make_tiles(image, overlap=1.0))

    def test_rejects_non_positive_sizes(self):
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            list(predict.make_tiles(image, tile_size=0))
        with self.assertRaises(ValueError):
            list(predict.make_tiles(image, imgsz=0))


class BatchedTest(unittest.TestCase):
    def test_splits_into_full_chunks_plus_remainder(self):
        self.assertEqual([len(g) for g in batched(range(10), 3)], [3, 3, 3, 1])

    def test_exact_multiple_has_no_empty_tail(self):
        self.assertEqual([len(g) for g in batched(range(6), 3)], [3, 3])

    def test_empty_input_yields_nothing(self):
        self.assertEqual(list(batched([], 3)), [])

    def test_rejects_non_positive_size(self):
        with self.assertRaises(ValueError):
            list(batched(range(3), 0))

    def test_preserves_order_and_content(self):
        self.assertEqual([item for group in batched(range(7), 2) for item in group], list(range(7)))

    def test_pulls_only_one_chunk_from_the_source(self):
        consumed = []

        def source():
            for i in range(5):
                consumed.append(i)
                yield i

        first = next(batched(source(), 2))
        self.assertEqual(first, [0, 1])
        self.assertEqual(consumed, [0, 1])


if __name__ == "__main__":
    unittest.main(verbosity=2)
