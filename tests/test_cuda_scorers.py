"""Test the dense FP32 NumPy API without importing Torch."""

import os
import unittest

import numpy as np
from xtr_warp import xtr_warp_rs


@unittest.skipUnless(hasattr(xtr_warp_rs, "DenseScorer"), "requires the CUDA extension")
class ScorerTests(unittest.TestCase):
    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            xtr_warp_rs.DenseScorer(np.zeros((8, 128), np.float32)[:, ::2])
        with self.assertRaises(ValueError):
            xtr_warp_rs.DenseScorer(np.zeros((8, 0), np.float32))

    def test_invalid_packed_layout(self):
        with self.assertRaises(ValueError):
            xtr_warp_rs.PackedScorer(np.zeros((8, 64), np.uint8)[:, ::2], 4)
        with self.assertRaises(ValueError):
            xtr_warp_rs.PackedScorer(np.zeros((8, 64), np.uint8), 3)

    @unittest.skipUnless(
        os.environ.get("XTR_WARP_TEST_CUDA") == "1", "requires GPU"
    )
    def test_tiled_dots(self):
        rng = np.random.default_rng(42)
        for dim in [7, 96, 128]:
            centroids = rng.standard_normal((65, dim), dtype=np.float32) / np.float32(
                dim**0.5
            )
            queries = rng.standard_normal((33, dim), dtype=np.float32) / np.float32(
                dim**0.5
            )
            scorer = xtr_warp_rs.DenseScorer(centroids)
            for variant in ["16x32", "32x64"]:
                scores, kernel_ms = scorer.score(queries, variant, repeats=2)
                np.testing.assert_allclose(
                    scores, queries @ centroids.T, atol=1e-6, rtol=1e-5
                )
                self.assertGreaterEqual(kernel_ms, 0)
                empty, _ = scorer.score(queries[:0], variant)
                self.assertEqual(empty.shape, (0, len(centroids)))

    @unittest.skipUnless(
        os.environ.get("XTR_WARP_TEST_CUDA") == "1", "requires GPU"
    )
    def test_selects_probes_and_missing_similarity(self):
        rng = np.random.default_rng(42)
        centroids = rng.integers(-32, 32, (1025, 96)).astype(np.float32)
        queries = rng.integers(-32, 32, (5, 96)).astype(np.float32)
        queries[-1] = 0
        sizes = np.arange(len(centroids), dtype=np.int64) % 17
        scorer = xtr_warp_rs.DenseScorer(centroids)
        dense = queries @ centroids.T
        order = np.argsort(-dense[:-1], axis=1, kind="stable")
        for bound, nprobe, target in [(1, 0, 0), (259, 4, 1400), (997, 769, 4000)]:
            ids, scores, valid, mse = scorer.select(
                queries, sizes, bound, nprobe, target, -1.0
            )
            expected = order[:, :nprobe]
            np.testing.assert_array_equal(ids.reshape(5, nprobe)[:-1], expected)
            np.testing.assert_array_equal(
                scores.reshape(5, nprobe)[:-1],
                np.take_along_axis(dense[:-1], expected, axis=1),
            )
            reached = (np.cumsum(sizes[order[:, :bound]], axis=1) < target).sum(axis=1)
            ranks = np.minimum(reached, bound - 1)
            np.testing.assert_array_equal(
                mse[:-1], dense[np.arange(4), order[np.arange(4), ranks]]
            )
            np.testing.assert_array_equal(
                valid.reshape(5, nprobe).sum(axis=1), [nprobe] * 4 + [0]
            )
            self.assertEqual(mse[-1], 0)


if __name__ == "__main__":
    unittest.main()
