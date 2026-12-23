"""Test the dense FP32 NumPy API without importing Torch."""

import os
import unittest

import numpy as np
from xtr_warp_cuda_probe import DenseScorer


class DenseTests(unittest.TestCase):
    def test_invalid_layout(self):
        with self.assertRaises(ValueError):
            DenseScorer(np.zeros((8, 128), np.float32)[:, ::2])
        with self.assertRaises(ValueError):
            DenseScorer(np.zeros((8, 0), np.float32))

    @unittest.skipUnless(
        os.environ.get("XTR_CUDA_PROBE_REQUIRE_GPU") == "1", "requires GPU"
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
            scorer = DenseScorer(centroids)
            for variant in ["16x32", "32x64"]:
                scores, kernel_ms = scorer.score(queries, variant, repeats=2)
                np.testing.assert_allclose(
                    scores, queries @ centroids.T, atol=1e-6, rtol=1e-5
                )
                self.assertGreaterEqual(kernel_ms, 0)
                empty, _ = scorer.score(queries[:0], variant)
                self.assertEqual(empty.shape, (0, len(centroids)))


if __name__ == "__main__":
    unittest.main()
