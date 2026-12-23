"""Validate the contiguous NumPy scorer boundary in an installed wheel."""

# ruff: noqa: PT009, PT027
import os
import unittest
from pathlib import Path

import numpy as np
from xtr_warp_cuda_probe import PackedScorer


class ScoringTests(unittest.TestCase):
    """The native backend accepts contiguous typed arrays and selected cells."""

    def test_invalid_layout(self) -> None:
        """Reject noncontiguous and invalid inputs before requesting CUDA."""
        with self.assertRaises(ValueError):
            PackedScorer(np.zeros((8, 64), np.uint8)[:, ::2], 4)
        with self.assertRaises(ValueError):
            PackedScorer(np.zeros((8, 64), np.uint8), 3)

    @unittest.skipUnless(
        os.environ.get("XTR_CUDA_PROBE_REQUIRE_GPU") == "1", "requires GPU"
    )
    def test_reference_scores(self) -> None:
        """Replay the frozen D=128 and D=96 fixtures through the real GPU."""
        root = Path(__file__).resolve().parents[2] / "tests/fixtures/cuda_migration"
        for dataset in ("quora", "lotte_lifestyle_dev_search"):
            path = root / dataset
            query = np.load(path / "query.npy")[None, :]
            weights = np.load(path / "weights.npy")
            packed = np.load(path / "packed.npy")
            centroid_score = float(np.load(path / "centroid_score.npy")[0])
            reference = np.load(path / "scores.npy")
            scorer = PackedScorer(packed, 4)
            # Include an empty cell and a repeated posting list in the batch.
            cells = [
                (0, len(packed), 0, centroid_score),
                (0, 0, 0, 0.0),
                (0, len(packed), 0, centroid_score),
            ]
            variants = ("thread", "warp") if query.shape[1] == 128 else ("thread",)
            for variant in variants:
                scores, offsets, scratch, kernel_ms = scorer.score(
                    query, weights, cells, variant
                )
                np.testing.assert_allclose(
                    scores, np.tile(reference, 2), rtol=1e-5, atol=1e-5
                )
                np.testing.assert_array_equal(
                    offsets, [0, len(packed), len(packed), 2 * len(packed)]
                )
                self.assertGreater(scratch, 0)
                self.assertGreaterEqual(kernel_ms, 0)


if __name__ == "__main__":
    unittest.main()
