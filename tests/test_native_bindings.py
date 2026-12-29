"""Installed-wheel CPU retrieval tests using existing index file conventions."""

# ruff: noqa: PT009, PT027

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
from xtr_warp import xtr_warp_rs
from xtr_warp.xtr_warp_rs import (
    CpuSearcher,
    add_from_npy,
    append_centroids,
    build_from_centroids,
    build_from_codec,
    build_index,
    compact_index,
    delete_passages,
    update_from_npy,
)


class CpuDLPackSource:
    """Present a NumPy buffer through the DLPack protocol only."""

    def __init__(self, array):
        self.array = array
        self.calls = 0

    def __dlpack_device__(self):
        """Report the underlying CPU device."""
        return self.array.__dlpack_device__()

    def __dlpack__(self, **kwargs: object):
        """Forward the consumer's protocol arguments."""
        self.calls += 1
        return self.array.__dlpack__(**kwargs)


class CpuSearchTests(unittest.TestCase):
    """Exercise native retrieval against explicit decoded embeddings."""

    def test_frozen_codec_build(self):
        """Create and load a native index from NPY embeddings and a frozen codec."""
        devices = ["cpu"]
        if os.environ.get("XTR_WARP_TEST_CUDA") == "1":
            devices.append("cuda:0")

        for nbits in (2, 4):
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "embeddings"
                source.mkdir()
                codec = root / "codec"
                codec.mkdir()
                centroids = np.eye(8, dtype=np.float16)[:2]
                embeddings = np.array(
                    [
                        [1.0, 0.125],
                        [0.125, 1.0],
                        [1.0, 0.25],
                        [0.0, 1.0],
                        [1.0, -0.5],
                        [0.125, 1.0],
                    ],
                    dtype=np.float32,
                )
                embeddings = np.pad(embeddings, ((0, 0), (0, 6)))
                np.save(source / "rows_2.npy", embeddings[:3].astype(np.float16))
                np.save(source / "rows_2.doclens.npy", np.array([3, 0], np.int32))
                np.save(source / "rows_10.npy", embeddings[3:])
                np.save(source / "rows_10.doclens.npy", np.array([2, 1], np.int64))
                cutoffs = np.linspace(-0.5, 0.5, (1 << nbits) - 1, dtype=np.float32)
                np.save(codec / "centroids.npy", centroids)
                np.save(codec / "bucket_cutoffs.npy", cutoffs)
                np.save(codec / "bucket_weights.npy", np.zeros(1 << nbits, np.float32))
                np.save(codec / "avg_residual.npy", np.zeros(8, np.float32))
                np.save(codec / "cluster_threshold.npy", np.float32(0.5))
                (codec / "metadata.json").write_text(
                    json.dumps(
                        {
                            "num_chunks": 0,
                            "nbits": nbits,
                            "num_partitions": 2,
                            "num_embeddings": 0,
                            "avg_doclen": 0.0,
                            "num_passages": 0,
                            "next_passage_id": 0,
                            "num_centroids": 2,
                            "dim": 8,
                            "created_at": "",
                        }
                    )
                )

                embeddings = embeddings.astype(np.float16)
                scores = embeddings.astype(np.float32) @ centroids.T.astype(np.float32)
                codes = scores.astype(np.float16).argmax(axis=1)
                residuals = embeddings - centroids[codes]
                buckets = np.searchsorted(cutoffs, residuals, side="left")
                packed = np.packbits(
                    ((buckets[..., None] >> np.arange(nbits)) & 1).reshape(
                        len(codes), -1
                    ),
                    axis=1,
                )
                order = np.argsort(codes, kind="stable")
                pids = np.repeat(np.arange(4), [3, 0, 2, 1])
                for device in devices:
                    output = root / device.replace(":", "_")
                    build_from_codec(
                        source,
                        codec,
                        output,
                        device=device,
                        num_threads=2,
                        indexing_chunk_size=3,
                        compression_batch_size=2,
                        resume=True,
                    )
                    metadata = json.loads((output / "metadata.json").read_text())
                    self.assertEqual(
                        [
                            metadata[k]
                            for k in (
                                "num_chunks",
                                "num_passages",
                                "num_embeddings",
                                "next_passage_id",
                            )
                        ],
                        [2, 4, 6, 4],
                    )
                    np.testing.assert_array_equal(
                        np.load(output / "doclens.0.npy"), [3, 0, 2]
                    )
                    np.testing.assert_array_equal(
                        np.load(output / "codes.compacted.npy"), pids[order]
                    )
                    np.testing.assert_array_equal(
                        np.load(output / "residuals.compacted.npy"), packed[order]
                    )
                    searcher = CpuSearcher(output)
                    results = searcher.search(np.eye(8, dtype=np.float32)[:1], 1)
                    self.assertEqual(results, [[(0, 1.0)]])
                    with self.assertRaisesRegex(
                        RuntimeError, "Output index directory already contains"
                    ):
                        build_from_codec(source, codec, output, device=device)
                    self.check_compaction(
                        shutil.copytree(
                            output, output.with_name(output.name + "_compact")
                        ),
                        nbits,
                    )
                    self.check_disk_mutations(output, device, embeddings)

    def check_compaction(self, output, nbits):
        """Reclaim deleted rows, then compact the index down to zero centroids."""
        pids = output / "codes.compacted.npy"
        residuals = output / "residuals.compacted.npy"
        repacked = output / "residuals.repacked.compacted.npy"
        repacked.touch()
        original_inodes = (pids.stat().st_ino, residuals.stat().st_ino)
        new_centroids = np.eye(8, dtype=np.float32)[2:4]
        append_centroids(output, new_centroids)
        np.testing.assert_array_equal(
            np.load(output / "centroids.npy")[2:], new_centroids
        )
        np.testing.assert_array_equal(
            np.load(output / "sizes.compacted.npy")[-2:], [0, 0]
        )
        np.testing.assert_array_equal(
            np.load(output / "offsets.compacted.npy")[-3:], [6, 6, 6]
        )
        self.assertEqual((pids.stat().st_ino, residuals.stat().st_ino), original_inodes)
        self.assertFalse(repacked.exists())
        delete_passages(output, [0, 3])
        compact_index(output)
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(
            (metadata["num_passages"], metadata["next_passage_id"]), (2, 4)
        )
        np.testing.assert_array_equal(np.load(output / "codes.compacted.npy"), [2, 2])
        self.assertFalse((output / "deleted_pids.npy").exists())
        delete_passages(output, [1, 2])
        compact_index(output)
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(
            [
                metadata[key]
                for key in (
                    "num_chunks",
                    "num_centroids",
                    "num_passages",
                    "next_passage_id",
                )
            ],
            [0, 0, 0, 4],
        )
        self.assertEqual(np.load(output / "centroids.npy").shape, (0, 8))
        self.assertEqual(
            np.load(output / "residuals.compacted.npy").shape,
            (0, 8 * nbits // 8),
        )
        self.assertFalse((output / "0.metadata.json").exists())

    def check_disk_mutations(self, output, device, embeddings):
        """Check coalescing, percentile blending, and successive replacements."""
        if device == "cuda:0":
            self.check_cuda_search(output)
        source = output.with_name(output.name + "_new.npy")
        lengths = source.with_suffix(".doclens.npy")
        np.save(source, embeddings[[0, 2, 4]].astype(np.float32))
        np.save(lengths, np.array([1, 0, 2], np.int32))

        unaffected = output / "0.codes.npy"
        original_inode = unaffected.stat().st_ino
        # Older indexes may store I32 chunk codes, lengths and IDs.
        for name in ("1.codes.npy", "doclens.1.npy", "1.passage_ids.npy"):
            path = output / name
            np.save(path, np.load(path).astype(np.int32))
        np.save(output / "cluster_threshold.npy", np.array([0.5], np.float64))
        ids = add_from_npy(
            source,
            output,
            device=device,
            indexing_chunk_size=2,
            compression_batch_size=1,
        )
        self.assertEqual(ids, [4, 5, 6])
        self.assertEqual(unaffected.stat().st_ino, original_inode)
        np.testing.assert_array_equal(np.load(output / "1.passage_ids.npy"), [3, 4, 5])
        np.testing.assert_array_equal(np.load(output / "2.passage_ids.npy"), [6])
        threshold = np.percentile([0.125, 0.25, 0.5], 75)
        self.assertAlmostEqual(
            float(np.load(output / "cluster_threshold.npy")),
            (6 * 0.5 + 3 * threshold) / 9,
        )
        with self.assertRaisesRegex(RuntimeError, "must be unique"):
            update_from_npy(source, output, [0, 0, 3], device=device)
        delete_passages(output, [0, 2])
        np.save(source, embeddings[:1])
        np.save(lengths, np.array([1], np.int64))
        update_from_npy(source, output, [0], device=device)
        np.testing.assert_array_equal(np.load(output / "deleted_pids.npy"), [2])
        np.save(source, embeddings[:2])
        np.save(lengths, np.array([2, 0], np.int64))
        update_from_npy(source, output, [0, 3], device=device, compression_batch_size=1)
        compact_index(output)
        pids, counts = np.unique(
            np.load(output / "codes.compacted.npy"), return_counts=True
        )
        np.testing.assert_array_equal(pids, [0, 4, 6])
        np.testing.assert_array_equal(counts, [2, 1, 2])
        metadata = json.loads((output / "metadata.json").read_text())
        self.assertEqual(
            (
                metadata["num_passages"],
                metadata["num_embeddings"],
                metadata["next_passage_id"],
            ),
            (6, 5, 7),
        )

    def check_cuda_search(self, index):
        """Search a saved index on CUDA with masks, filters and deletions."""
        searcher = xtr_warp_rs.CudaSearcher(index)
        queries = np.zeros((3, 2, 8), np.float32)
        queries[0, 0, 0] = queries[2, 1, 0] = 1.0
        results = searcher.search(
            queries, top_k=5, nprobe=1, bound=1, batch_size=2, subsets=[[2], [], [0, 2]]
        )
        self.assertEqual(results, [[(2, 1.0)], [], [(0, 1.0), (2, 1.0)]])
        searcher.update_tombstones([0])
        self.assertEqual(
            searcher.search(queries[0], top_k=5, nprobe=1, bound=1), [[(2, 1.0)]]
        )
        expected = searcher.search(queries, top_k=5, nprobe=1, bound=1)
        self.assertEqual(
            searcher.search(queries, top_k=5, nprobe=1, bound=1, max_rows_per_query=1),
            expected,
        )
        self.assertEqual(
            searcher.search(
                queries[0],
                top_k=5,
                nprobe=1,
                bound=1,
                max_rows_per_query=1,
                subsets=[[]],
            ),
            [[]],
        )

    def test_trained_codec_uses_a_bounded_document_sample(self):
        """Train from supplied centroids and encode a document outside the sample."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "embeddings.npy"
            centroids = root / "centroids.npy"
            output = root / "index"
            values = np.ones((30, 8), dtype=np.float32)
            values[-1] = [1, 0.125, -0.25, 0.5, -1, 2, 0, 1]
            np.save(source, values)
            np.save(source.with_suffix(".doclens.npy"), np.array([20, 10], np.int32))
            np.save(centroids, np.eye(8, dtype=np.float16)[:2])
            build_from_centroids(
                source,
                centroids,
                output,
                nbits=4,
                seed=39,
                codec_sample_max_tokens=12,
                indexing_chunk_size=1,
                compression_batch_size=3,
            )

            # Only the second document fits the 12-token sample budget, and
            # the last row is the held-out token used to train the codec.
            heldout = values[-1] - np.eye(8, dtype=np.float32)[0]
            np.testing.assert_allclose(
                np.load(output / "bucket_cutoffs.npy"),
                np.quantile(heldout, np.arange(1, 16) / 16.0),
                rtol=0,
                atol=1e-6,
            )
            np.testing.assert_allclose(
                np.load(output / "bucket_weights.npy"),
                np.quantile(heldout, (np.arange(16) + 0.5) / 16.0),
                rtol=0,
                atol=1e-6,
            )
            np.testing.assert_array_equal(
                np.load(output / "avg_residual.npy"), np.abs(heldout)
            )
            np.testing.assert_allclose(
                np.load(output / "cluster_threshold.npy"), np.linalg.norm(heldout)
            )
            self.assertEqual(len(np.load(output / "codes.compacted.npy")), 30)
            self.assertEqual(CpuSearcher(output).dim, 8)

    def test_build_index_trains_seeded_centroids_from_embeddings(self):
        """Train a complete index and check that tiling preserves the result."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "embeddings.npy"
            vectors = np.eye(8, dtype=np.float32)[:2]
            np.save(source, np.tile(vectors, (12, 1)))
            np.save(source.with_suffix(".doclens.npy"), np.full(12, 2, dtype=np.int32))
            variants = [("small-tiles", "cpu", 1), ("wide-tiles", "cpu", 16)]
            if os.environ.get("XTR_WARP_TEST_CUDA") == "1":
                variants.extend(
                    [("small-cuda", "cuda:0", 1), ("wide-cuda", "cuda:0", 16)]
                )
            outputs = []
            for name, device, tile in variants:
                output = root / name
                outputs.append(output)
                build_index(
                    source,
                    output,
                    device=device,
                    cuda_kmeans=device.startswith("cuda"),
                    num_partitions=2,
                    seed=3,
                    kmeans_sample_max_bytes=8 * 4 * 16,
                    kmeans_data_chunk_size=tile,
                    kmeans_centroid_chunk_size=tile,
                    indexing_chunk_size=3,
                    compression_batch_size=5,
                    num_threads=2,
                )
                centers = np.load(output / "centroids.npy")
                np.testing.assert_array_equal(
                    centers[np.argmax(centers, axis=1).argsort()], vectors
                )
                scores = CpuSearcher(output).search(vectors[:1], 1)
                self.assertEqual(scores, [[(0, 1.0)]])
            for expected in outputs[0].glob("*.npy"):
                for output in outputs[1:]:
                    np.testing.assert_array_equal(
                        np.load(expected), np.load(output / expected.name)
                    )

    def test_persistent_deletes(self):
        """A reloaded CPU searcher reads the native writer's int64 snapshot."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            data = self.make_index(path, 4, np.int32, np.float32)
            big_pid = int(data[2][0])
            delete_passages(path, [big_pid, 4, 4])
            deleted = np.load(path / "deleted_pids.npy")
            self.assertEqual(deleted.dtype, np.dtype("int64"))
            np.testing.assert_array_equal(deleted, [3, 4, big_pid])
            queries = np.array([[1, 0, 0, 0]], dtype=np.float32)
            result = CpuSearcher(path).search(queries, 10, nprobe=2)
            self.assertEqual(result, [[(2, 0.5)]])

    def make_index(self, path, nbits, pid_dtype, float_dtype):
        """Write tiny postings including a duplicate, a sentinel and a deletion."""
        big_pid = 2**30
        centroids = np.array(
            [[1, 0.125, 0, 0], [0.5, 0.75, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]],
            dtype=float_dtype,
        )
        sizes = np.array([4, 3, 0, 2], dtype=np.int32)
        pids = np.array([big_pid, 3, big_pid, -1, 3, 4, 2, 7, 8], dtype=pid_dtype)
        weights = np.zeros(2**nbits, dtype=float_dtype)
        weights[-1] = -0.5
        codes = np.array(
            [
                [2**nbits - 1, 0, 0, 0],
                [0, 2**nbits - 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 2**nbits - 1, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
                [0, 0, 0, 0],
            ],
            dtype=np.uint8,
        )
        # Only zero and all-ones bucket IDs are used, so stored bit reversal
        # leaves each code unchanged.
        packed = np.packbits(
            ((codes[..., None] >> np.arange(nbits - 1, -1, -1)) & 1).reshape(
                len(codes), -1
            ),
            axis=1,
        )
        arrays = {
            "centroids": centroids,
            "bucket_weights": weights,
            "sizes.compacted": sizes,
            "offsets.compacted": np.concatenate(([0], np.cumsum(sizes))),
            "codes.compacted": pids,
            "residuals.compacted": packed,
            "deleted_pids": np.array([3], dtype=np.int64),
            "pole_u1": np.zeros(4, dtype=np.float32),
        }
        for name, array in arrays.items():
            np.save(path / f"{name}.npy", array)
        metadata = {
            "num_chunks": 1,
            "nbits": nbits,
            "num_partitions": 4,
            "num_embeddings": len(pids),
            "avg_doclen": 1.5,
            "num_passages": 6,
            "next_passage_id": big_pid + 1,
            "num_centroids": 4,
            "dim": 4,
            "created_at": "",
        }
        (path / "metadata.json").write_text(json.dumps(metadata))
        return (
            centroids.astype(np.float32),
            sizes,
            pids,
            weights[codes].astype(np.float32),
        )

    def reference(self, data, query, options, allowed=None, deleted=(3,)):
        """Compute selection and signed missing-similarity scoring independently."""
        centroids, sizes, pids, residuals = data
        offsets = np.concatenate(([0], np.cumsum(sizes)))
        token_scores = []
        missing = []
        for token in query:
            dots = centroids @ token
            scores = {}
            mse = 0.0
            if np.any(token) and dots.max() >= options["centroid_score_threshold"]:
                rank = sorted(range(len(dots)), key=lambda c: (-dots[c], c))
                rank = rank[: options["bound"]]
                count = 0
                for cell in rank:
                    count += sizes[cell]
                    mse = float(dots[cell])
                    if count >= options["t_prime"]:
                        break
                for cell in rank[: options["nprobe"]]:
                    for row in range(offsets[cell], offsets[cell + 1]):
                        pid = int(pids[row])
                        if pid < 0 or (allowed is not None and pid not in allowed):
                            continue
                        value = float(dots[cell] + residuals[row] @ token)
                        scores[pid] = max(scores.get(pid, -np.inf), value)
            token_scores.append(scores)
            missing.append(mse)
        candidates = set().union(*(row.keys() for row in token_scores))
        ranked = sorted(
            (
                (
                    pid,
                    sum(
                        row.get(pid, mse)
                        for row, mse in zip(token_scores, missing, strict=True)
                    ),
                )
                for pid in candidates
            ),
            key=lambda item: (-item[1], item[0]),
        )
        budget = max(options["top_k"], options["max_candidates"])
        return [r for r in ranked[:budget] if r[0] not in deleted][: options["top_k"]]

    def test_native_search(self):
        """Check both widths, PID dtypes, filters, precision and thread counts."""
        queries = np.array(
            [
                [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0]],
                [[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]],
                [[0, 0, 0, 0]] * 3,
            ],
            dtype=np.float32,
        )
        for nbits in (2, 4):
            for float_dtype in (np.float16, np.float64):
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory)
                    data = self.make_index(path, nbits, np.int32, float_dtype)
                    # Preserve the loader's preference for repacked residuals.
                    (path / "residuals.compacted.npy").rename(
                        path / "residuals.repacked.compacted.npy"
                    )
                    searcher = CpuSearcher(path)
                    panels = CpuSearcher(path, centroid_layout="panels")
                    source = CpuDLPackSource(queries)
                    self.assertEqual(
                        searcher.search(source, 9), searcher.search(queries, 9)
                    )
                    self.assertEqual(source.calls, 1)
                    for int8 in (False, True):
                        for target in (4, 100):
                            for budget in (1, 9):
                                options = {
                                    "top_k": 1 if budget == 1 else 9,
                                    "bound": 4,
                                    "nprobe": 3,
                                    "t_prime": target,
                                    "centroid_score_threshold": 0.0,
                                    "max_candidates": budget,
                                    "int8": int8,
                                }
                                for subsets in (
                                    None,
                                    [[]],
                                    [[2, 4, 8]],
                                    [[2, 3], [7, 8], []],
                                ):
                                    expected = [
                                        self.reference(
                                            data,
                                            query,
                                            options,
                                            None
                                            if subsets is None
                                            else subsets[i if len(subsets) > 1 else 0],
                                        )
                                        for i, query in enumerate(queries)
                                    ]
                                    actual = searcher.search(
                                        queries,
                                        **options,
                                        subsets=subsets,
                                        num_threads=2,
                                    )
                                    self.assertEqual(actual, expected)
                                    self.assertEqual(
                                        actual,
                                        searcher.search(
                                            queries, **options, subsets=subsets
                                        ),
                                    )
                                    self.assertEqual(
                                        actual,
                                        panels.search(
                                            queries,
                                            **options,
                                            subsets=subsets,
                                            num_threads=2,
                                        ),
                                    )
                    negative = np.array([[-1, -1, -1, 0]], dtype=np.float32)
                    negative_options = {
                        "bound": 4,
                        "nprobe": 4,
                        "centroid_score_threshold": -2.0,
                        "t_prime": 400,
                    }
                    self.assertEqual(
                        panels.search(negative, 9, **negative_options),
                        searcher.search(negative, 9, **negative_options),
                    )
                    padded = np.pad(queries, ((0, 0), (0, 2), (0, 0)))
                    self.assertEqual(
                        panels.search(padded, 9), panels.search(queries, 9)
                    )
                    self.assertEqual(searcher.search(queries[2], 10), [[]])
                    self.assertEqual(
                        searcher.search(np.empty((0, 3, 4), dtype=np.float32), 10), []
                    )
                    self.assertEqual(
                        searcher.search(np.empty((2, 0, 4), dtype=np.float32), 10),
                        [[], []],
                    )
                    self.assertEqual(searcher.search(queries, 0), [[], [], []])
                    with self.assertRaises(ValueError):
                        searcher.search(queries[..., ::2], 10)
                    with self.assertRaises(RuntimeError):
                        searcher.search(queries, 10, subsets=[[], []])
                    searcher.update_tombstones([2, 4, 7, 8, int(data[2][0])])
                    self.assertEqual(searcher.search(queries, 10), [[], [], []])


if __name__ == "__main__":
    unittest.main()
