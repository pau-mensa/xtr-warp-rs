"""Differential coverage for the opt-in native CUDA search adapter."""

import os

import numpy as np
import pytest
import torch
from xtr_warp import XTRWarp

pytestmark = pytest.mark.skipif(
    os.environ.get("XTR_WARP_NATIVE_CUDA") != "1" or not torch.cuda.is_available(),
    reason="requires the native CUDA adapter build and XTR_WARP_NATIVE_CUDA=1",
)


@pytest.mark.parametrize("dim,nbits", [(96, 2), (96, 4), (128, 2), (128, 4)])
def test_native_cuda_matches_torch(tmp_path, monkeypatch, dim, nbits):
    batch_mode = os.environ.get("XTR_WARP_NATIVE_BATCH", "0")
    gemm_mode = os.environ.get("XTR_WARP_NATIVE_GEMM", "0")
    torch.manual_seed(42)
    index_path = tmp_path / "index"
    idx = XTRWarp(index=str(index_path))
    docs = [
        torch.nn.functional.normalize(torch.randn(40, dim), dim=-1) for _ in range(64)
    ]
    idx.create(
        embeddings_source=docs,
        num_partitions=8,
        kmeans_niters=4,
        nbits=nbits,
        seed=42,
        device="cpu",
    )
    # Exercise both supported PID storage widths on the legacy reader.
    codes = index_path / "codes.compacted.npy"
    np.save(codes, np.load(codes).astype(np.int32 if nbits == 2 else np.int64))
    assert np.load(index_path / "sizes.compacted.npy").max() > 256
    queries = torch.nn.functional.normalize(torch.randn(5, 13, dim), dim=-1)
    queries[0] = 0
    queries[1, 3:] = 0
    options = dict(
        top_k=20,
        nprobe=8,
        centroid_score_threshold=0,
        batch_size=3,
        num_threads=2,
        show_progress=False,
    )

    for placement, streams in [
        ("cuda", 0),
        ("cuda", 4),
        ({"cuda:0": 0.5, "cpu": 0.5}, 4),
    ]:
        idx.load(placement, dtype=torch.float32)
        try:
            for subset in [None, [[0], list(range(20)), [], [10, 11], [1, 2, 3]]]:
                monkeypatch.setenv("XTR_WARP_NATIVE_CUDA", "0")
                monkeypatch.setenv("XTR_WARP_NATIVE_BATCH", "0")
                monkeypatch.setenv("XTR_WARP_NATIVE_GEMM", "0")
                expected = idx.search(
                    queries, subset=subset, cuda_streams=streams, **options
                )
                monkeypatch.setenv("XTR_WARP_NATIVE_CUDA", "1")
                monkeypatch.setenv("XTR_WARP_NATIVE_BATCH", batch_mode)
                monkeypatch.setenv("XTR_WARP_NATIVE_GEMM", gemm_mode)
                actual = idx.search(
                    queries, subset=subset, cuda_streams=streams, **options
                )
                assert actual[0] == expected[0] == []
                for a, b in zip(actual, expected, strict=True):
                    # The retained merger subtracts global FP32 prefixes;
                    # tiny residual-score differences can grow during that reduction.
                    assert dict(a) == pytest.approx(dict(b), abs=1e-4)
        finally:
            idx.free()


@pytest.mark.skipif(
    os.environ.get("XTR_WARP_NATIVE_BATCH") != "1",
    reason="requires batched native CUDA range preparation",
)
def test_native_microbatch_matches_per_query(tmp_path, monkeypatch):
    """The row cap splits a requested batch without losing padded queries."""
    torch.manual_seed(19)
    dim = 96
    idx = XTRWarp(index=str(tmp_path / "index"))
    idx.create(
        embeddings_source=[
            torch.nn.functional.normalize(torch.randn(32, dim), dim=-1)
            for _ in range(32)
        ],
        num_partitions=8,
        kmeans_niters=4,
        nbits=2,
        seed=19,
        device="cpu",
    )
    queries = torch.zeros(5, 400, dim)
    queries[1:, :7] = torch.nn.functional.normalize(torch.randn(4, 7, dim), dim=-1)
    options = dict(
        top_k=10,
        nprobe=8,
        centroid_score_threshold=0,
        batch_size=5,
        num_threads=2,
        show_progress=False,
    )
    idx.load("cuda", dtype=torch.float32)
    try:
        for streams, threads in [(0, 1), (4, 2), (4, 2), (0, 1)]:
            options["num_threads"] = threads
            monkeypatch.setenv("XTR_WARP_NATIVE_BATCH", "0")
            expected = idx.search(queries, cuda_streams=streams, **options)
            monkeypatch.setenv("XTR_WARP_NATIVE_BATCH", "1")
            monkeypatch.setenv("XTR_WARP_NATIVE_WAVE_ROWS", "1")
            actual = idx.search(queries, cuda_streams=streams, **options)
            assert len(actual) == len(expected) == 5
            assert actual[0] == expected[0] == []
            for a, b in zip(actual, expected, strict=True):
                assert dict(a) == pytest.approx(dict(b), abs=1e-4)
    finally:
        idx.free()
