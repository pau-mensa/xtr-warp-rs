"""Public CUDA search and shard assembly regressions."""

from __future__ import annotations

import numpy as np
import pytest
from xtr_warp import XTRWarp, xtr_warp_rs
from xtr_warp.rerank import rerank_with_maxsim


def _device_count():
    try:
        return xtr_warp_rs.cuda_device_count()
    except RuntimeError:
        return 0


pytestmark = pytest.mark.skipif(_device_count() == 0, reason="requires a CUDA device")


def _vectors(generator, shape):
    values = generator.standard_normal(shape, dtype=np.float32)
    return values / np.linalg.norm(values, axis=-1, keepdims=True)


def _assert_equal(left, right, tolerance=1e-5):
    for expected, actual in zip(left, right, strict=True):
        assert [pid for pid, _ in actual] == [pid for pid, _ in expected]
        np.testing.assert_allclose(
            [score for _, score in actual],
            [score for _, score in expected],
            rtol=0,
            atol=tolerance,
        )


@pytest.mark.parametrize("dim", [96, 128])
@pytest.mark.parametrize("nbits", [2, 4])
@pytest.mark.parametrize(
    "placement", ["cuda:0", {"cuda:0": 1, "cpu": 1}, {"cpu": 1, "cuda:0": 1}]
)
def test_native_cuda_matches_single_device(tmp_path, dim, nbits, placement):
    generator = np.random.default_rng(42)
    documents = _vectors(generator, (64, 40, dim))
    queries = _vectors(generator, (5, 13, dim))
    index = XTRWarp(tmp_path / "index").create(
        documents,
        "cuda:0",
        num_partitions=16,
        nbits=nbits,
        kmeans_niters=2,
    )
    get_results = dict(top_k=8, nprobe=5, t_prime=900, centroid_score_threshold=0)
    cases = (None, list(range(32)), [[0, 1, 2], [], [12], [25, 30], [40]])
    index.load("cuda:0")
    expected = [index.search(queries, subset=subset, **get_results) for subset in cases]
    index.free()
    index.load(placement)
    for result, subset in zip(expected, cases, strict=True):
        _assert_equal(result, index.search(queries, subset=subset, **get_results))


def test_native_microbatch_matches_per_query(tmp_path):
    generator = np.random.default_rng(19)
    dim = 128
    index = XTRWarp(tmp_path / "index").create(
        _vectors(generator, (48, 32, dim)),
        "cpu",
        num_partitions=8,
    )
    queries = np.zeros((5, 400, dim), dtype=np.float32)
    queries[1:, :7] = _vectors(generator, (4, 7, dim))
    index.load("cuda:0")
    options = dict(top_k=10, nprobe=3, centroid_score_threshold=0)
    expected = [index.search(query, batch_size=1, **options)[0] for query in queries]
    for batch_size in (1, 2, 32):
        actual = index.search(queries, batch_size=batch_size, **options)
        assert actual[0] == []
        _assert_equal(expected, actual)


def test_small_cuda_workspace_preserves_filtered_results(tmp_path):
    """Force PID partitions with padded, empty, and filtered queries."""
    generator = np.random.default_rng(42)
    index = XTRWarp(tmp_path / "index").create(
        _vectors(generator, (64, 15, 128)),
        "cpu",
        num_partitions=16,
        nbits=2,
    )
    queries = _vectors(generator, (3, 5, 128))
    queries[0, 3:] = 0
    queries[1] = 0
    options = {
        "top_k": 8,
        "bound": 16,
        "nprobe": 4,
        "max_candidates": 9,
        "centroid_score_threshold": 0,
    }
    subsets = [[*range(60), 0, 12], [], [4, 38, 42, 63]]
    index.load("cuda:0")
    expected = index.search(queries, subset=subsets, **options)
    assert expected[0]
    assert expected[1] == []
    with pytest.raises(
        RuntimeError, match=r"cuda:0.*at least .*one query token and one document slot"
    ):
        index.search(queries, subset=subsets, cuda_workspace_bytes=1, **options)
    for placement in ("cuda:0", {"cuda:0": 1, "cpu": 1}):
        index.free()
        index.load(placement)
        actual = index.search(
            queries, subset=subsets, cuda_workspace_bytes=3_850, **options
        )
        _assert_equal(expected, actual)


@pytest.mark.skipif(_device_count() < 2, reason="requires two CUDA devices")
@pytest.mark.parametrize("reverse", [False, True])
def test_two_gpu_shards_match_single_gpu(tmp_path, reverse):
    generator = np.random.default_rng(65)
    index = XTRWarp(tmp_path / "index").create(
        _vectors(generator, (64, 40, 128)),
        "cpu",
        num_partitions=16,
    )
    queries = _vectors(generator, (5, 37, 128))
    options = dict(top_k=10, nprobe=4, centroid_score_threshold=0)
    index.load("cuda:0")
    expected = index.search(queries, **options)
    index.free()
    devices = [("cuda:0", 0.6), ("cuda:1", 0.4)]
    index.load(dict(reversed(devices) if reverse else devices))
    _assert_equal(expected, index.search(queries, **options))
    _assert_equal(
        expected, index.search(queries, cuda_workspace_bytes=9_744, **options)
    )


def test_cuda_maxsim_reranking_keeps_ties_and_negative_scores() -> None:
    """Check negative MaxSim scores and deterministic ordering on CUDA."""
    queries = np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]], dtype=np.float32)
    docs = [
        np.array(matrix, dtype=np.float32)
        for matrix in ([[-1, -3], [-3, -1]], [[-1, -1]], [[-4, -4]], [[1, 2]])
    ]
    options = {
        "queries_embeddings": queries,
        "documents_embeddings": docs,
        "candidates": [[(2, 0), (1, 0), (0, 0), (3, 0)], []],
        "top_k": 3,
        "max_rerank": 3,
    }
    expected = rerank_with_maxsim(**options, device="cpu")
    assert expected == [[(0, -2.0), (1, -2.0), (2, -8.0)], []]
    _assert_equal(expected, rerank_with_maxsim(**options, device="cuda:0"))

    options["queries_embeddings"] = queries[0, :, :0]
    options["documents_embeddings"] = [doc[:, :0] for doc in docs]
    options["candidates"] = [[(2, 0), (-1, 0), (0, 0)]]
    options["top_k"] = -1
    expected = rerank_with_maxsim(**options, device="cpu")
    assert expected == [[(-1, 0.0), (0, 0.0)]]
    _assert_equal(expected, rerank_with_maxsim(**options, device="cuda:0"))
