"""Tests for corpus pole persistence, version mismatch warning, and rq2 adaptive probing."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from xtr_warp import XTRWarp, xtr_warp_rs

CUDA_ENABLED = os.environ.get("XTR_WARP_TEST_CUDA") == "1"


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norms > 1e-12, x / np.maximum(norms, 1e-12), 0.0).astype(
        np.float32
    )


def _make_anisotropic_docs(
    rng: np.random.Generator,
    num_docs: int,
    doc_len: int,
    dim: int,
    cone_strength: float = 0.85,
) -> list[np.ndarray]:
    """Generate unit-norm documents concentrated around e_0 (anisotropic cone)."""
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    docs = []
    for _ in range(num_docs):
        noise = rng.standard_normal((doc_len, dim)).astype(np.float32)
        noise[:, 0] = 0.0
        noise = _normalize(noise)
        alpha = rng.uniform(cone_strength, 0.995, size=(doc_len, 1)).astype(np.float32)
        radius = np.sqrt(np.maximum(0.0, 1.0 - alpha * alpha)).astype(np.float32)
        vecs = _normalize(alpha * pole + radius * noise)
        docs.append(vecs)
    return docs


def _make_zero_mean_isotropic_docs(
    rng: np.random.Generator, num_docs: int, doc_len: int, dim: int
) -> list[np.ndarray]:
    """Generate exactly zero-mean isotropic documents (paired +v and -v tokens)."""
    assert doc_len % 2 == 0
    docs = []
    for _ in range(num_docs):
        half = _normalize(rng.standard_normal((doc_len // 2, dim)).astype(np.float32))
        vecs = np.concatenate([half, -half], axis=0)
        docs.append(vecs)
    return docs


def _make_varied_rq_queries(
    rng: np.random.Generator, num_queries: int, num_tokens: int, dim: int
) -> np.ndarray:
    """Queries spanning near-pole (low r_q) to orthogonal (high r_q) tokens."""
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    queries = np.zeros((num_queries, num_tokens, dim), dtype=np.float32)
    alphas = np.linspace(0.995, 0.0, num_tokens, dtype=np.float32)
    for q in range(num_queries):
        perm = rng.permutation(num_tokens)
        noise = rng.standard_normal((num_tokens, dim)).astype(np.float32)
        noise[:, 0] = 0.0
        noise = _normalize(noise)
        a = alphas[perm][:, None]
        r = np.sqrt(np.maximum(0.0, 1.0 - a * a)).astype(np.float32)
        queries[q] = _normalize(a * pole + r * noise)
    return queries


def _assert_results_close(actual, expected, atol: float = 1e-4) -> None:
    assert len(actual) == len(expected)
    for q_idx, (a_row, e_row) in enumerate(zip(actual, expected, strict=True)):
        assert [p for p, _ in a_row] == [p for p, _ in e_row], (
            f"Query {q_idx} PID mismatch: {a_row} vs {e_row}"
        )
        for (pid, a_s), (_, e_s) in zip(a_row, e_row, strict=True):
            assert abs(a_s - e_s) <= atol, (
                f"Query {q_idx} PID {pid} score diff: {a_s} vs {e_s}"
            )


def test_pole_persisted_and_version_mismatch_warning(tmp_path: Path, capfd):
    rng = np.random.default_rng(7)
    dim = 32
    docs = _make_anisotropic_docs(rng, num_docs=40, doc_len=6, dim=dim, cone_strength=0.88)
    all_vecs = np.concatenate(docs, axis=0).astype(np.float64)
    expected_mean = all_vecs.mean(axis=0)
    expected_norm = float(np.linalg.norm(expected_mean))
    expected_pole = (expected_mean / expected_norm).astype(np.float32)

    idx_dir = tmp_path / "aniso_idx"
    warp = XTRWarp(str(idx_dir))
    warp.create(docs, device="cpu", num_partitions=16, nbits=4, seed=42)

    pole_path = idx_dir / "pole_u1.npy"
    assert pole_path.is_file()
    saved_pole = np.load(pole_path)
    assert saved_pole.shape == (dim,)
    assert saved_pole.dtype == np.float32
    assert np.allclose(saved_pole, expected_pole, atol=1e-5)

    meta = json.loads((idx_dir / "metadata.json").read_text())
    assert meta.get("version") is not None
    assert abs(meta["doc_mean_norm"] - expected_norm) < 1e-5

    # Incremental add/compact preserves pole_u1.npy and doc_mean_norm.
    warp.load(device="cpu")
    extra_docs = _make_anisotropic_docs(rng, num_docs=4, doc_len=4, dim=dim)
    warp.add(extra_docs)
    warp.delete([0, 1], compact_threshold=None)
    warp.compact()
    assert np.array_equal(np.load(pole_path), saved_pole)
    assert json.loads((idx_dir / "metadata.json").read_text())["doc_mean_norm"] == meta["doc_mean_norm"]
    warp.free()

    # Loading an index stamped with a different library version emits a stderr warning.
    meta_old = json.loads((idx_dir / "metadata.json").read_text())
    meta_old["version"] = "0.0.1-old"
    (idx_dir / "metadata.json").write_text(json.dumps(meta_old))
    capfd.readouterr()
    _ = xtr_warp_rs.CpuSearcher(idx_dir)
    err = capfd.readouterr().err
    assert "0.0.1-old" in err

    # Short queries (L_q = 1, 2) match uniform; invalid probe_weighting raises ValueError.
    cpu = xtr_warp_rs.CpuSearcher(idx_dir)
    for l_q in (1, 2):
        q = _make_varied_rq_queries(rng, num_queries=3, num_tokens=l_q, dim=dim)
        u = cpu.search(
            q, top_k=10, nprobe=3, bound=16, t_prime=20,
            centroid_score_threshold=-1.0, int8=False,
            refine_candidates=20, probe_weighting="uniform",
        )
        r = cpu.search(
            q, top_k=10, nprobe=3, bound=16, t_prime=20,
            centroid_score_threshold=-1.0, int8=False,
            refine_candidates=20, probe_weighting="rq2",
        )
        _assert_results_close(r, u, atol=1e-6)

    with pytest.raises(ValueError, match="probe_weighting"):
        cpu.search(q, top_k=5, probe_weighting="invalid")


def test_isotropic_self_gates_to_uniform(tmp_path: Path):
    rng = np.random.default_rng(13)
    dim = 32
    docs = _make_zero_mean_isotropic_docs(rng, num_docs=40, doc_len=6, dim=dim)
    idx_dir = tmp_path / "iso_idx"
    XTRWarp(str(idx_dir)).create(docs, device="cpu", num_partitions=16, nbits=4, seed=42)

    saved_pole = np.load(idx_dir / "pole_u1.npy")
    assert np.allclose(saved_pole, 0.0, atol=1e-6)
    meta = json.loads((idx_dir / "metadata.json").read_text())
    assert meta["doc_mean_norm"] < 1e-6

    queries = _normalize(rng.standard_normal((5, 8, dim)).astype(np.float32))
    cpu = xtr_warp_rs.CpuSearcher(idx_dir)
    unif = cpu.search(
        queries, top_k=10, nprobe=3, bound=16, t_prime=20,
        centroid_score_threshold=-1.0, int8=False, probe_weighting="uniform",
    )
    rq2 = cpu.search(
        queries, top_k=10, nprobe=3, bound=16, t_prime=20,
        centroid_score_threshold=-1.0, int8=False, probe_weighting="rq2",
    )
    _assert_results_close(rq2, unif, atol=1e-6)

    if CUDA_ENABLED:
        cuda = xtr_warp_rs.CudaSearcher(idx_dir)
        cuda_unif = cuda.search(
            queries, top_k=10, nprobe=3, bound=16, t_prime=20,
            centroid_score_threshold=-1.0, probe_weighting="uniform",
        )
        cuda_rq2 = cuda.search(
            queries, top_k=10, nprobe=3, bound=16, t_prime=20,
            centroid_score_threshold=-1.0, probe_weighting="rq2",
        )
        _assert_results_close(cuda_rq2, cuda_unif, atol=1e-6)


def test_rq2_cpu_cuda_sharded_dlpack_parity(tmp_path: Path):
    rng = np.random.default_rng(104)
    dim = 96
    num_centroids = 32
    docs = _make_anisotropic_docs(rng, num_docs=80, doc_len=8, dim=dim, cone_strength=0.88)
    idx_dir = tmp_path / "parity_4b"
    XTRWarp(str(idx_dir)).create(
        docs, device="cpu", num_partitions=num_centroids, nbits=4, seed=42
    )

    # Variable-length queries with interior, leading, trailing, and all-zero masks.
    queries = _make_varied_rq_queries(rng, num_queries=6, num_tokens=10, dim=dim)
    queries[1, 3, :] = 0.0
    queries[2, 7:, :] = 0.0
    queries[3, 0, :] = 0.0
    queries[4, :, :] = 0.0

    cpu = xtr_warp_rs.CpuSearcher(idx_dir)
    configs = [
        dict(nprobe=3, bound=8, refine_candidates=None, probe_weighting="rq2"),
        dict(nprobe=3, bound=16, refine_candidates=32, probe_weighting="rq2"),
        dict(nprobe=3, bound=16, refine_candidates=32, probe_weighting="uniform"),
    ]

    for cfg in configs:
        cpu_res = cpu.search(
            queries,
            top_k=10,
            t_prime=40,
            centroid_score_threshold=-1.0,
            max_candidates=64,
            int8=False,
            **cfg,
        )
        assert cpu_res[4] == []

        if not CUDA_ENABLED:
            continue

        cuda = xtr_warp_rs.CudaSearcher(idx_dir)
        cuda_res = cuda.search(
            queries,
            top_k=10,
            t_prime=40,
            centroid_score_threshold=-1.0,
            max_candidates=64,
            batch_size=4,
            **cfg,
        )
        # VRAM-tiled CUDA (forces token-tiled path)
        cuda_tiled = cuda.search(
            queries,
            top_k=10,
            t_prime=40,
            centroid_score_threshold=-1.0,
            max_candidates=64,
            batch_size=4,
            cuda_workspace_bytes=256 * 1024,
            **cfg,
        )
        _assert_results_close(cuda_tiled, cuda_res, atol=1e-5)

        # Prepared device-resident query batch (exercises single-sync xtr_query_pole_stats!)
        prepared = cuda.prepare_queries(queries, False)
        cuda_prep = cuda.search(
            prepared,
            top_k=10,
            t_prime=40,
            centroid_score_threshold=-1.0,
            max_candidates=64,
            batch_size=4,
            **cfg,
        )
        _assert_results_close(cuda_prep, cuda_res, atol=1e-5)

        # Hybrid CPU+GPU sharded
        sharded = xtr_warp_rs.CudaSearcher.sharded(
            idx_dir, [("cuda:0", 0.5), ("cpu", 0.5)], mmap=False
        )
        sharded_res = sharded.search(
            queries,
            top_k=10,
            t_prime=40,
            centroid_score_threshold=-1.0,
            max_candidates=64,
            batch_size=4,
            **cfg,
        )
        _assert_results_close(sharded_res, cuda_res, atol=1e-5)

        if cfg["refine_candidates"] is not None:
            cpu_full = cpu.search(
                queries,
                top_k=10,
                nprobe=num_centroids,
                bound=num_centroids,
                t_prime=1000,
                centroid_score_threshold=-1.0,
                max_candidates=80,
                int8=False,
                refine_candidates=80,
                probe_weighting=cfg["probe_weighting"],
            )
            cuda_full = cuda.search(
                queries,
                top_k=10,
                nprobe=num_centroids,
                bound=num_centroids,
                t_prime=1000,
                centroid_score_threshold=-1.0,
                max_candidates=80,
                refine_candidates=80,
                probe_weighting=cfg["probe_weighting"],
            )
            _assert_results_close(cuda_full, cpu_full, atol=1e-5)
        else:
            for q_idx in range(len(queries)):
                assert len(cuda_res[q_idx]) == len(cpu_res[q_idx])
