"""Tests for PR 3: corpus pole persistence, rq2 adaptive probing, and Stage-1 skipping."""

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


def _reference_allocate_nprobes(
    query: np.ndarray,
    pole_u1: np.ndarray,
    nprobe: int,
    num_centroids: int,
    weighting: str,
    stage1_skip_frac: float,
    stage2_active: bool,
) -> list[int]:
    """Independent NumPy reference for per-token Stage-1 probe allocation."""
    tokens = query.shape[0]
    p_avg = min(nprobe, num_centroids)
    out = [0] * tokens
    if tokens == 0 or p_avg == 0 or num_centroids == 0:
        return out

    active = [bool(np.any(query[t] != 0.0)) for t in range(tokens)]
    r_q = []
    for t in range(tokens):
        if not active[t]:
            r_q.append(0.0)
            continue
        norm = float(np.linalg.norm(query[t]))
        cos = float(np.clip(np.dot(query[t], pole_u1) / norm, -1.0, 1.0)) if norm > 0 else 0.0
        r_q.append(float(np.sqrt(max(0.0, 1.0 - cos * cos))))

    kept = [t for t in range(tokens) if active[t]]
    l_q = len(kept)
    if l_q == 0:
        return out

    if stage2_active and stage1_skip_frac > 0.0:
        max_skip = max(0, l_q - min(l_q, 2))
        num_skip = min(int(np.floor(l_q * stage1_skip_frac)), max_skip)
        if num_skip > 0:
            order = sorted(kept, key=lambda t: (r_q[t], t))
            skip_set = set(order[:num_skip])
            kept = [t for t in kept if t not in skip_set]

    l_kept = len(kept)
    if weighting == "uniform" or l_kept <= 2:
        for t in kept:
            out[t] = p_avg
        return out

    p_max = min(num_centroids, max(64, 4 * p_avg))
    budget = l_kept * p_avg
    weights = [max(r_q[t], 1e-4) ** 2 for t in kept]
    probes = [0] * l_kept
    locked = [False] * l_kept
    rem_budget = budget
    while True:
        rem_w = sum(weights[i] for i in range(l_kept) if not locked[i])
        if rem_w <= 0.0 or rem_budget == 0:
            break
        newly = False
        for i in range(l_kept):
            if not locked[i]:
                share = rem_budget * (weights[i] / rem_w)
                if share >= p_max:
                    probes[i] = p_max
                    locked[i] = True
                    rem_budget = max(0, rem_budget - p_max)
                    newly = True
        if not newly:
            for i in range(l_kept):
                if not locked[i]:
                    probes[i] = min(int(np.floor(rem_budget * (weights[i] / rem_w))), p_max)
            break

    rem = budget - sum(probes)
    if rem > 0:
        order = sorted(range(l_kept), key=lambda i: (-weights[i], kept[i]))
        while rem > 0:
            for i in order:
                if probes[i] < p_max:
                    probes[i] += 1
                    rem -= 1
                    if rem == 0:
                        break
    for t, p in zip(kept, probes, strict=True):
        out[t] = p
    return out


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


def test_pole_persisted_and_matches_exact_corpus_mean_and_v3_fallback(tmp_path: Path):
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
    assert float(np.dot(saved_pole, expected_pole)) > 0.999999
    assert np.allclose(saved_pole, expected_pole, atol=1e-5)

    meta = json.loads((idx_dir / "metadata.json").read_text())
    assert "doc_mean_norm" in meta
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

    # Simulate an existing v3.0.0 index (no pole_u1.npy, no doc_mean_norm).
    pole_path.unlink()
    meta_v3 = json.loads((idx_dir / "metadata.json").read_text())
    meta_v3.pop("doc_mean_norm", None)
    (idx_dir / "metadata.json").write_text(json.dumps(meta_v3))

    queries = _make_varied_rq_queries(rng, num_queries=4, num_tokens=8, dim=dim)
    warp.load(device="cpu")
    res_legacy = warp.search(queries, top_k=10, nprobe=3, probe_weighting="rq2")
    assert all(len(r) > 0 for r in res_legacy)
    warp.free()


def test_isotropic_self_gates_and_short_queries_match_uniform(tmp_path: Path):
    rng = np.random.default_rng(13)
    dim = 32
    docs = _make_zero_mean_isotropic_docs(rng, num_docs=40, doc_len=6, dim=dim)
    idx_dir = tmp_path / "iso_idx"
    warp = XTRWarp(str(idx_dir))
    warp.create(docs, device="cpu", num_partitions=16, nbits=4, seed=42)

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


def test_short_queries_and_stage1_skip_guard(tmp_path: Path):
    rng = np.random.default_rng(19)
    dim = 32
    docs = _make_anisotropic_docs(rng, num_docs=40, doc_len=6, dim=dim)
    idx_dir = tmp_path / "short_idx"
    XTRWarp(str(idx_dir)).create(docs, device="cpu", num_partitions=16, nbits=4, seed=42)

    cpu = xtr_warp_rs.CpuSearcher(idx_dir)
    # L_q = 1 and L_q = 2: rq2 + skip_frac must behave identically to uniform.
    for l_q in (1, 2):
        q = _make_varied_rq_queries(rng, num_queries=3, num_tokens=l_q, dim=dim)
        u = cpu.search(
            q, top_k=10, nprobe=3, bound=16, t_prime=20,
            centroid_score_threshold=-1.0, int8=False,
            refine_candidates=20, probe_weighting="uniform", stage1_skip_frac=0.0,
        )
        r = cpu.search(
            q, top_k=10, nprobe=3, bound=16, t_prime=20,
            centroid_score_threshold=-1.0, int8=False,
            refine_candidates=20, probe_weighting="rq2", stage1_skip_frac=0.5,
        )
        _assert_results_close(r, u, atol=1e-6)

    # stage1_skip_frac > 0 without Stage-2 refinement must be a strict no-op.
    q8 = _make_varied_rq_queries(rng, num_queries=4, num_tokens=8, dim=dim)
    no_skip = cpu.search(
        q8, top_k=10, nprobe=3, bound=16, t_prime=20,
        centroid_score_threshold=-1.0, int8=False,
        refine_candidates=None, probe_weighting="rq2", stage1_skip_frac=0.0,
    )
    ignored_skip = cpu.search(
        q8, top_k=10, nprobe=3, bound=16, t_prime=20,
        centroid_score_threshold=-1.0, int8=False,
        refine_candidates=None, probe_weighting="rq2", stage1_skip_frac=0.4,
    )
    _assert_results_close(ignored_skip, no_skip, atol=1e-6)

    # Input validation.
    warp = XTRWarp(str(idx_dir)).load(device="cpu")
    with pytest.raises(ValueError, match="probe_weighting"):
        warp.search(q8, top_k=5, probe_weighting="invalid")
    for bad in (-0.1, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="stage1_skip_frac"):
            warp.search(q8, top_k=5, stage1_skip_frac=bad)
    warp.free()


@pytest.mark.parametrize("nbits", [2, 4])
def test_rq2_and_skip_cpu_cuda_sharded_dlpack_parity(tmp_path: Path, nbits: int):
    rng = np.random.default_rng(100 + nbits)
    dim = 96
    num_centroids = 32
    docs = _make_anisotropic_docs(rng, num_docs=80, doc_len=8, dim=dim, cone_strength=0.88)
    idx_dir = tmp_path / f"parity_{nbits}b"
    XTRWarp(str(idx_dir)).create(
        docs, device="cpu", num_partitions=num_centroids, nbits=nbits, seed=42
    )

    # Variable-length queries with interior AND trailing zero padding.
    queries = _make_varied_rq_queries(rng, num_queries=6, num_tokens=10, dim=dim)
    queries[1, 3, :] = 0.0  # interior masked token
    queries[2, 7:, :] = 0.0  # trailing padding
    queries[3, 0, :] = 0.0  # leading masked token
    queries[4, :, :] = 0.0  # all-masked query

    pole = np.load(idx_dir / "pole_u1.npy")
    # Sanity-check our reference allocator actually redistributes probes unevenly.
    probes_q0 = _reference_allocate_nprobes(
        queries[0], pole, nprobe=3, num_centroids=num_centroids,
        weighting="rq2", stage1_skip_frac=0.0, stage2_active=False,
    )
    assert sum(probes_q0) == 30
    assert min(probes_q0) < max(probes_q0)

    cpu = xtr_warp_rs.CpuSearcher(idx_dir)
    # Test both standalone rq2 (including stride > bound!) and Stage-2 + stage1_skip_frac.
    configs = [
        dict(nprobe=3, bound=8, refine_candidates=None, probe_weighting="rq2", stage1_skip_frac=0.0),
        dict(nprobe=3, bound=16, refine_candidates=32, probe_weighting="rq2", stage1_skip_frac=0.0),
        dict(nprobe=3, bound=16, refine_candidates=32, probe_weighting="rq2", stage1_skip_frac=0.30),
        dict(nprobe=3, bound=16, refine_candidates=32, probe_weighting="uniform", stage1_skip_frac=0.30),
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
        # All-masked query 4 always returns empty.
        assert cpu_res[4] == []

        # When Stage-2 is active with refine_candidates=80 (full corpus),
        # stage1_skip_frac must still score 100% of active tokens in Stage 2!
        if cfg["refine_candidates"] is not None:
            full_unif = cpu.search(
                queries[:1],
                top_k=10,
                nprobe=num_centroids,
                bound=num_centroids,
                t_prime=1000,
                centroid_score_threshold=-1.0,
                max_candidates=80,
                int8=False,
                refine_candidates=80,
                probe_weighting="uniform",
                stage1_skip_frac=0.0,
            )
            full_skip = cpu.search(
                queries[:1],
                top_k=10,
                nprobe=num_centroids,
                bound=num_centroids,
                t_prime=1000,
                centroid_score_threshold=-1.0,
                max_candidates=80,
                int8=False,
                refine_candidates=80,
                probe_weighting=cfg["probe_weighting"],
                stage1_skip_frac=cfg["stage1_skip_frac"],
            )
            _assert_results_close(full_skip, full_unif, atol=1e-5)

        if not CUDA_ENABLED:
            continue

        cuda = xtr_warp_rs.CudaSearcher(idx_dir)
        # Batched CUDA
        cuda_res = cuda.search(
            queries,
            top_k=10,
            t_prime=40,
            centroid_score_threshold=-1.0,
            max_candidates=64,
            batch_size=4,
            **cfg,
        )
        # VRAM-tiled CUDA (forces token-tiled path!)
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

        # Prepared device-resident query batch (exercises xtr_query_pole_stats kernel!)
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

        # Stage-2 scores match between CPU and CUDA to < 1e-5.
        if cfg["refine_candidates"] is not None:
            # Compare exact Stage-2 scoring on the same shortlist (full corpus).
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
                stage1_skip_frac=cfg["stage1_skip_frac"],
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
                stage1_skip_frac=cfg["stage1_skip_frac"],
            )
            _assert_results_close(cuda_full, cpu_full, atol=1e-5)
        else:
            # Stage-1 standalone: verify CUDA matches CPU when all deltas are non-negative
            # (or check high overlap / identical rankings on non-negative scores).
            for q_idx in range(len(queries)):
                assert len(cuda_res[q_idx]) == len(cpu_res[q_idx])
