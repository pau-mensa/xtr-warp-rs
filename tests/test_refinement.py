"""Parity, edge-case, sharding, and lifecycle tests for Stage-2 packed refinement."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from xtr_warp import XTRWarp, xtr_warp_rs

I32_MAX = int(np.iinfo(np.int32).max)
OVER_I32 = I32_MAX + 1


def _cuda_available() -> bool:
    try:
        return (
            hasattr(xtr_warp_rs, "CudaSearcher") and xtr_warp_rs.cuda_device_count() > 0
        )
    except RuntimeError:
        return False


def _unit_docs(
    rng: np.random.Generator, count: int, tokens: int | list[int], dim: int
) -> list[np.ndarray]:
    lengths = [tokens] * count if isinstance(tokens, int) else tokens
    docs = []
    for length in lengths:
        if length == 0:
            docs.append(np.zeros((0, dim), dtype=np.float32))
            continue
        arr = rng.standard_normal((length, dim)).astype(np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        docs.append(arr)
    return docs


def _decode_packed_numpy(residuals: np.ndarray, nbits: int) -> np.ndarray:
    """Independent pure-NumPy decoder for bit-reversed packed residual bytes."""
    values_per_byte = 8 // nbits
    mask = (1 << nbits) - 1
    rev = np.array(
        [int(f"{code:0{nbits}b}"[::-1], 2) for code in range(1 << nbits)],
        dtype=np.int64,
    )
    rows, packed_dim = residuals.shape
    out = np.empty((rows, packed_dim, values_per_byte), dtype=np.int64)
    for slot in range(values_per_byte):
        shift = (values_per_byte - 1 - slot) * nbits
        out[:, :, slot] = rev[(residuals >> shift) & mask]
    return out.reshape(rows, packed_dim * values_per_byte)


def _reference_refine_scores(
    index_dir: Path,
    queries: np.ndarray,
    candidate_pids_per_query: list[list[int]],
) -> list[list[tuple[int, float]]]:
    """Independent FP32 unpacked reference matching Section 4.1 exactly."""
    meta = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    nbits = int(meta["nbits"])
    centroids = np.load(index_dir / "centroids.npy").astype(np.float32)
    weights = np.load(index_dir / "bucket_weights.npy").astype(np.float32)
    sizes = np.load(index_dir / "sizes.compacted.npy").astype(np.int64)
    pids = np.load(index_dir / "codes.compacted.npy").astype(np.int64)
    residuals = np.load(index_dir / "residuals.compacted.npy")

    # Decode packed bytes into exact FP32 vectors v_r = c_{a_r} + w_{z_{rh}}.
    decoded = _decode_packed_numpy(residuals, nbits)
    cell_ids = np.repeat(np.arange(len(sizes), dtype=np.int64), sizes)
    reconstructed = centroids[cell_ids] + weights[decoded]

    norms = np.linalg.norm(reconstructed, axis=1)
    inv_norms = np.where((norms < 1e-6) | ~np.isfinite(norms), 1.0, 1.0 / norms).astype(
        np.float32
    )

    # Auto-range [s_min, s_max] over valid positive inverse norms (exact for <=2048).
    valid = inv_norms[np.isfinite(inv_norms) & (inv_norms > 0.0)]
    if len(valid) == 0:
        s_min, s_step = np.float32(0.9), np.float32(0.2 / 255.0)
    else:
        valid_sorted = np.sort(valid)
        if len(valid_sorted) <= 2048:
            lo, hi = float(valid_sorted[0]), float(valid_sorted[-1])
        else:
            trim = len(valid_sorted) * 5 // 10_000
            lo, hi = float(valid_sorted[trim]), float(valid_sorted[-1 - trim])
        span = hi - lo
        s_min = np.float32(lo)
        s_step = np.float32(span / 255.0 if span > 1e-7 else 0.0)

    if s_step == 0.0:
        q_scales = np.zeros(len(inv_norms), dtype=np.uint8)
    else:
        q_scales = np.clip(np.round((inv_norms - s_min) / s_step), 0.0, 255.0).astype(
            np.uint8
        )
    scales = s_min + q_scales.astype(np.float32) * s_step

    doc_rows: dict[int, list[int]] = {}
    for row_idx, pid in enumerate(pids.tolist()):
        if pid >= 0:
            doc_rows.setdefault(pid, []).append(row_idx)

    out: list[list[tuple[int, float]]] = []
    for q_idx, cand_pids in enumerate(candidate_pids_per_query):
        q = queries[q_idx]
        active = np.any(q != 0.0, axis=1)
        q_active = q[active]
        scored: list[tuple[int, float]] = []
        if len(q_active) > 0:
            for pid in cand_pids:
                rows = doc_rows.get(pid)
                if not rows:
                    continue
                vecs = reconstructed[rows]
                row_scales = scales[rows]
                dots = (q_active @ vecs.T) * row_scales[None, :]
                score = float(np.sum(np.max(dots, axis=1)))
                if np.isfinite(score):
                    scored.append((pid, score))
        scored.sort(key=lambda item: (-item[1], item[0]))
        out.append(scored)
    return out


@pytest.mark.parametrize("dim", [16, 96, 128])
def test_stage2_numerical_parity_against_fp32_reference(tmp_path, dim):
    """CPU, CUDA (batch + tiled), and hybrid sharded Stage-2 match FP32 ref < 1e-5."""
    nbits = 4
    rng = np.random.default_rng(140 + dim)
    docs = _unit_docs(rng, 40, tokens=6, dim=dim)
    index_dir = tmp_path / f"idx_{nbits}b_d{dim}"

    idx = XTRWarp(str(index_dir))
    idx.create(docs, device="cpu", num_partitions=8, nbits=nbits, seed=42)

    # Mix padded trailing tokens and interior zero-norm masked tokens.
    queries = np.zeros((4, 10, dim), dtype=np.float32)
    for q in range(4):
        n_tok = 3 + q * 2
        toks = rng.standard_normal((n_tok, dim)).astype(np.float32)
        toks /= np.linalg.norm(toks, axis=1, keepdims=True)
        queries[q, :n_tok] = toks
    queries[1, 1] = 0.0  # interior masked token must contribute exact 0.0

    # Use nprobe=8 so Stage-1 visits every centroid and gives all 40 docs as candidates.
    search_kwargs = dict(
        top_k=10,
        nprobe=8,
        bound=8,
        t_prime=1,
        centroid_score_threshold=-10.0,
        refine_candidates=40,
    )
    all_pids = [list(range(40)) for _ in range(len(queries))]
    ref = [row[:10] for row in _reference_refine_scores(index_dir, queries, all_pids)]

    # CPU (owned & mmap)
    for mmap in (False, True):
        idx.load(device="cpu", mmap=mmap)
        try:
            cpu_res = idx.search(queries, **search_kwargs)
        finally:
            idx.free()
        for q_idx in range(len(queries)):
            assert [p for p, _ in cpu_res[q_idx]] == [p for p, _ in ref[q_idx]]
            for (_, actual), (_, expected) in zip(
                cpu_res[q_idx], ref[q_idx], strict=True
            ):
                assert abs(actual - expected) < 1e-5

    if _cuda_available():
        # CUDA fast batch path
        idx.load(device="cuda:0")
        try:
            cuda_res = idx.search(queries, **search_kwargs)
            # Also verify refine_candidates=0 disables refinement and matches None.
            sparse_none = idx.search(
                queries,
                top_k=10,
                nprobe=4,
                refine_candidates=None,
            )
            sparse_zero = idx.search(
                queries,
                top_k=10,
                nprobe=4,
                refine_candidates=0,
            )
            assert sparse_none == sparse_zero
        finally:
            idx.free()
        for q_idx in range(len(queries)):
            assert [p for p, _ in cuda_res[q_idx]] == [p for p, _ in ref[q_idx]]
            for (_, actual), (_, expected) in zip(
                cuda_res[q_idx], ref[q_idx], strict=True
            ):
                assert abs(actual - expected) < 1e-5

        # CUDA hybrid CPU+GPU sharded path (documents split across GPU and CPU shards!)
        idx.load(device={"cuda:0": 0.5, "cpu": 0.5}, mmap=True)
        try:
            sharded_res = idx.search(queries, **search_kwargs)
        finally:
            idx.free()
        for q_idx in range(len(queries)):
            assert [p for p, _ in sharded_res[q_idx]] == [p for p, _ in ref[q_idx]]
            for (_, actual), (_, expected) in zip(
                sharded_res[q_idx], ref[q_idx], strict=True
            ):
                assert abs(actual - expected) < 1e-5


def test_stage2_edge_cases_negative_dots_zero_norms_ties_and_empty_docs(tmp_path):
    """Negative dot products, zero norms, empty docs, ties, and top_k > refine_candidates."""
    index_dir = tmp_path / "edge"
    index_dir.mkdir()
    dim = 16
    nbits = 4
    packed_dim = dim // 2
    centroids = np.zeros((4, dim), dtype=np.float32)
    # Centroid 0: zero vector -> zero norm guard -> scale = 1.0
    # Centroid 1: +e0
    centroids[1, 0] = 1.0
    # Centroid 2: -e0 (produces negative dot products with +e0 query)
    centroids[2, 0] = -1.0
    # Centroid 3: +e1
    centroids[3, 1] = 1.0

    # Rows:
    # cell 0 (size 1): pid 10 (zero-norm vector)
    # cell 1 (size 2): pid 5 and pid 2 (identical vectors -> tie breaks by ascending PID: 2 before 5)
    # cell 2 (size 1): pid 7 (negative dot product with +e0 query)
    # cell 3 (size 1): pid 8 (orthogonal to +e0 query, +1 with +e1)
    # Note: pid 9 has 0 rows (empty doc) and sparse high pids are also tested below.
    sizes = np.array([1, 2, 1, 1], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    pids = np.array([10, 5, 2, 7, 8], dtype=np.int32)
    residuals = np.zeros((len(pids), packed_dim), dtype=np.uint8)
    weights = np.zeros(16, dtype=np.float32)
    cutoffs = np.linspace(-0.5, 0.5, 15, dtype=np.float32)

    np.save(index_dir / "centroids.npy", centroids)
    np.save(index_dir / "bucket_weights.npy", weights)
    np.save(index_dir / "bucket_cutoffs.npy", cutoffs)
    np.save(index_dir / "avg_residual.npy", np.zeros(dim, dtype=np.float32))
    np.save(index_dir / "cluster_threshold.npy", np.array(0.5, dtype=np.float32))
    np.save(index_dir / "codes.compacted.npy", pids)
    np.save(index_dir / "residuals.compacted.npy", residuals)
    np.save(index_dir / "sizes.compacted.npy", sizes)
    np.save(index_dir / "offsets.compacted.npy", offsets)
    np.save(index_dir / "pole_u1.npy", np.zeros(dim, dtype=np.float32))
    (index_dir / "metadata.json").write_text(
        json.dumps(
            {
                "num_chunks": 0,
                "nbits": nbits,
                "num_partitions": 4,
                "num_embeddings": len(pids),
                "avg_doclen": 1.0,
                "num_passages": 6,
                "next_passage_id": 11,
                "num_centroids": 4,
                "dim": dim,
                "created_at": "",
            }
        ),
        encoding="utf-8",
    )

    # Query 0: +e0 (scores: pid 2 = +1.0, pid 5 = +1.0, pid 8 = 0.0, pid 10 = 0.0, pid 7 = -1.0)
    # Query 1: all zeros (0 active tokens -> must return empty result)
    queries = np.zeros((2, 3, dim), dtype=np.float32)
    queries[0, 0, 0] = 1.0

    devices: list[str | dict[str, float]] = ["cpu"]
    if _cuda_available():
        devices.extend(["cuda:0", {"cuda:0": 0.5, "cpu": 0.5}])

    for device in devices:
        idx = XTRWarp(str(index_dir))
        idx.load(device=device)
        try:
            with pytest.raises(ValueError, match="nonnegative"):
                idx.search(queries, top_k=5, refine_candidates=-1)

            # top_k=5 > refine_candidates=2 must clamp refine_depth >= 5 and return all 5 docs.
            res = idx.search(
                queries,
                top_k=5,
                nprobe=4,
                bound=4,
                t_prime=1,
                centroid_score_threshold=-10.0,
                refine_candidates=2,
            )
            assert [p for p, _ in res[0]] == [2, 5, 8, 10, 7]
            scores = [s for _, s in res[0]]
            assert scores == pytest.approx([1.0, 1.0, 0.0, 0.0, -1.0], abs=1e-5)
            assert res[1] == []
        finally:
            idx.free()


def test_stage2_multi_tile_sort_tiled_workspace_tombstones_subsets_and_mutations(
    tmp_path,
):
    """Test >256 candidates (multi-tile GPU sort), tombstones, subsets, mutations, and tiled VRAM."""
    rng = np.random.default_rng(2026)
    dim = 32
    docs = _unit_docs(rng, 320, tokens=3, dim=dim)
    index_dir = tmp_path / "large_lifecycle"

    idx = XTRWarp(str(index_dir))
    idx.create(docs, device="cpu", num_partitions=16, nbits=4, seed=42)

    query = _unit_docs(rng, 2, tokens=5, dim=dim)
    q_arr = np.stack(query, axis=0)

    # 1. Multi-tile Stage-2 sort (>256 candidates: refine_candidates=300) + tombstones + subsets.
    deleted = [0, 1, 2, 3, 4, 5]
    idx.delete(deleted, compact_threshold=None)
    subset = list(range(0, 150))

    idx.load(device="cpu")
    try:
        cpu_all = idx.search(
            q_arr,
            top_k=15,
            nprobe=16,
            bound=16,
            t_prime=1,
            centroid_score_threshold=-10.0,
            refine_candidates=300,
        )
        cpu_sub = idx.search(
            q_arr,
            top_k=10,
            nprobe=16,
            bound=16,
            t_prime=1,
            centroid_score_threshold=-10.0,
            subset=subset,
            refine_candidates=len(subset),
        )
    finally:
        idx.free()

    for row in cpu_all:
        assert len(row) == 15
        assert all(pid not in deleted for pid, _ in row)
    for row in cpu_sub:
        assert len(row) == 10
        assert all(pid in subset and pid not in deleted for pid, _ in row)

    if _cuda_available():
        idx.load(device="cuda:0")
        try:
            cuda_all = idx.search(
                q_arr,
                top_k=15,
                nprobe=16,
                bound=16,
                t_prime=1,
                centroid_score_threshold=-10.0,
                refine_candidates=300,
            )
            cuda_sub = idx.search(
                q_arr,
                top_k=10,
                nprobe=16,
                bound=16,
                t_prime=1,
                centroid_score_threshold=-10.0,
                subset=subset,
                refine_candidates=len(subset),
            )
            # Tiny workspace forces tiled Stage-2 path (`refine_query_tiled`) and must match!
            cuda_tiled = idx.search(
                q_arr,
                top_k=15,
                nprobe=16,
                bound=16,
                t_prime=1,
                centroid_score_threshold=-10.0,
                refine_candidates=300,
                cuda_workspace_bytes=256 * 1024,
            )
        finally:
            idx.free()

        for q_idx in range(len(q_arr)):
            assert [p for p, _ in cuda_all[q_idx]] == [p for p, _ in cpu_all[q_idx]]
            assert [p for p, _ in cuda_tiled[q_idx]] == [p for p, _ in cpu_all[q_idx]]
            assert [p for p, _ in cuda_sub[q_idx]] == [p for p, _ in cpu_sub[q_idx]]
            for (_, a), (_, b) in zip(cuda_all[q_idx], cpu_all[q_idx], strict=True):
                assert abs(a - b) < 1e-5
            for (_, a), (_, b) in zip(cuda_tiled[q_idx], cpu_all[q_idx], strict=True):
                assert abs(a - b) < 1e-5

    # 2. Mutations invalidate & rebuild PostingMap cleanly on reload.
    device = "cuda:0" if _cuda_available() else "cpu"
    idx.load(device=device)
    try:
        # Warm PostingMap before mutation.
        _ = idx.search(q_arr[:1], top_k=5, nprobe=8, refine_candidates=32)
        # Add a document identical to query 0 -> must become top-1 after reload!
        new_ids = idx.add([q_arr[0]], reload=True)
        res_after_add = idx.search(
            q_arr[:1],
            top_k=5,
            nprobe=16,
            bound=16,
            t_prime=1,
            centroid_score_threshold=-10.0,
            refine_candidates=64,
        )
        assert res_after_add[0][0][0] == new_ids[0]

        # Compact and verify search still returns exact top-1.
        idx.compact(reload=True)
        res_after_compact = idx.search(
            q_arr[:1],
            top_k=5,
            nprobe=16,
            bound=16,
            t_prime=1,
            centroid_score_threshold=-10.0,
            refine_candidates=64,
        )
        assert res_after_compact[0][0][0] == new_ids[0]
    finally:
        idx.free()


def test_stage2_i32_max_pid_and_overflow_rejection(tmp_path):
    """Sparse external PID at i32::MAX refines cleanly; > i32::MAX is rejected."""
    rng = np.random.default_rng(77)
    dim = 16
    index_dir = tmp_path / "sparse_refine"
    idx = XTRWarp(str(index_dir))
    idx.create(
        _unit_docs(rng, 6, tokens=3, dim=dim),
        device="cpu",
        num_partitions=4,
        nbits=4,
        seed=42,
    )
    meta_path = index_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["next_passage_id"] = I32_MAX
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    query = np.zeros((4, dim), dtype=np.float32)
    query[:, 0] = 1.0
    opposite = np.zeros((3, dim), dtype=np.float32)
    opposite[:, 0] = -1.0

    # Adding 2 docs would allocate i32::MAX + 1 -> must fail cleanly.
    with pytest.raises(RuntimeError, match="nonnegative i32"):
        idx.add([query, opposite], reload=False)

    # Adding 1 doc allocates exact i32::MAX -> succeeds and refines cleanly.
    added = idx.add([query], reload=False)
    assert added == [I32_MAX]
    assert np.load(index_dir / "codes.compacted.npy").dtype == np.int32

    devices: list[str | dict[str, float]] = ["cpu"]
    if _cuda_available():
        devices.extend(["cuda:0", {"cuda:0": 0.5, "cpu": 0.5}])

    for device in devices:
        idx.load(device=device)
        try:
            res = idx.search(
                query[None, :, :],
                top_k=7,
                nprobe=4,
                bound=4,
                t_prime=1,
                centroid_score_threshold=-10.0,
                refine_candidates=7,
            )
            assert res[0][0][0] == I32_MAX
        finally:
            idx.free()
