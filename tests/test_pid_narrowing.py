"""Integration tests for safe 32-bit compacted PID narrowing and i64 promotion."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from xtr_warp import XTRWarp, xtr_warp_rs

I32_MAX = np.iinfo(np.int32).max
OVER_I32 = int(I32_MAX) + 1


def _cuda_available() -> bool:
    try:
        return (
            hasattr(xtr_warp_rs, "CudaSearcher") and xtr_warp_rs.cuda_device_count() > 0
        )
    except RuntimeError:
        return False


def _unit_docs(
    rng: np.random.Generator, count: int, tokens: int = 4, dim: int = 16
) -> list[np.ndarray]:
    docs = []
    for _ in range(count):
        arr = rng.standard_normal((tokens, dim)).astype(np.float32)
        arr /= np.linalg.norm(arr, axis=1, keepdims=True)
        docs.append(arr)
    return docs


def _write_synthetic_snapshot(
    root: Path,
    pids: np.ndarray,
    *,
    num_centroids: int = 4,
    dim: int = 8,
    nbits: int = 4,
) -> tuple[np.ndarray, np.ndarray]:
    """Write a minimal valid compacted index snapshot with explicit PIDs."""
    root.mkdir(parents=True, exist_ok=True)
    rows = len(pids)
    packed_dim = dim // (8 // nbits)
    centroids = np.zeros((num_centroids, dim), dtype=np.float32)
    for c in range(num_centroids):
        centroids[c, c % dim] = 1.0
    sizes = np.zeros(num_centroids, dtype=np.int64)
    for i in range(rows):
        sizes[i % num_centroids] += 1
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    residuals = np.zeros((rows, packed_dim), dtype=np.uint8)
    weights = np.linspace(-0.2, 0.2, 1 << nbits, dtype=np.float32)
    cutoffs = np.linspace(-0.15, 0.15, (1 << nbits) - 1, dtype=np.float32)

    np.save(root / "centroids.npy", centroids)
    np.save(root / "bucket_weights.npy", weights)
    np.save(root / "bucket_cutoffs.npy", cutoffs)
    np.save(root / "avg_residual.npy", np.zeros(dim, dtype=np.float32))
    np.save(root / "cluster_threshold.npy", np.array(0.5, dtype=np.float32))
    np.save(root / "codes.compacted.npy", pids)
    np.save(root / "residuals.compacted.npy", residuals)
    np.save(root / "sizes.compacted.npy", sizes)
    np.save(root / "offsets.compacted.npy", offsets)

    distinct = sorted({int(p) for p in pids if int(p) >= 0})
    next_pid = (distinct[-1] + 1) if distinct else 0
    metadata = {
        "num_chunks": 0,
        "nbits": nbits,
        "num_partitions": num_centroids,
        "num_embeddings": rows,
        "avg_doclen": float(rows) / max(1, len(distinct)),
        "num_passages": len(distinct),
        "next_passage_id": next_pid,
        "num_centroids": num_centroids,
        "dim": dim,
        "created_at": "",
    }
    (root / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    return centroids, sizes


def test_create_add_update_delete_compact_emit_i32_and_save_4n_bytes(tmp_path):
    rng = np.random.default_rng(7)
    docs = _unit_docs(rng, 24, tokens=4, dim=16)
    index_dir = tmp_path / "idx"

    idx = XTRWarp(str(index_dir))
    idx.create(docs, device="cpu", num_partitions=8, nbits=4, seed=42)

    pids = np.load(index_dir / "codes.compacted.npy")
    assert pids.dtype == np.int32
    mem = idx.estimate_index_memory()
    assert mem["pids"] == len(pids) * 4

    # Add and update keep int32 when all PIDs fit in 0..=i32::MAX.
    idx.load(device="cpu", mmap=True)
    added_ids = idx.add(_unit_docs(rng, 4, tokens=3, dim=16), reload=True)
    assert len(added_ids) == 4
    pids_after_add = np.load(index_dir / "codes.compacted.npy")
    assert pids_after_add.dtype == np.int32
    assert idx.estimate_index_memory()["pids"] == len(pids_after_add) * 4

    idx.update([0, added_ids[0]], _unit_docs(rng, 2, tokens=2, dim=16), reload=True)
    pids_after_update = np.load(index_dir / "codes.compacted.npy")
    assert pids_after_update.dtype == np.int32

    # Delete + compact preserves int32, and compacting to zero rows emits empty int32.
    idx.delete(list(range(10)), compact_threshold=None)
    idx.compact(reload=True)
    assert np.load(index_dir / "codes.compacted.npy").dtype == np.int32

    remaining = sorted(set(np.load(index_dir / "codes.compacted.npy").tolist()))
    idx.delete(remaining, compact_threshold=None)
    idx.compact(reload=False)
    empty_pids = np.load(index_dir / "codes.compacted.npy")
    assert empty_pids.dtype == np.int32
    assert empty_pids.shape == (0,)
    assert idx.estimate_index_memory()["pids"] == 0


def test_add_promotes_i32_snapshot_to_i64_when_next_passage_id_crosses_i32_max(
    tmp_path,
):
    rng = np.random.default_rng(11)
    index_dir = tmp_path / "promote"
    docs = _unit_docs(rng, 8, tokens=3, dim=16)

    idx = XTRWarp(str(index_dir))
    idx.create(docs, device="cpu", num_partitions=4, nbits=4, seed=42)
    assert np.load(index_dir / "codes.compacted.npy").dtype == np.int32

    # Advance next_passage_id to i32::MAX so the first added doc gets i32::MAX
    # (still fits in i32) and the second gets i32::MAX + 1 (promotes to i64).
    meta_path = index_dir / "metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["next_passage_id"] = int(I32_MAX)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Add 1 doc -> PID == i32::MAX -> stays int32.
    ids_boundary = idx.add(_unit_docs(rng, 1, tokens=2, dim=16), reload=False)
    assert ids_boundary == [int(I32_MAX)]
    pids = np.load(index_dir / "codes.compacted.npy")
    assert pids.dtype == np.int32
    assert int(I32_MAX) in pids

    # Add 1 more doc -> PID == i32::MAX + 1 -> promotes cleanly to int64.
    ids_over = idx.add(_unit_docs(rng, 1, tokens=2, dim=16), reload=False)
    assert ids_over == [OVER_I32]
    pids_wide = np.load(index_dir / "codes.compacted.npy")
    assert pids_wide.dtype == np.int64
    assert int(I32_MAX) in pids_wide
    assert OVER_I32 in pids_wide
    assert idx.estimate_index_memory()["pids"] == len(pids_wide) * 8

    # Reload and search on CPU (owned + mmap), and on CUDA + sharded if available.
    query = _unit_docs(rng, 1, tokens=4, dim=16)[0][None, :, :]
    for mmap in (False, True):
        idx.free()
        idx.load(device="cpu", mmap=mmap)
        res = idx.search(query, top_k=10, nprobe=4, centroid_score_threshold=-10.0)
        returned_pids = {pid for pid, _ in res[0]}
        assert int(I32_MAX) in returned_pids
        assert OVER_I32 in returned_pids

    if _cuda_available():
        for device in ("cuda:0", {"cuda:0": 0.5, "cpu": 0.5}):
            idx.free()
            idx.load(device=device, mmap=True)
            res = idx.search(query, top_k=10, nprobe=4, centroid_score_threshold=-10.0)
            returned_pids = {pid for pid, _ in res[0]}
            assert int(I32_MAX) in returned_pids
            assert OVER_I32 in returned_pids

    # Deleting OVER_I32 and compacting narrows codes.compacted.npy back to int32.
    idx.free()
    idx.delete([OVER_I32], compact_threshold=None)
    idx.compact(reload=False)
    pids_narrowed = np.load(index_dir / "codes.compacted.npy")
    assert pids_narrowed.dtype == np.int32
    assert int(I32_MAX) in pids_narrowed
    assert OVER_I32 not in pids_narrowed


@pytest.mark.parametrize(
    ("pids", "expected_dtype"),
    [
        (np.array([0, 7, I32_MAX, I32_MAX], dtype=np.int32), np.int32),
        (np.array([0, 7, OVER_I32, OVER_I32], dtype=np.int64), np.int64),
    ],
)
def test_sparse_boundary_pids_search_across_cpu_cuda_and_sharded(
    tmp_path, pids, expected_dtype
):
    index_dir = tmp_path / f"sparse_{expected_dtype.__name__}"
    centroids, _ = _write_synthetic_snapshot(index_dir, pids)
    assert np.load(index_dir / "codes.compacted.npy").dtype == expected_dtype

    query = centroids[:2][None, :, :]
    expected_set = {int(p) for p in pids}

    devices: list[str | dict[str, float]] = ["cpu"]
    if _cuda_available():
        devices.extend(["cuda:0", {"cuda:0": 0.5, "cpu": 0.5}])

    for device in devices:
        for mmap in (False, True):
            if device == "cuda:0" and not mmap:
                continue
            idx = XTRWarp(str(index_dir))
            idx.load(device=device, mmap=mmap)
            try:
                res = idx.search(
                    query,
                    top_k=4,
                    nprobe=4,
                    t_prime=1,
                    centroid_score_threshold=-10.0,
                )
                assert {pid for pid, _ in res[0]} == expected_set
            finally:
                idx.free()
