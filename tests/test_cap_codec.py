"""Tests for Spherical-Cap CapCodec (nbits in {1, 2}), 1-bit packing, and unified LUTs."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from xtr_warp import XTRWarp, xtr_warp_rs

RUN_CUDA = (
    os.environ.get("XTR_WARP_TEST_CUDA") == "1"
    and hasattr(xtr_warp_rs, "cuda_device_count")
    and xtr_warp_rs.cuda_device_count() > 0
)


def _make_corpus(
    rng: np.random.Generator,
    num_docs: int,
    dim: int,
    *,
    anisotropic: bool,
) -> tuple[list[np.ndarray], np.ndarray]:
    pole = rng.standard_normal(dim).astype(np.float32)
    pole /= np.linalg.norm(pole)

    docs = []
    for i in range(num_docs):
        length = int(rng.integers(5, 14))
        noise = rng.standard_normal((length, dim)).astype(np.float32)
        if anisotropic:
            noise /= np.linalg.norm(noise, axis=1, keepdims=True) + 1e-8
            vecs = 0.92 * pole[None, :] + 0.39 * noise
        else:
            vecs = noise
            # Ensure both positive and negative projections onto any pole.
            if i % 2 == 1:
                vecs = -vecs
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-8
        docs.append(vecs.astype(np.float32))

    queries = rng.standard_normal((6, 8, dim)).astype(np.float32)
    if anisotropic:
        queries /= np.linalg.norm(queries, axis=2, keepdims=True) + 1e-8
        queries = 0.90 * pole[None, None, :] + 0.43 * queries
    queries /= np.linalg.norm(queries, axis=2, keepdims=True) + 1e-8
    # Add zero-padded trailing tokens to verify mask handling.
    queries[:, 5:, :] = 0.0
    return docs, queries.astype(np.float32)


def _householder_matrix_apply(pole: np.ndarray, x: np.ndarray) -> np.ndarray:
    p64 = pole.astype(np.float64)
    norm = float(np.linalg.norm(p64))
    if norm <= 1e-12:
        return x.astype(np.float32, copy=True)
    p64 /= norm
    v = p64.copy()
    if v[0] <= 0.0:
        v[0] -= 1.0
        sign = 1.0
    else:
        v[0] += 1.0
        sign = -1.0
    w = (v / np.linalg.norm(v)).astype(np.float32)
    return (sign * (x - 2.0 * (x @ w)[:, None] * w[None, :])).astype(np.float32)


def _unpack_buckets(packed_row: np.ndarray, nbits: int) -> np.ndarray:
    vpb = 8 // nbits
    mask = (1 << nbits) - 1
    out = np.empty(packed_row.size * vpb, dtype=np.int64)
    idx = 0
    for byte in packed_row:
        b = int(byte)
        for sh in range(vpb - 1, -1, -1):
            code = (b >> (sh * nbits)) & mask
            if nbits == 2:
                code = ((code & 1) << 1) | ((code >> 1) & 1)
            elif nbits == 4:
                code = int(f"{code:04b}"[::-1], 2)
            out[idx] = code
            idx += 1
    return out


def _reference_stage2_scores(
    index_dir: Path,
    queries: np.ndarray,
    candidate_pids: list[int],
) -> tuple[dict[tuple[int, int], float], float]:
    """Independent FP32 unpacked reconstruction reference for CapCodec."""
    meta = json.loads((index_dir / "metadata.json").read_text(encoding="utf-8"))
    nbits = meta["nbits"]
    centroids = np.load(index_dir / "centroids.npy").astype(np.float32)
    weights = np.load(index_dir / "bucket_weights.npy").astype(np.float32)
    pids = np.load(index_dir / "codes.compacted.npy")
    residuals = np.load(index_dir / "residuals.compacted.npy")
    offsets = np.load(index_dir / "offsets.compacted.npy")
    cap = meta["cap_codec"]
    pole = np.load(index_dir / "pole_u1.npy").astype(np.float32)
    c_tilde = _householder_matrix_apply(pole, centroids)
    cap_scales = np.load(index_dir / "cap_scales.compacted.npy")
    a_span = cap["alpha_max"] - cap["alpha_min"]
    a_step = a_span / 255.0 if a_span > 1e-7 else 0.0
    s_span = cap["scale_max"] - cap["scale_min"]
    s_step = s_span / 255.0 if s_span > 1e-7 else 0.0

    doc_recons: dict[int, np.ndarray] = {}
    norms = []
    for pid in set(candidate_pids):
        rows = np.where(pids == pid)[0]
        if rows.size == 0:
            continue
        vecs = []
        for r in rows:
            cell = int(np.searchsorted(offsets[1:], r, side="right"))
            buckets = _unpack_buckets(residuals[r], nbits)
            res_hat = weights[buckets]
            a_j = cap["alpha_min"] + float(cap_scales[r, 0]) * a_step
            s_j = cap["scale_min"] + float(cap_scales[r, 1]) * s_step
            v_t = c_tilde[cell] + res_hat
            v_t[0] = a_j
            v_t[1:] *= s_j
            v_hat = _householder_matrix_apply(pole, v_t[None, :])[0]
            norms.append(float(np.linalg.norm(v_hat)))
            vecs.append(v_hat)
        doc_recons[pid] = np.stack(vecs, axis=0)

    scores: dict[tuple[int, int], float] = {}
    for qi in range(queries.shape[0]):
        q = queries[qi]
        active = np.any(q != 0.0, axis=1)
        q_act = q[active]
        for pid, mat in doc_recons.items():
            scores[(qi, pid)] = float((q_act @ mat.T).max(axis=1).sum())
    return scores, float(np.mean(norms)) if norms else 1.0


def test_codec_selection_fp32_parity_memory_and_validation(tmp_path: Path):
    rng = np.random.default_rng(107)

    # 1. nbits=1, anisotropic, D=128 -> CapCodec (16 B/tok residuals + 2 B/tok cap_scales)
    docs1, queries1 = _make_corpus(rng, num_docs=48, dim=128, anisotropic=True)
    d1 = tmp_path / "cap_1b_aniso"
    idx1 = XTRWarp(str(d1)).create(
        docs1, device="cpu", nbits=1, num_partitions=8, seed=42
    )
    m1 = json.loads((d1 / "metadata.json").read_text())
    assert m1["nbits"] == 1
    assert m1["cap_codec"] is not None
    assert (d1 / "cap_scales.compacted.npy").exists()
    mem1 = idx1.estimate_index_memory()
    assert mem1["residuals"] == m1["num_embeddings"] * 16
    assert mem1["cap_scales"] == m1["num_embeddings"] * 2

    ref1, mean_norm1 = _reference_stage2_scores(d1, queries1, list(range(len(docs1))))
    assert abs(mean_norm1 - 1.0) < 0.02

    # 2. nbits=2, isotropic, D=96 -> CapCodec (24 B/tok residuals + 2 B/tok cap_scales)
    docs2, queries2 = _make_corpus(rng, num_docs=48, dim=96, anisotropic=False)
    d2 = tmp_path / "cap_2b_iso"
    idx2 = XTRWarp(str(d2)).create(
        docs2, device="cpu", nbits=2, num_partitions=8, seed=42
    )
    m2 = json.loads((d2 / "metadata.json").read_text())
    assert m2["nbits"] == 2
    assert m2["cap_codec"] is not None
    # Signed alpha_u8 must preserve negative projections on isotropic data.
    assert m2["cap_codec"]["alpha_min"] < 0.0 < m2["cap_codec"]["alpha_max"]
    mem2 = idx2.estimate_index_memory()
    assert mem2["residuals"] == m2["num_embeddings"] * 24
    assert mem2["cap_scales"] == m2["num_embeddings"] * 2

    ref2, mean_norm2 = _reference_stage2_scores(d2, queries2, list(range(len(docs2))))
    assert abs(mean_norm2 - 1.0) < 0.02

    for idx_dir, queries, ref_scores in (
        (d1, queries1, ref1),
        (d2, queries2, ref2),
    ):
        cpu = xtr_warp_rs.CpuSearcher(str(idx_dir), mmap=False)
        res_cpu = cpu.search(
            queries,
            top_k=8,
            nprobe=8,
            bound=8,
            t_prime=10,
            centroid_score_threshold=-10.0,
            max_candidates=48,
            num_threads=2,
            int8=False,
            refine_candidates=48,
            probe_weighting="rq2",
        )
        for qi, row in enumerate(res_cpu):
            assert len(row) == 8
            for pid, sc in row:
                assert abs(sc - ref_scores[(qi, pid)]) < 1e-4

        if RUN_CUDA:
            gpu = xtr_warp_rs.CudaSearcher(str(idx_dir), 0)
            res_gpu = gpu.search(
                queries,
                top_k=8,
                nprobe=8,
                bound=8,
                t_prime=10,
                centroid_score_threshold=-10.0,
                max_candidates=48,
                batch_size=4,
                refine_candidates=48,
                probe_weighting="rq2",
            )
            for qi, row in enumerate(res_gpu):
                assert len(row) == 8
                for pid, sc in row:
                    assert abs(sc - ref_scores[(qi, pid)]) < 1e-4

    # 3. nbits=4 -> Standard codec (no cap_scales)
    d4 = tmp_path / "std_4b"
    XTRWarp(str(d4)).create(docs1[:16], device="cpu", nbits=4, num_partitions=4, seed=1)
    m4 = json.loads((d4 / "metadata.json").read_text())
    assert m4.get("cap_codec") is None
    assert not (d4 / "cap_scales.compacted.npy").exists()

    # Invalid nbits raises ValueError
    with pytest.raises(ValueError, match="nbits"):
        XTRWarp(str(tmp_path / "bad_b")).create(docs1[:8], device="cpu", nbits=3)


def test_cap_codec_lifecycle_and_hybrid_sharding(tmp_path: Path):
    rng = np.random.default_rng(321)
    docs, queries = _make_corpus(rng, num_docs=45, dim=128, anisotropic=True)
    initial = docs[:30]
    added = docs[30:40]
    updated = docs[40:45]

    idx_dir = tmp_path / "lifecycle_cap_1b"
    device = "cuda:0" if RUN_CUDA else "cpu"
    idx = XTRWarp(str(idx_dir)).create(
        initial,
        device=device,
        nbits=1,
        num_partitions=8,
        seed=5,
    )
    idx.load(device=device)

    # Incremental add, update, tombstone delete, and compact
    new_ids = idx.add(added, reload=True, min_outliers=10_000)
    assert new_ids == list(range(30, 40))

    idx.update([0, 1, 2, 3, 4], updated, reload=True)

    idx.delete([5, 6, 7], compact_threshold=None)
    res_pre = idx.search(queries, top_k=6, nprobe=8, refine_candidates=24)
    for row in res_pre:
        assert all(pid not in {5, 6, 7} for pid, _ in row)

    idx.compact(reload=True)
    meta = json.loads((idx_dir / "metadata.json").read_text())
    assert meta["num_passages"] == 37
    assert meta["cap_codec"] is not None
    assert (idx_dir / "cap_scales.compacted.npy").exists()

    # Ragged variable-length queries + subset filtering
    ragged = [queries[0, :3], queries[1, :5]]
    subset = [0, 1, 2, 30, 31, 32]
    res_sub = idx.search(ragged, top_k=4, nprobe=8, refine_candidates=10, subset=subset)
    assert len(res_sub) == 2
    for row in res_sub:
        assert len(row) == 4
        assert all(pid in subset for pid, _ in row)

    # Post-compact Stage-2 matches independent FP32 reference
    ref_scores, _ = _reference_stage2_scores(
        idx_dir, queries, [p for p in range(40) if p not in {5, 6, 7}]
    )
    res_post = idx.search(
        queries,
        top_k=6,
        nprobe=8,
        bound=8,
        t_prime=10,
        centroid_score_threshold=-10.0,
        max_candidates=40,
        refine_candidates=40,
    )
    for qi, row in enumerate(res_post):
        for pid, sc in row:
            assert abs(sc - ref_scores[(qi, pid)]) < 1e-4

    # Hybrid CPU + GPU sharding with Stage-2 refinement on CapCodec
    if RUN_CUDA:
        sharded = XTRWarp(str(idx_dir)).load(device={"cuda:0": 0.5, "cpu": 0.5})
        res_sharded = sharded.search(
            queries,
            top_k=6,
            nprobe=8,
            bound=8,
            t_prime=10,
            centroid_score_threshold=-10.0,
            max_candidates=40,
            refine_candidates=40,
        )
        for a, b in zip(res_post, res_sharded):
            assert [x[0] for x in a] == [x[0] for x in b]
            for (_, sa), (_, sb) in zip(a, b):
                assert abs(sa - sb) < 1e-4
