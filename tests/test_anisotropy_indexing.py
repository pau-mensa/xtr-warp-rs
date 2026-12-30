"""Tests for auto-gated Decoupled Angular Tangent K-Means and Anisotropy-Scaled Epsilon-Cover Pruning."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

from xtr_warp import XTRWarp

CUDA_ENABLED = os.environ.get("XTR_WARP_TEST_CUDA") == "1"


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return np.where(norms > 1e-12, x / np.maximum(norms, 1e-12), 0.0).astype(
        np.float32
    )


def _make_cone_corpus(
    rng: np.random.Generator,
    num_docs: int,
    doc_len: int,
    dim: int,
    alpha_target: float,
) -> list[np.ndarray]:
    """Generate unit-norm documents whose exact corpus mean norm equals `alpha_target`."""
    assert doc_len % 2 == 0
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    radius = float(np.sqrt(max(0.0, 1.0 - alpha_target * alpha_target)))
    docs = []
    for _ in range(num_docs):
        half = rng.standard_normal((doc_len // 2, dim)).astype(np.float32)
        half[:, 0] = 0.0
        half = _normalize(half)
        tangents = np.concatenate([half, -half], axis=0)
        vecs = _normalize(alpha_target * pole + radius * tangents)
        docs.append(vecs)
    return docs


def _make_redundant_cone_corpus(
    rng: np.random.Generator,
    num_docs: int,
    dim: int,
    alpha_cls: float = 0.985,
) -> list[np.ndarray]:
    """Generate tight-cone documents containing:
    - 4 distinct low-alpha content tokens
    - 1 distinct high-alpha [CLS]-like token pointing opposite the stopword tangent
    - 7 near-duplicate polar stopword tokens clustered tightly around one direction
    """
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    stop_dir = np.zeros(dim, dtype=np.float32)
    stop_dir[1] = 1.0
    cls_dir = np.zeros(dim, dtype=np.float32)
    cls_dir[1] = -1.0

    docs = []
    for _ in range(num_docs):
        rows = []
        # 4 orthogonal-ish content tokens at lower alpha (0.85..0.92)
        for c in range(4):
            t = np.zeros(dim, dtype=np.float32)
            t[2 + c] = 1.0
            a = float(rng.uniform(0.85, 0.92))
            r = float(np.sqrt(1.0 - a * a))
            rows.append(a * pole + r * t)
        # 1 distinct high-alpha [CLS]-like token
        r_cls = float(np.sqrt(1.0 - alpha_cls * alpha_cls))
        rows.append(alpha_cls * pole + r_cls * cls_dir)
        # 7 tight near-duplicate polar stopwords (pairwise cos >= 0.999)
        for k in range(7):
            a = 0.988 + 0.001 * k
            r = float(np.sqrt(1.0 - a * a))
            jitter = rng.standard_normal(dim).astype(np.float32) * 0.01
            jitter[0] = 0.0
            t = _normalize(stop_dir + jitter)
            rows.append(a * pole + r * t)
        docs.append(_normalize(np.stack(rows, axis=0)))
    return docs


def test_angular_kmeans_auto_gate_and_prune_beta_validation(tmp_path: Path):
    rng = np.random.default_rng(7)
    dim = 32

    # ||mu_D|| = 0.74 < 0.75 => auto-gate must NOT activate; prune_beta=0.0 keeps all tokens.
    docs_below = _make_cone_corpus(rng, num_docs=30, doc_len=12, dim=dim, alpha_target=0.74)
    idx_below = tmp_path / "gate_074"
    XTRWarp(str(idx_below)).create(
        docs_below, device="cpu", num_partitions=8, nbits=4, seed=42, prune_beta=0.0
    )
    meta_below = json.loads((idx_below / "metadata.json").read_text())
    assert abs(meta_below["doc_mean_norm"] - 0.74) < 1e-3
    assert not meta_below.get("angular_kmeans", False)
    assert meta_below.get("prune_beta", 0.0) == 0.0
    assert meta_below["num_embeddings"] == 30 * 12
    assert not (idx_below / "centroids_angular.npy").exists()

    # ||mu_D|| = 0.76 >= 0.75 => auto-gate MUST activate; centroids.npy stays unit-norm
    # in the cone, no centroids_angular.npy persisted.
    docs_above = _make_cone_corpus(rng, num_docs=30, doc_len=12, dim=dim, alpha_target=0.76)
    idx_above = tmp_path / "gate_076"
    XTRWarp(str(idx_above)).create(
        docs_above, device="cpu", num_partitions=8, nbits=4, seed=42
    )
    meta_above = json.loads((idx_above / "metadata.json").read_text())
    assert abs(meta_above["doc_mean_norm"] - 0.76) < 1e-3
    assert meta_above["angular_kmeans"] is True
    assert meta_above["num_embeddings"] == 30 * 12
    assert not (idx_above / "centroids_angular.npy").exists()

    centroids = np.load(idx_above / "centroids.npy").astype(np.float32)
    assert centroids.shape == (8, dim)
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-2)
    assert float(np.mean(centroids[:, 0])) > 0.70

    # Validation: reject booleans, negative, >= 1.0, NaN, inf.
    for bad in (True, False, -0.01, 1.0, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="prune_beta"):
            XTRWarp(str(tmp_path / "bad_beta")).create(
                docs_below[:4], device="cpu", num_partitions=4, nbits=4, prune_beta=bad
            )


def test_prune_beta_monotonicity_and_isotropic_scaling(tmp_path: Path):
    rng = np.random.default_rng(13)
    dim = 64

    # Build a corpus with varying intra-doc token similarities so higher prune_beta
    # strictly drops more tokens.
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    docs = []
    for _ in range(30):
        base = rng.standard_normal((4, dim)).astype(np.float32)
        base[:, 0] = 0.0
        base = _normalize(base)
        toks = []
        for b in base:
            for scale in (0.0, 0.15, 0.50, 1.20):
                noise = rng.standard_normal(dim).astype(np.float32)
                noise[0] = 0.0
                t = _normalize(b + scale * _normalize(noise))
                toks.append(_normalize(0.95 * pole + float(np.sqrt(1.0 - 0.95**2)) * t))
        docs.append(np.stack(toks, axis=0))

    counts = []
    for beta in (0.0, 0.04, 0.15, 0.45):
        idx_dir = tmp_path / f"mono_{str(beta).replace('.', '_')}"
        XTRWarp(str(idx_dir)).create(
            docs, device="cpu", num_partitions=8, nbits=4, seed=42, prune_beta=beta
        )
        meta = json.loads((idx_dir / "metadata.json").read_text())
        assert abs(meta.get("prune_beta", 0.0) - beta) < 1e-6
        counts.append(meta["num_embeddings"])
    assert counts[0] > counts[1] > counts[2] > counts[3] > 0

    # Isotropic corpus (||mu_D|| ~ 0.0) with exact duplicate tokens still prunes duplicates cleanly.
    iso_docs = []
    for _ in range(20):
        uniq = _normalize(rng.standard_normal((6, dim)).astype(np.float32))
        iso_docs.append(np.concatenate([uniq, uniq[:2]], axis=0))
    idx_iso = tmp_path / "iso_dedup"
    XTRWarp(str(idx_iso)).create(
        iso_docs, device="cpu", num_partitions=8, nbits=4, seed=42, prune_beta=0.06
    )
    meta_iso = json.loads((idx_iso / "metadata.json").read_text())
    assert not meta_iso.get("angular_kmeans", False)
    assert abs(meta_iso["prune_beta"] - 0.06) < 1e-6
    assert meta_iso["num_embeddings"] <= 20 * 6


def test_prune_beta_lifecycle_and_cuda(tmp_path: Path):
    rng = np.random.default_rng(99)
    dim = 96
    devices = ["cpu", "cuda:0"] if CUDA_ENABLED else ["cpu"]

    for dev in devices:
        # 40 redundant-cone docs (12 tokens -> 4 content + 1 distinct [CLS]-like + 1 stopword = 6 kept)
        # plus 1 short doc (len 2) that MUST NOT be pruned.
        docs = _make_redundant_cone_corpus(rng, num_docs=40, dim=dim)
        docs.append(docs[0][:2].copy())

        idx_dir = tmp_path / f"lifecycle_{dev.replace(':', '_')}"
        warp = XTRWarp(str(idx_dir)).create(
            docs,
            device=dev,
            num_partitions=16,
            nbits=2,
            seed=42,
            prune_beta=0.06,
        )
        meta = json.loads((idx_dir / "metadata.json").read_text())
        assert meta["angular_kmeans"] is True
        assert abs(meta["prune_beta"] - 0.06) < 1e-6
        assert meta["num_passages"] == 41
        # Every doc keeps its 4 content tokens + 1 distinct high-alpha [CLS] token + 1 stopword cover = 6.
        assert meta["num_embeddings"] == 40 * 6 + 2
        assert not (idx_dir / "centroids_angular.npy").exists()
        doclens = np.load(idx_dir / "doclens.0.npy")
        assert list(doclens) == [6] * 40 + [2]

        warp.load(device=dev)
        queries = np.stack([docs[i][:5] for i in range(4)], axis=0)
        res = warp.search(queries, top_k=5, nprobe=4, refine_candidates=16)
        assert all(len(r) == 5 for r in res)

        # Incremental add applies identical prune_beta automatically.
        extra = _make_redundant_cone_corpus(rng, num_docs=5, dim=dim)
        new_ids = warp.add(extra)
        assert len(new_ids) == 5
        meta_after_add = json.loads((idx_dir / "metadata.json").read_text())
        assert meta_after_add["num_passages"] == 46
        assert meta_after_add["num_embeddings"] == 45 * 6 + 2

        # Incremental update also applies identical prune_beta automatically.
        warp.update([0, 1], extra[:2])
        meta_after_upd = json.loads((idx_dir / "metadata.json").read_text())
        assert meta_after_upd["num_embeddings"] == 45 * 6 + 2

        # Delete most passages and compact so unused centroids get pruned.
        warp.delete(list(range(5, 46)), compact_threshold=None)
        warp.compact()
        res_after = warp.search(queries, top_k=5, nprobe=4, refine_candidates=5)
        assert all(all(pid < 5 for pid, _ in row) for row in res_after)
        warp.free()
