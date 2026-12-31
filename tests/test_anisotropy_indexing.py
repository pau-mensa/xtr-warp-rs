"""Tests for PR 4: Decoupled Angular Tangent K-Means and Polar-Core Document Pruning."""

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
    """Generate unit-norm documents whose exact corpus mean norm equals `alpha_target`.

    Each document pairs opposite tangent directions (+t, -t) with identical polar
    component `alpha_target` along e_0 so `||mu_D||_2 == alpha_target` exactly.
    """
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


def _make_tight_mlateon_like_corpus(
    rng: np.random.Generator,
    num_docs: int,
    doc_len: int,
    dim: int,
    polar_frac: float = 0.5,
) -> list[np.ndarray]:
    """Generate documents with a large polar core (alpha >= 0.990) plus content tokens."""
    pole = np.zeros(dim, dtype=np.float32)
    pole[0] = 1.0
    docs = []
    n_polar = int(round(doc_len * polar_frac))
    for _ in range(num_docs):
        noise = rng.standard_normal((doc_len, dim)).astype(np.float32)
        noise[:, 0] = 0.0
        noise = _normalize(noise)
        alphas = np.empty((doc_len, 1), dtype=np.float32)
        alphas[:n_polar, 0] = rng.uniform(0.990, 0.999, size=n_polar)
        alphas[n_polar:, 0] = rng.uniform(0.80, 0.96, size=doc_len - n_polar)
        radii = np.sqrt(np.maximum(0.0, 1.0 - alphas * alphas)).astype(np.float32)
        vecs = _normalize(alphas * pole + radii * noise)
        docs.append(vecs)
    return docs


def test_angular_kmeans_auto_gate_boundary_074_vs_076(tmp_path: Path):
    rng = np.random.default_rng(7)
    dim = 32

    # ||mu_D|| = 0.74 < 0.75 => auto mode must NOT activate.
    docs_below = _make_cone_corpus(rng, num_docs=40, doc_len=6, dim=dim, alpha_target=0.74)
    idx_below = tmp_path / "gate_074"
    XTRWarp(str(idx_below)).create(
        docs_below, device="cpu", num_partitions=8, nbits=4, seed=42, angular_kmeans="auto"
    )
    meta_below = json.loads((idx_below / "metadata.json").read_text())
    assert abs(meta_below["doc_mean_norm"] - 0.74) < 1e-3
    assert not meta_below.get("angular_kmeans", False)
    assert not (idx_below / "centroids_angular.npy").exists()

    # ||mu_D|| = 0.76 >= 0.75 => auto mode MUST activate.
    docs_above = _make_cone_corpus(rng, num_docs=40, doc_len=6, dim=dim, alpha_target=0.76)
    idx_above = tmp_path / "gate_076"
    XTRWarp(str(idx_above)).create(
        docs_above, device="cpu", num_partitions=8, nbits=4, seed=42, angular_kmeans="auto"
    )
    meta_above = json.loads((idx_above / "metadata.json").read_text())
    assert abs(meta_above["doc_mean_norm"] - 0.76) < 1e-3
    assert meta_above["angular_kmeans"] is True
    assert (idx_above / "centroids_angular.npy").is_file()

    # Original-space centroids remain unit-norm vectors in the cone (high e_0 component),
    # while angular centroids live on the unit tangent sphere (near-zero e_0 component).
    centroids = np.load(idx_above / "centroids.npy").astype(np.float32)
    ang_centroids = np.load(idx_above / "centroids_angular.npy").astype(np.float32)
    assert centroids.shape == (8, dim)
    assert ang_centroids.shape == (8, dim)
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-2)
    assert np.allclose(np.linalg.norm(ang_centroids, axis=1), 1.0, atol=1e-2)
    assert float(np.mean(centroids[:, 0])) > 0.70
    assert float(np.mean(np.abs(ang_centroids[:, 0]))) < 0.05

    # Explicit "always" activates even at 0.74; explicit "never" disables even at 0.76.
    idx_always = tmp_path / "always_074"
    XTRWarp(str(idx_always)).create(
        docs_below, device="cpu", num_partitions=8, nbits=4, seed=42, angular_kmeans="always"
    )
    assert json.loads((idx_always / "metadata.json").read_text())["angular_kmeans"] is True
    assert (idx_always / "centroids_angular.npy").is_file()

    idx_never = tmp_path / "never_076"
    XTRWarp(str(idx_never)).create(
        docs_above, device="cpu", num_partitions=8, nbits=4, seed=42, angular_kmeans="never"
    )
    assert not json.loads((idx_never / "metadata.json").read_text()).get("angular_kmeans", False)
    assert not (idx_never / "centroids_angular.npy").exists()


def test_polar_prune_tight_cone_and_zero_noop_on_wide_and_isotropic(tmp_path: Path):
    rng = np.random.default_rng(23)
    dim = 32

    # 1. Tight-cone mLateOn-like corpus: 12 tokens/doc, 6 polar-core (>= 0.990).
    #    c_max = round(12 * 0.25) = 3 => collapses 3 polar tokens into 1 medoid
    #    => keeps 10 tokens/doc (exact 2 dropped per doc).
    tight_docs = _make_tight_mlateon_like_corpus(
        rng, num_docs=30, doc_len=12, dim=dim, polar_frac=0.5
    )
    # Include a short doc (len 4) that MUST NOT be pruned.
    tight_docs.append(tight_docs[0][:4].copy())

    idx_tight = tmp_path / "tight_pruned"
    XTRWarp(str(idx_tight)).create(
        tight_docs,
        device="cpu",
        num_partitions=8,
        nbits=4,
        seed=42,
        polar_prune=True,
    )
    meta = json.loads((idx_tight / "metadata.json").read_text())
    assert meta["polar_prune"] == {
        "alpha_thresh": pytest.approx(0.988),
        "max_drop_frac": pytest.approx(0.25),
    }
    assert meta["num_passages"] == 31
    assert meta["num_embeddings"] == 30 * 10 + 4
    doclens = np.load(idx_tight / "doclens.0.npy")
    assert list(doclens) == [10] * 30 + [4]

    # 2. Wide-cone (answerai-like, alpha = 0.91 < 0.988) => exact 0% pruning!
    wide_docs = _make_cone_corpus(rng, num_docs=20, doc_len=12, dim=dim, alpha_target=0.91)
    idx_wide = tmp_path / "wide_noop"
    XTRWarp(str(idx_wide)).create(
        wide_docs, device="cpu", num_partitions=8, nbits=4, seed=42, polar_prune=True
    )
    meta_wide = json.loads((idx_wide / "metadata.json").read_text())
    assert meta_wide["num_embeddings"] == 20 * 12

    # 3. Isotropic corpus (||mu_D|| = 0.0) => exact 0% pruning!
    iso_docs = _make_cone_corpus(rng, num_docs=20, doc_len=12, dim=dim, alpha_target=0.0)
    idx_iso = tmp_path / "iso_noop"
    XTRWarp(str(idx_iso)).create(
        iso_docs, device="cpu", num_partitions=8, nbits=4, seed=42, polar_prune=True
    )
    meta_iso = json.loads((idx_iso / "metadata.json").read_text())
    assert meta_iso["num_embeddings"] == 20 * 12


def test_anisotropy_indexing_lifecycle_add_update_compact_and_cuda(tmp_path: Path):
    rng = np.random.default_rng(99)
    dim = 96
    devices = ["cpu", "cuda:0"] if CUDA_ENABLED else ["cpu"]

    for dev in devices:
        docs = _make_tight_mlateon_like_corpus(
            rng, num_docs=40, doc_len=12, dim=dim, polar_frac=0.5
        )
        idx_dir = tmp_path / f"lifecycle_{dev.replace(':', '_')}"
        warp = XTRWarp(str(idx_dir)).create(
            docs,
            device=dev,
            num_partitions=16,
            nbits=4,
            seed=42,
            angular_kmeans="auto",
            polar_prune=True,
        )
        meta = json.loads((idx_dir / "metadata.json").read_text())
        assert meta["angular_kmeans"] is True
        assert meta["num_embeddings"] == 40 * 10
        assert (idx_dir / "centroids_angular.npy").is_file()

        warp.load(device=dev)
        queries = np.stack([docs[i][:6] for i in range(4)], axis=0)
        res = warp.search(queries, top_k=5, nprobe=4, refine_candidates=16)
        assert all(len(r) == 5 for r in res)

        # Incremental add applies identical polar_prune settings automatically.
        extra = _make_tight_mlateon_like_corpus(
            rng, num_docs=5, doc_len=12, dim=dim, polar_frac=0.5
        )
        new_ids = warp.add(extra)
        assert len(new_ids) == 5
        meta_after_add = json.loads((idx_dir / "metadata.json").read_text())
        assert meta_after_add["num_passages"] == 45
        assert meta_after_add["num_embeddings"] == 45 * 10

        # Incremental update also applies identical polar_prune settings.
        warp.update([0, 1], extra[:2])
        meta_after_upd = json.loads((idx_dir / "metadata.json").read_text())
        assert meta_after_upd["num_embeddings"] == 45 * 10

        # Delete most passages and compact so unused centroids get pruned;
        # centroids_angular.npy must stay aligned with centroids.npy!
        warp.delete(list(range(5, 45)), compact_threshold=None)
        warp.compact()
        c = np.load(idx_dir / "centroids.npy")
        c_ang = np.load(idx_dir / "centroids_angular.npy")
        assert c.shape == c_ang.shape
        res_after = warp.search(queries, top_k=5, nprobe=4, refine_candidates=5)
        assert all(all(pid < 5 for pid, _ in row) for row in res_after)
        warp.free()


def test_anisotropy_indexing_option_validation(tmp_path: Path):
    rng = np.random.default_rng(5)
    docs = _make_cone_corpus(rng, num_docs=8, doc_len=6, dim=16, alpha_target=0.8)
    warp = XTRWarp(str(tmp_path / "val_idx"))
    with pytest.raises(ValueError, match="angular_kmeans"):
        warp.create(docs, device="cpu", num_partitions=4, angular_kmeans="invalid")
    with pytest.raises(ValueError, match="polar_alpha_thresh"):
        warp.create(docs, device="cpu", num_partitions=4, polar_alpha_thresh=1.5)
    with pytest.raises(ValueError, match="polar_max_drop_frac"):
        warp.create(docs, device="cpu", num_partitions=4, polar_max_drop_frac=1.0)
