"""Tests for auto-gated Decoupled Angular Tangent K-Means and Polar-Core Document Pruning."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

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


def test_angular_kmeans_auto_gate_and_polar_prune_noop(tmp_path: Path):
    rng = np.random.default_rng(7)
    dim = 32

    # ||mu_D|| = 0.74 < 0.75 => auto-gate must NOT activate; polar_prune is a 0% no-op.
    docs_below = _make_cone_corpus(rng, num_docs=30, doc_len=12, dim=dim, alpha_target=0.74)
    idx_below = tmp_path / "gate_074"
    XTRWarp(str(idx_below)).create(
        docs_below, device="cpu", num_partitions=8, nbits=4, seed=42, polar_prune=True
    )
    meta_below = json.loads((idx_below / "metadata.json").read_text())
    assert abs(meta_below["doc_mean_norm"] - 0.74) < 1e-3
    assert not meta_below.get("angular_kmeans", False)
    assert meta_below["polar_prune"] is True
    assert meta_below["num_embeddings"] == 30 * 12
    assert not (idx_below / "centroids_angular.npy").exists()

    # ||mu_D|| = 0.76 >= 0.75 => auto-gate MUST activate; centroids.npy stays unit-norm
    # in the cone, no centroids_angular.npy persisted, and wide-cone polar_prune is still 0%.
    docs_above = _make_cone_corpus(rng, num_docs=30, doc_len=12, dim=dim, alpha_target=0.76)
    idx_above = tmp_path / "gate_076"
    XTRWarp(str(idx_above)).create(
        docs_above, device="cpu", num_partitions=8, nbits=4, seed=42, polar_prune=True
    )
    meta_above = json.loads((idx_above / "metadata.json").read_text())
    assert abs(meta_above["doc_mean_norm"] - 0.76) < 1e-3
    assert meta_above["angular_kmeans"] is True
    assert meta_above["polar_prune"] is True
    assert meta_above["num_embeddings"] == 30 * 12
    assert not (idx_above / "centroids_angular.npy").exists()

    centroids = np.load(idx_above / "centroids.npy").astype(np.float32)
    assert centroids.shape == (8, dim)
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-2)
    assert float(np.mean(centroids[:, 0])) > 0.70

    # Isotropic corpus (||mu_D|| = 0.0) => exact 0% pruning!
    iso_docs = _make_cone_corpus(rng, num_docs=20, doc_len=12, dim=dim, alpha_target=0.0)
    idx_iso = tmp_path / "iso_noop"
    XTRWarp(str(idx_iso)).create(
        iso_docs, device="cpu", num_partitions=8, nbits=4, seed=42, polar_prune=True
    )
    meta_iso = json.loads((idx_iso / "metadata.json").read_text())
    assert not meta_iso.get("angular_kmeans", False)
    assert meta_iso["num_embeddings"] == 20 * 12


def test_polar_prune_tight_cone_lifecycle_and_cuda(tmp_path: Path):
    rng = np.random.default_rng(99)
    dim = 96
    devices = ["cpu", "cuda:0"] if CUDA_ENABLED else ["cpu"]

    for dev in devices:
        # 40 tight-cone docs (12 tokens, 6 polar-core >= 0.990 -> keeps 10 tokens/doc)
        # plus 1 short doc (len 4) that MUST NOT be pruned.
        docs = _make_tight_mlateon_like_corpus(
            rng, num_docs=40, doc_len=12, dim=dim, polar_frac=0.5
        )
        docs.append(docs[0][:4].copy())

        idx_dir = tmp_path / f"lifecycle_{dev.replace(':', '_')}"
        warp = XTRWarp(str(idx_dir)).create(
            docs,
            device=dev,
            num_partitions=16,
            nbits=4,
            seed=42,
            polar_prune=True,
        )
        meta = json.loads((idx_dir / "metadata.json").read_text())
        assert meta["angular_kmeans"] is True
        assert meta["polar_prune"] is True
        assert meta["num_passages"] == 41
        assert meta["num_embeddings"] == 40 * 10 + 4
        assert not (idx_dir / "centroids_angular.npy").exists()
        doclens = np.load(idx_dir / "doclens.0.npy")
        assert list(doclens) == [10] * 40 + [4]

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
        assert meta_after_add["num_passages"] == 46
        assert meta_after_add["num_embeddings"] == 45 * 10 + 4

        # Incremental update also applies identical polar_prune settings.
        warp.update([0, 1], extra[:2])
        meta_after_upd = json.loads((idx_dir / "metadata.json").read_text())
        assert meta_after_upd["num_embeddings"] == 45 * 10 + 4

        # Delete most passages and compact so unused centroids get pruned.
        warp.delete(list(range(5, 46)), compact_threshold=None)
        warp.compact()
        res_after = warp.search(queries, top_k=5, nprobe=4, refine_candidates=5)
        assert all(all(pid < 5 for pid, _ in row) for row in res_after)
        warp.free()
