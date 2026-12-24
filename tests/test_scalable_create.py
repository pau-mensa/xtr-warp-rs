"""Regression tests for memory-bounded, resumable index creation."""

from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import torch
from xtr_warp import XTRWarp
from xtr_warp import kmeans as kmeans_module

if TYPE_CHECKING:
    from pathlib import Path


def _write_embeddings(
    path: Path, documents: list[torch.Tensor], batch_size: int
) -> None:
    path.mkdir()
    for chunk, start in enumerate(range(0, len(documents), batch_size)):
        batch = documents[start : start + batch_size]
        np.save(path / f"embeddings_{chunk}.npy", torch.cat(batch).numpy())
        np.save(
            path / f"embeddings_{chunk}.doclens.npy",
            np.asarray([len(document) for document in batch], dtype=np.int32),
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mark_interrupted_build(index_path: Path) -> None:
    """Simulate a checkpoint left behind before the final complete marker."""
    state_path = index_path / "build_state.json"
    state = json.loads(state_path.read_text())
    state["stage"] = "encoding"
    state_path.write_text(json.dumps(state), encoding="utf-8")


def test_kmeans_sample_memory_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Python sampler must honor its byte cap before allocating."""
    documents = [torch.randn(50, 8) for _ in range(10)]
    observed: dict[str, int] = {}

    def fake_kmeans(data: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        observed["tokens"] = len(data)
        return data[: kwargs["k"]].clone()

    monkeypatch.setattr(kmeans_module, "_compute_centroids_chunked", fake_kmeans)
    centroids, dim = kmeans_module.compute_kmeans(
        documents,
        device="cpu",
        kmeans_niters=1,
        max_points_per_centroid=256,
        seed=42,
        n_samples_kmeans=10,
        num_partitions_override=2,
        kmeans_sample_max_bytes=200 * 8 * 4,
    )

    assert observed["tokens"] <= 200
    assert centroids.shape == (2, 8)
    assert dim == 8


@pytest.mark.parametrize("damage", ["missing", "truncated", "doclens"])
def test_disk_create_resumes_completed_chunk_prefix(
    tmp_path: Path, damage: str
) -> None:
    """A retry preserves only the verified contiguous prefix."""
    torch.manual_seed(7)
    documents = [
        torch.nn.functional.normalize(torch.randn(9 + idx % 4, 128), dim=-1)
        for idx in range(11)
    ]
    # The first document encoded on resume exceeds the compression batch
    # and codec sample limits. It still belongs to one indexing chunk.
    documents[6] = torch.nn.functional.normalize(torch.randn(16_384, 128), dim=-1)
    embeddings_path = tmp_path / "embeddings"
    _write_embeddings(embeddings_path, documents, batch_size=4)

    index_path = tmp_path / "index"
    index = XTRWarp(str(index_path))
    create_kwargs = {
        "embeddings_source": embeddings_path,
        "device": "cpu",
        "kmeans_niters": 2,
        "n_samples_kmeans": 8,
        "num_partitions": 4,
        "indexing_chunk_size": 3,
        "compression_batch_size": 13,
        "codec_sample_max_tokens": 40,
        "show_progress": False,
    }
    index.create(**create_kwargs)

    prefix_files = [
        index_path / name
        for chunk in range(2)
        for name in (
            f"{chunk}.codes.npy",
            f"{chunk}.residuals.npy",
            f"doclens.{chunk}.npy",
            f"{chunk}.passage_ids.npy",
            f"{chunk}.metadata.json",
        )
    ]
    prefix_hashes = {path: _sha256(path) for path in prefix_files}
    postings_hashes = {
        path: _sha256(path) for path in index_path.glob("*.compacted.npy")
    }

    if damage == "missing":
        (index_path / "2.residuals.npy").unlink()
    elif damage == "truncated":
        with (index_path / "2.residuals.npy").open("r+b") as residuals:
            residuals.truncate(160)
    elif damage == "doclens":
        path = index_path / "doclens.2.npy"
        doclens = np.load(path)
        doclens[0] -= 1
        np.save(path, doclens)

    # A complete marker can survive after the first invalid checkpoint.
    # Replay rewrites that chunk too because it lies beyond the prefix.
    next_chunk = index_path / "3.metadata.json"
    os.utime(next_chunk, (1, 1))

    _mark_interrupted_build(index_path)
    index.create(**create_kwargs, resume=True)

    assert next_chunk.stat().st_mtime > 1
    assert all(_sha256(path) == digest for path, digest in prefix_hashes.items())
    assert all(_sha256(path) == digest for path, digest in postings_hashes.items())
    assert np.load(index_path / "codes.compacted.npy").shape == (
        sum(map(len, documents)),
    )
    assert np.load(index_path / "residuals.compacted.npy").shape == (
        sum(map(len, documents)),
        64,
    )
    metadata = json.loads((index_path / "metadata.json").read_text())
    assert metadata["num_partitions"] == 4
    assert metadata["num_centroids"] == 4
    assert (
        json.loads((index_path / "build_state.json").read_text())["stage"] == "complete"
    )


def test_resume_rejects_changed_memory_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A retry with incompatible chunk boundaries must fail clearly."""
    documents = [torch.randn(8, 128) for _ in range(6)]
    embeddings_path = tmp_path / "embeddings"
    _write_embeddings(embeddings_path, documents, batch_size=3)
    index = XTRWarp(str(tmp_path / "index"))
    kwargs = {
        "embeddings_source": embeddings_path,
        "device": "cpu",
        "kmeans_niters": 1,
        "n_samples_kmeans": 4,
        "num_partitions": 2,
        "indexing_chunk_size": 3,
        "show_progress": False,
    }
    index.create(**kwargs)

    with pytest.raises(ValueError, match="finished building"):
        index.create(**kwargs, resume=True)

    _mark_interrupted_build(tmp_path / "index")
    changed_kwargs = {**kwargs, "indexing_chunk_size": 2}
    with pytest.raises(ValueError, match="Resume configuration differs"):
        index.create(**changed_kwargs, resume=True)

    changed_kwargs = {**kwargs, "kmeans_niters": 2}
    with pytest.raises(ValueError, match="Resume configuration differs"):
        index.create(**changed_kwargs, resume=True)

    with monkeypatch.context() as environment:
        was_native = os.environ.get("XTR_WARP_NATIVE_ASSIGNMENT") == "1"
        environment.setenv("XTR_WARP_NATIVE_ASSIGNMENT", "0" if was_native else "1")
        with pytest.raises(RuntimeError, match="resume centroid assignment backend changed"):
            index.create(**kwargs, resume=True)

    # Without a complete saved codec, existing chunk markers cannot be
    # trusted even if every chunk file is present.
    codec = tmp_path / "index" / "bucket_cutoffs.npy"
    codec.unlink()
    first = tmp_path / "index" / "0.metadata.json"
    os.utime(first, (1, 1))
    index.create(**kwargs, resume=True)
    assert first.stat().st_mtime > 1
    assert codec.is_file()


def test_single_file_source_signature_includes_embedding_and_sidecar(
    tmp_path: Path,
) -> None:
    """A resumable single-file source must not fingerprint as an empty input."""
    documents = [torch.randn(3, 128), torch.randn(4, 128)]
    embeddings_path = tmp_path / "embeddings_0.npy"
    np.save(embeddings_path, torch.cat(documents).numpy())
    np.save(
        embeddings_path.with_suffix(".doclens.npy"),
        np.asarray([len(document) for document in documents], dtype=np.int64),
    )

    signature = XTRWarp._disk_source_signature(embeddings_path)  # noqa: SLF001

    assert signature["file_count"] == 2
    assert signature["total_bytes"] == sum(
        path.stat().st_size
        for path in (embeddings_path, embeddings_path.with_suffix(".doclens.npy"))
    )


@pytest.mark.parametrize("nbits", [2, 4])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_native_encoding_matches_saved_torch_postings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nbits: int, device: str
) -> None:
    if device == "cuda" and (
        not torch.cuda.is_available() or os.environ.get("XTR_WARP_NATIVE_CUDA") != "1"
    ):
        pytest.skip("requires the native CUDA adapter and XTR_WARP_NATIVE_CUDA=1")
    generator = torch.Generator().manual_seed(727)
    docs = [torch.randn(7 + idx, 128, generator=generator) for idx in range(10)]
    new_docs = [torch.randn(14, 128, generator=generator)]
    options = {
        "embeddings_source": docs,
        "device": device,
        "seed": 11,
        "use_triton_kmeans": False,
        "num_partitions": 4,
        "kmeans_niters": 2,
        "indexing_chunk_size": 6,
        "compression_batch_size": 15,
        "show_progress": False,
        "nbits": nbits,
    }
    legacy = tmp_path / "legacy"
    native = tmp_path / "native"
    for path in (legacy, native):
        if path == legacy:
            monkeypatch.delenv("XTR_WARP_NATIVE_ENCODER", raising=False)
            monkeypatch.delenv("XTR_WARP_NATIVE_CODEC_STATS", raising=False)
            monkeypatch.delenv("XTR_WARP_NATIVE_ASSIGNMENT", raising=False)
        else:
            monkeypatch.setenv("XTR_WARP_NATIVE_ENCODER", "1")
            monkeypatch.setenv("XTR_WARP_NATIVE_CODEC_STATS", "1")
            monkeypatch.setenv("XTR_WARP_NATIVE_ASSIGNMENT", "1")
        index = XTRWarp(str(path))
        index.create(**options)
        index.add(new_docs, show_progress=False, reload=False)
        index.delete([0], compact_threshold=None).compact(show_progress=False, reload=False)

    for path in legacy.glob("*.npy"):
        if path.name != "cluster_threshold.npy":
            np.testing.assert_array_equal(np.load(path), np.load(native / path.name))
    np.testing.assert_allclose(
        np.load(legacy / "cluster_threshold.npy"),
        np.load(native / "cluster_threshold.npy"),
        rtol=1e-6,
    )
