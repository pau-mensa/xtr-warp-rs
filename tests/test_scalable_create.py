"""Regression tests for bounded and resumable public index creation."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from xtr_warp import XTRWarp, xtr_warp_rs


def _write_embeddings(path, documents, batch_size):
    path.mkdir()
    for chunk, start in enumerate(range(0, len(documents), batch_size)):
        batch = documents[start : start + batch_size]
        np.save(path / f"embeddings_{chunk}.npy", np.concatenate(batch))
        np.save(
            path / f"embeddings_{chunk}.doclens.npy",
            np.asarray([len(document) for document in batch], dtype=np.int32),
        )


def _hashes(path):
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in path.glob("*.npy")
    }


def _cuda_available():
    try:
        return xtr_warp_rs.cuda_device_count() > 0
    except RuntimeError:
        return False


@pytest.mark.parametrize("single_file", [False, True])
def test_create_preserves_embeddings_in_output_directory(tmp_path, single_file):
    """Reject overlapping paths before clearing any input files."""
    directory = tmp_path / "input"
    _write_embeddings(directory, [np.ones((4, 8), dtype=np.float32)], 1)
    original = _hashes(directory)
    source = directory / "embeddings_0.npy" if single_file else directory
    with pytest.raises(ValueError, match="outside the output index directory"):
        XTRWarp(directory).create(source, "cpu")
    assert _hashes(directory) == original
    assert not (directory / "build_state.json").exists()


def test_kmeans_sample_memory_cap(tmp_path):
    generator = np.random.default_rng(42)
    documents = generator.standard_normal((10, 50, 8), dtype=np.float32)
    index_path = tmp_path / "capped"
    index = XTRWarp(index_path)
    options = dict(device="cpu", kmeans_niters=1, n_samples_kmeans=10, num_partitions=2)
    index.create(documents, kmeans_sample_max_bytes=200 * 8 * 4, **options)
    assert np.load(index_path / "centroids.npy").shape == (2, 8)
    with pytest.raises(RuntimeError, match="alone exceeds kmeans_sample_max_bytes"):
        XTRWarp(tmp_path / "invalid").create(
            documents, kmeans_sample_max_bytes=49 * 8 * 4, **options
        )


def test_resume_preserves_published_postings_and_writes_metadata(tmp_path, monkeypatch):
    generator = np.random.default_rng(7)
    documents = [
        generator.standard_normal((length, 128), dtype=np.float32)
        for length in (9, 10, 11, 12, 9, 10, 16384, 11, 12, 9, 10)
    ]
    source = tmp_path / "embeddings"
    _write_embeddings(source, documents, batch_size=4)
    path = tmp_path / "index"
    index = XTRWarp(path)
    options = dict(
        device="cpu",
        kmeans_niters=2,
        n_samples_kmeans=8,
        num_partitions=4,
        indexing_chunk_size=3,
        compression_batch_size=13,
        codec_sample_max_tokens=40,
        metadata=[{"document": i} for i in range(len(documents))],
    )

    def fail_metadata(*_args, **_kwargs):
        raise OSError("interrupted during metadata write")

    with monkeypatch.context() as patch:
        patch.setattr("xtr_warp.search.MetadataStore.create", fail_metadata)
        with pytest.raises(OSError, match="interrupted"):
            index.create(source, **options)
    hashes = _hashes(path)

    with pytest.raises(ValueError, match="Resume configuration differs"):
        index.create(source, resume=True, **(options | {"compression_batch_size": 14}))
    with pytest.raises(ValueError, match="Resume configuration differs"):
        index.create(source, resume=True, **(options | {"kmeans_niters": 3}))

    index.create(source, resume=True, **options).load("cpu")
    assert _hashes(path) == hashes
    assert index.filter("document >= 0") == list(range(len(documents)))
    assert np.load(path / "residuals.compacted.npy").shape == (
        sum(map(len, documents)),
        64,
    )
    assert json.loads((path / "build_state.json").read_text())["stage"] == "complete"
    index.free()
    with pytest.raises(ValueError, match="finished building"):
        index.create(source, resume=True, **options)


def test_single_file_source_signature_includes_embedding_and_sidecar(tmp_path):
    embeddings_path = tmp_path / "embeddings_0.npy"
    np.save(embeddings_path, np.zeros((7, 128), dtype=np.float32))
    sidecar = embeddings_path.with_suffix(".doclens.npy")
    np.save(sidecar, np.asarray([3, 4], dtype=np.int64))
    signature = XTRWarp._disk_source_signature(embeddings_path)
    assert signature["file_count"] == 2
    assert signature["total_bytes"] == sum(
        path.stat().st_size for path in (embeddings_path, sidecar)
    )


@pytest.mark.parametrize("nbits", [2, 4])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_encoder_matches_frozen_codec_across_chunk_sizes(tmp_path, nbits, device):
    if device == "cuda" and not _cuda_available():
        pytest.skip("requires a CUDA device")
    generator = np.random.default_rng(727)
    docs = [
        generator.standard_normal((7 + idx, 128), dtype=np.float32) for idx in range(10)
    ]
    new_docs = [generator.standard_normal((14, 128), dtype=np.float32)]
    source = tmp_path / "embeddings"
    _write_embeddings(source, docs, batch_size=3)
    codec = tmp_path / "codec"
    XTRWarp(codec).create(
        source, "cpu", seed=11, num_partitions=4, kmeans_niters=2, nbits=nbits
    )
    reference = tmp_path / "reference"
    candidate = tmp_path / "candidate"
    for path, target in ((reference, "cpu"), (candidate, device)):
        xtr_warp_rs.build_from_codec(
            source, codec, path, device=target, compression_batch_size=15
        )
        index = XTRWarp(path, device=target)
        index.add(new_docs, max_growth_rate=0, show_progress=False, reload=False)
        index.delete([0], compact_threshold=None).compact(
            show_progress=False, reload=False
        )
    for name in ("codes", "sizes", "offsets", "residuals"):
        np.testing.assert_array_equal(
            np.load(reference / f"{name}.compacted.npy"),
            np.load(candidate / f"{name}.compacted.npy"),
        )
    np.testing.assert_allclose(
        np.load(reference / "cluster_threshold.npy"),
        np.load(candidate / "cluster_threshold.npy"),
        rtol=1e-6,
    )
