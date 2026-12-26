"""NumPy and DLPack inputs at the public API boundary."""

from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Iterator

import numpy as np

from . import xtr_warp_rs


def is_cuda_dlpack(values) -> bool:
    """Identify a CUDA DLPack producer without consuming its capsule."""
    return (
        not isinstance(values, np.ndarray)
        and hasattr(values, "__dlpack_device__")
        and values.__dlpack_device__()[0] == 2
    )


def as_float_array(values) -> np.ndarray:
    """Read an array or a DLPack producer as contiguous FP32."""
    if not isinstance(values, np.ndarray) and hasattr(values, "__dlpack_device__"):
        device = values.__dlpack_device__()[0]
        if device == 2 and hasattr(xtr_warp_rs, "copy_cuda_array"):
            return xtr_warp_rs.copy_cuda_array(values)
        if device != 1:
            if hasattr(values, "get"):
                values = values.get()
            elif hasattr(values, "to"):
                values = values.to("cpu")
        if not isinstance(values, np.ndarray):
            values = np.from_dlpack(values)
    return np.ascontiguousarray(values, dtype=np.float32)


def _token_matrix(values) -> np.ndarray:
    matrix = as_float_array(values)
    if matrix.ndim == 3 and matrix.shape[0] == 1:
        matrix = matrix[0]
    if matrix.ndim != 2:
        raise ValueError("Expected a [tokens, dim] embedding matrix")
    return matrix


def query_batch(values, dim: int) -> np.ndarray:
    """Make a padded, token-major query batch."""
    if isinstance(values, (list, tuple)):
        matrices = [_token_matrix(item) for item in values]
        if any(matrix.shape[1] != dim for matrix in matrices):
            raise ValueError("Query dimension does not match the index")
        padded = np.zeros(
            (len(matrices), max((len(item) for item in matrices), default=0), dim),
            dtype=np.float32,
        )
        for target, matrix in zip(padded, matrices, strict=True):
            target[: len(matrix)] = matrix
        return padded
    queries = as_float_array(values)
    if queries.ndim == 2:
        queries = queries[None]
    if queries.ndim != 3 or queries.shape[-1] != dim:
        raise ValueError(
            "Expected [tokens, dim] or [batch, tokens, dim] for this index"
        )
    return queries


@contextmanager
def embedding_path(values, chunk_size: int = 256) -> Iterator[Path | None]:
    """Stage in-memory documents in bounded NPY chunks for the native reader."""
    if isinstance(values, (str, os.PathLike)):
        yield Path(values)
        return
    if chunk_size <= 0:
        raise ValueError("indexing_chunk_size must be positive")
    if not isinstance(values, (list, tuple)):
        if len(values.shape) == 2:
            values = [values]
        elif len(values.shape) != 3:
            raise ValueError("Expected documents with shape [batch, tokens, dim]")
    if len(values) == 0:
        yield None
        return
    with TemporaryDirectory(prefix="xtr-warp-embeddings-") as directory:
        root = Path(directory)
        for start in range(0, len(values), chunk_size):
            docs = [
                _token_matrix(values[i])
                for i in range(start, min(start + chunk_size, len(values)))
            ]
            shard = f"{start:020d}"
            np.save(
                root / f"{shard}.npy", np.concatenate(docs, axis=0), allow_pickle=False
            )
            np.save(
                root / f"{shard}.doclens.npy",
                np.array([len(doc) for doc in docs], dtype=np.int64),
                allow_pickle=False,
            )
        yield root
