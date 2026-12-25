"""Exact MaxSim reranking against uncompressed document embeddings."""

from __future__ import annotations

import numpy as np

from . import xtr_warp_rs
from .embedding_input import as_float_array
from .search import _device_name


def rerank_with_maxsim(
    *,
    queries_embeddings: np.ndarray,
    documents_embeddings: list[np.ndarray],
    candidates: list[list[tuple[int, float]]],
    top_k: int,
    device: str = "cpu",
    max_rerank: int | None = None,
    show_progress: bool = False,
) -> list[list[tuple[int, float]]]:
    """Rerank first-stage candidates using exact MaxSim on their embeddings."""
    queries = as_float_array(queries_embeddings)
    if queries.ndim == 2:
        queries = queries[None]
    if queries.ndim != 3:
        raise ValueError(f"Expected 2D or 3D query embeddings, got {queries.ndim}D")
    if len(candidates) != len(queries):
        raise ValueError("Expected one candidate list per query")

    name = _device_name(device)
    ordinal = None if name == "cpu" else int(name[5:])
    if ordinal is not None and not hasattr(xtr_warp_rs, "DenseScorer"):
        raise RuntimeError("This build does not include CUDA support")

    reranked = []
    for i, (query, items) in enumerate(zip(queries, candidates, strict=True)):
        if show_progress and i > 0 and i % 100 == 0:
            print(f"[rerank_with_maxsim] reranked {i}/{len(candidates)} queries")
        scores = []
        for pid, _ in items[:max_rerank]:
            doc = as_float_array(documents_embeddings[pid])
            if doc.ndim != 2 or doc.shape[1] != query.shape[1] or len(doc) == 0:
                raise ValueError(
                    "Expected a nonempty document matrix with the query dimension"
                )
            if ordinal is None:
                similarities = query @ doc.T
            else:
                similarities, _ = xtr_warp_rs.DenseScorer(doc, ordinal).score(query)
            scores.append((pid, float(similarities.max(axis=1).sum())))
        scores.sort(key=lambda result: (-result[1], result[0]))
        reranked.append(scores[:top_k])
    return reranked
