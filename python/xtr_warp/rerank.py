"""Exact MaxSim reranking against uncompressed document embeddings."""

from __future__ import annotations

import numpy as np

from . import xtr_warp_rs
from .embedding_input import as_float_array, is_cuda_dlpack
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
    name = _device_name(device)
    if name != "cpu":
        if not hasattr(xtr_warp_rs, "CudaReranker"):
            raise RuntimeError("This build does not include CUDA support")
        reranker = xtr_warp_rs.CudaReranker(int(name[5:]))
        queries = reranker.prepare_queries(_cuda_input(queries_embeddings))
        if len(candidates) != queries.shape[0]:
            raise ValueError("Expected one candidate list per query")
        reranked = []
        for i, items in enumerate(candidates):
            if show_progress and i > 0 and i % 100 == 0:
                print(f"[rerank_with_maxsim] reranked {i}/{len(candidates)} queries")
            pids = [pid for pid, _ in items[:max_rerank]]
            docs = [_cuda_input(documents_embeddings[pid]) for pid in pids]
            k = top_k if top_k >= 0 else max(0, len(pids) + top_k)
            reranked.append(reranker.rerank(queries, i, docs, pids, k))
        return reranked

    queries = as_float_array(queries_embeddings)
    if queries.ndim == 2:
        queries = queries[None]
    if queries.ndim != 3:
        raise ValueError(f"Expected 2D or 3D query embeddings, got {queries.ndim}D")
    if len(candidates) != len(queries):
        raise ValueError("Expected one candidate list per query")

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
            similarities = query @ doc.T
            scores.append((pid, float(similarities.max(axis=1).sum())))
        scores.sort(key=lambda result: (-result[1], result[0]))
        reranked.append(scores[:top_k])
    return reranked


def _cuda_input(values):
    return values if is_cuda_dlpack(values) else as_float_array(values)
