"""Heuristics for choosing search hyperparameters from index density and
query characteristics.

Numbers are empirically tuned across BEIR datasets — each is paired with a
comment that explains its role. These are *not* user-tunable today; if a
caller wants to override, they pass explicit values to
:meth:`xtr_warp.search.XTRWarp.search`.
"""

from __future__ import annotations

import math


def _clamp(v: float, low: int, high: int) -> int:
    return max(low, min(int(v), high))


def optimize(
    metadata: dict | None,
    top_k: int,
    num_query_tokens: int,
) -> tuple[int, int, float, int, int] | None:
    """Suggest ``(bound, nprobe, centroid_score_threshold, max_candidates, t_prime)``.

    All derived Stage-1 parameters (``bound``, ``max_candidates``, ``t_prime``)
    are anchored to the corpus/query heuristic ``base_nprobe`` rather than any
    caller ``nprobe`` override. Use :func:`resolve` to apply explicit overrides
    without distorting floor semantics.

    Returns ``None`` when *metadata* is missing — the caller is expected to
    raise.
    """
    if metadata is None:
        return None

    num_embeddings = metadata["num_embeddings"]
    # Centroid expansion grows the codebook after creation; num_centroids
    # tracks the live size while num_partitions is the size at creation.
    num_partitions = metadata.get("num_centroids", metadata["num_partitions"])
    avg_doclen = metadata["avg_doclen"]

    density = num_embeddings / max(1, num_partitions)

    if top_k <= 20:
        base_probe = 2
    elif top_k <= 100:
        base_probe = 4
    else:
        base_probe = 6

    density_boost = int(
        math.log10(max(1.0, density))
    )  # 0 for sparse, +1 per order of magnitude
    base_nprobe = _clamp(base_probe + density_boost, 2, min(32, num_partitions))

    # very large partition counts (e.g. 65k) tend to need more probing to keep
    # NDCG stable on long-query datasets
    if num_partitions >= 65536 and num_query_tokens >= 48:
        base_nprobe = max(base_nprobe, 12)

    # bound controls how many centroids we score before pruning
    bound = max(base_nprobe * 8, int(0.05 * num_partitions))

    centroid_score_threshold = 0.5
    if density > 1000 or top_k >= 50:
        centroid_score_threshold -= 0.05
    if density > 2500 or top_k >= 200:
        centroid_score_threshold -= 0.05

    # allow more candidates on dense corpora and multi-token queries
    est_candidates = density * max(1, base_nprobe) * max(1, num_query_tokens)
    max_candidates = int(est_candidates)
    max_candidates = max(max_candidates, top_k * 50)
    max_candidates = min(max_candidates, num_embeddings) // 2

    # t_prime controls the missing-token floor rank (m_i). Scale with corpus
    # density, base_nprobe, and query length, while keeping the lower bound
    # corpus- and query-length-aware so smaller corpora and short non-expanded
    # queries (e.g. 7-21 tokens) are not forced up to 5,000.
    t_prime = int(density * max(1, base_nprobe) * max(1, num_query_tokens // 2))

    # long-doc, low-density corpora often benefit from a smaller t':
    # otherwise the implicit "missing token" baseline becomes too harsh.
    if avg_doclen > 0 and density < 256:
        doclen_scale = 120.0 / avg_doclen
        doclen_scale = max(0.35, min(doclen_scale, 1.0))
        t_prime = int(t_prime * doclen_scale)

    query_scale = min(1.0, max(1, num_query_tokens) / 32.0)
    min_t_prime = _clamp(
        max(0.002 * num_embeddings * query_scale, density * max(1, base_nprobe)),
        1_000,
        5_000,
    )
    t_prime = _clamp(t_prime, min_t_prime, 200_000)
    t_prime = min(t_prime, num_embeddings)

    return (
        bound,
        base_nprobe,
        centroid_score_threshold,
        max_candidates,
        t_prime,
    )


def resolve(  # noqa: PLR0913
    metadata: dict | None,
    top_k: int,
    num_query_tokens: int,
    *,
    bound: int | None = None,
    nprobe: int | None = None,
    centroid_score_threshold: float | None = None,
    max_candidates: int | None = None,
    t_prime: int | None = None,
) -> tuple[int, int, float, int, int] | None:
    """Resolve Stage-1 hyperparameters while decoupling caller ``nprobe`` overrides.

    Overriding ``nprobe`` keeps ``t_prime`` and ``max_candidates`` anchored to
    the corpus/query heuristic instead of inflating the missing-token floor,
    while ensuring an unspecified ``bound`` stays at least as large as the
    effective ``nprobe`` (within ``num_partitions``). Explicit caller values
    for any parameter are always preserved verbatim.
    """
    defaults = optimize(
        metadata=metadata,
        top_k=top_k,
        num_query_tokens=num_query_tokens,
    )
    if defaults is None:
        return None

    (
        default_bound,
        default_nprobe,
        default_threshold,
        default_max_candidates,
        default_t_prime,
    ) = defaults

    resolved_nprobe = default_nprobe if nprobe is None else nprobe
    if bound is None:
        num_partitions = metadata.get("num_centroids", metadata["num_partitions"])
        effective_nprobe = (
            min(resolved_nprobe, num_partitions)
            if num_partitions > 0
            else resolved_nprobe
        )
        resolved_bound = max(default_bound, effective_nprobe)
    else:
        resolved_bound = bound
    resolved_threshold = (
        default_threshold
        if centroid_score_threshold is None
        else centroid_score_threshold
    )
    resolved_max_candidates = (
        default_max_candidates if max_candidates is None else max_candidates
    )
    resolved_t_prime = default_t_prime if t_prime is None else t_prime

    return (
        resolved_bound,
        resolved_nprobe,
        resolved_threshold,
        resolved_max_candidates,
        resolved_t_prime,
    )
