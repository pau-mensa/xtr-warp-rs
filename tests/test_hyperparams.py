"""Tests for Stage-1 hyperparameter calibration and nprobe override decoupling."""

from __future__ import annotations

import numpy as np
import pytest

from xtr_warp.hyperparams import optimize, resolve
from xtr_warp.search import XTRWarp


def _meta(
    num_embeddings: int,
    num_partitions: int,
    avg_doclen: float,
    *,
    num_centroids: int | None = None,
) -> dict:
    meta = {
        "num_embeddings": num_embeddings,
        "num_partitions": num_partitions,
        "avg_doclen": avg_doclen,
    }
    if num_centroids is not None:
        meta["num_centroids"] = num_centroids
    return meta


NFCORPUS_MLATEON = _meta(1_000_000, 8_192, 275.0)
SCIFACT_MLATEON = _meta(1_300_000, 16_384, 250.0)
ARGUANA_MLATEON = _meta(1_700_000, 16_384, 195.0)
SCIDOCS_MLATEON = _meta(5_200_000, 32_768, 202.0)
FIQA_MLATEON = _meta(8_600_000, 32_768, 149.0)
QUORA_MLATEON = _meta(8_900_000, 32_768, 17.0)
TREC_COVID_MLATEON = _meta(32_500_000, 65_536, 190.0)
HUGE_CORPUS = _meta(500_000_000, 131_072, 180.0)


def test_optimize_none_metadata_returns_none():
    assert optimize(None, top_k=10, num_query_tokens=16) is None
    assert resolve(None, top_k=10, num_query_tokens=16) is None


def test_t_prime_lower_clamp_allows_small_corpora_and_short_queries():
    # Short non-expanded mLateOn queries on NFCorpus & SciFact should drop
    # below the old rigid 5,000 floor into ~1,000-2,600.
    _, _, _, _, t_nf_short = optimize(NFCORPUS_MLATEON, top_k=10, num_query_tokens=7)
    _, _, _, _, t_nf_32 = optimize(NFCORPUS_MLATEON, top_k=10, num_query_tokens=32)
    assert 1_000 <= t_nf_short < 2_500
    assert t_nf_short < t_nf_32 < 5_000

    _, _, _, _, t_sf_short = optimize(SCIFACT_MLATEON, top_k=10, num_query_tokens=20)
    _, _, _, _, t_sf_32 = optimize(SCIFACT_MLATEON, top_k=10, num_query_tokens=32)
    assert 1_000 <= t_sf_short < 3_000
    assert t_sf_short < t_sf_32 < 5_000

    # Long queries (ArguAna) and dense large corpora retain larger t_prime and
    # stay cleanly capped at 200,000.
    _, _, _, _, t_arg = optimize(ARGUANA_MLATEON, top_k=10, num_query_tokens=128)
    assert 10_000 <= t_arg <= 200_000

    _, _, _, _, t_fiqa = optimize(FIQA_MLATEON, top_k=10, num_query_tokens=15)
    assert 5_000 <= t_fiqa <= 20_000

    _, _, _, _, t_huge = optimize(HUGE_CORPUS, top_k=100, num_query_tokens=64)
    assert t_huge == 200_000


@pytest.mark.parametrize(
    "meta",
    [
        NFCORPUS_MLATEON,
        SCIFACT_MLATEON,
        ARGUANA_MLATEON,
        SCIDOCS_MLATEON,
        FIQA_MLATEON,
        QUORA_MLATEON,
        TREC_COVID_MLATEON,
    ],
)
def test_t_prime_scales_monotonically_across_query_lengths_and_top_k(meta):
    for top_k in (10, 50, 100):
        t_values = [
            optimize(meta, top_k=top_k, num_query_tokens=q)[4]
            for q in (5, 10, 15, 24, 32, 48, 64, 128)
        ]
        assert t_values == sorted(t_values)
        assert all(1_000 <= t <= 200_000 for t in t_values)

    for q in (8, 32, 96):
        by_k = [
            optimize(meta, top_k=top_k, num_query_tokens=q)[4]
            for top_k in (10, 50, 100)
        ]
        assert by_k == sorted(by_k)


def test_tiny_and_empty_corpora_cap_t_prime_by_num_embeddings():
    tiny = _meta(350, 16, 12.0)
    _, _, _, _, t_tiny = optimize(tiny, top_k=10, num_query_tokens=8)
    assert t_tiny == 350

    empty = _meta(0, 0, 0.0)
    bound, nprobe, _, max_candidates, t_empty = optimize(
        empty, top_k=10, num_query_tokens=8
    )
    assert t_empty == 0
    assert max_candidates == 0
    assert bound >= 0
    assert nprobe >= 0


def test_resolve_decouples_t_prime_and_max_candidates_from_nprobe_override():
    default = optimize(FIQA_MLATEON, top_k=10, num_query_tokens=15)
    assert default is not None
    def_bound, def_nprobe, def_thresh, def_max_cand, def_t_prime = default

    for override_nprobe in (1, 8, 16, 32, 64):
        bound, nprobe, thresh, max_cand, t_prime = resolve(
            FIQA_MLATEON,
            top_k=10,
            num_query_tokens=15,
            nprobe=override_nprobe,
        )
        assert nprobe == override_nprobe
        assert t_prime == def_t_prime
        assert max_cand == def_max_cand
        assert thresh == def_thresh
        assert bound == max(def_bound, override_nprobe)


def test_resolve_raises_unspecified_bound_only_when_nprobe_exceeds_default_bound():
    small = _meta(10_000, 128, 30.0)
    def_bound, _, _, _, def_t_prime = optimize(small, top_k=10, num_query_tokens=12)
    assert def_bound < 32

    bound, nprobe, _, _, t_prime = resolve(
        small, top_k=10, num_query_tokens=12, nprobe=32
    )
    assert nprobe == 32
    assert bound == 32
    assert t_prime == def_t_prime

    # Even if caller passes nprobe > num_partitions, bound caps at num_partitions.
    bound_over, nprobe_over, _, _, _ = resolve(
        small, top_k=10, num_query_tokens=12, nprobe=500
    )
    assert nprobe_over == 500
    assert bound_over == 128


def test_resolve_preserves_all_explicit_caller_overrides_verbatim():
    resolved = resolve(
        FIQA_MLATEON,
        top_k=10,
        num_query_tokens=15,
        bound=10,
        nprobe=32,
        centroid_score_threshold=0.123,
        max_candidates=77,
        t_prime=4321,
    )
    assert resolved == (10, 32, 0.123, 77, 4321)


def test_search_passes_resolved_decoupled_hyperparams_to_backend(tmp_path):
    class FakeSearcher:
        dim = 8

        def __init__(self):
            self.calls = []

        def search(self, queries, **kwargs):
            self.calls.append(kwargs)
            return [[(0, 1.0)] for _ in range(len(queries))]

    index = XTRWarp(str(tmp_path))
    index._searcher = FakeSearcher()
    index.device = "cpu"
    index._precision = "float32"
    index._metadata = NFCORPUS_MLATEON

    queries = np.ones((2, 9, 8), dtype=np.float32)
    expected = optimize(NFCORPUS_MLATEON, top_k=10, num_query_tokens=9)
    assert expected is not None

    index.search(queries, top_k=10)
    index.search(queries, top_k=10, nprobe=16)
    index.search(
        queries,
        top_k=10,
        nprobe=16,
        bound=42,
        t_prime=777,
        centroid_score_threshold=0.2,
        max_candidates=99,
    )

    default_call, nprobe_call, explicit_call = index._searcher.calls
    assert (
        default_call["bound"],
        default_call["nprobe"],
        default_call["centroid_score_threshold"],
        default_call["max_candidates"],
        default_call["t_prime"],
    ) == expected
    assert default_call["t_prime"] < 5_000

    assert nprobe_call["nprobe"] == 16
    assert nprobe_call["t_prime"] == default_call["t_prime"]
    assert nprobe_call["max_candidates"] == default_call["max_candidates"]
    assert nprobe_call["bound"] == max(expected[0], 16)

    assert explicit_call["nprobe"] == 16
    assert explicit_call["bound"] == 42
    assert explicit_call["t_prime"] == 777
    assert explicit_call["centroid_score_threshold"] == 0.2
    assert explicit_call["max_candidates"] == 99
