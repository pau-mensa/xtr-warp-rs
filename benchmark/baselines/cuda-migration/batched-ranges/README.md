# Batched native selection and range preparation, 2026-12-23

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

`XTR_WARP_NATIVE_BATCH=1` enables the temporary single-CUDA, unfiltered search path when native scoring and native selection are also enabled. The native selector receives flattened microbatch token rows, and its valid centroid IDs index the validated posting offsets on-device. A single vector of candidate counts is copied to the host before per-query scoring and merging. The prior max-centroid-ID and total-capacity scalar reads are absent from this path. The count transfer completes the microbatch producers, so the existing device-wide pre-lane synchronization can also be omitted. The dense score allocation is released before scoring candidates. Filtered searches and multi-shard searches continue through their existing routing and filtering paths.

The requested batch size remains an upper bound. The native dense matrix is microbatched to at most 1,024 token rows where possible, retaining the original search configuration and padded token defaults. Candidate counts divide each prepared batch into in-flight waves. The temporary row budget defaults to four million visits and can be overridden with `XTR_WARP_NATIVE_WAVE_ROWS`. A larger single query runs alone, preserving all probes. Wave-level synchronization and concatenated result downloads allow prompt allocation reuse and reduce per-query result transfers. This row budget is an initial scheduling estimate, not the complete per-device workspace accounting or oversized-list partitioning planned for Phase 4.

The first unconstrained batching experiment had a peak scratch increase to 5.58 GB on LoTTE because long-list scoring and merging ran across several streams without the former count waits. The wave scheduler reduced that peak below the preceding per-query implementation's scratch. No result or probe limits were reduced to fit the budget.

## Correctness and paired measurements

All 89 Python tests passed with the native stages and batched path enabled. The regression includes requests whose padded length forces multiple microbatches, both serial and pooled streams, a one-row wave budget forcing large queries to run alone, zero queries, hybrid and filtered searches, D=96/D=128 and both packed widths. The default configuration passed all 84 original Python tests; five opt-in tests skipped as expected. All 11 legacy/native-core Rust tests and eight explicit GPU tests passed.

**Measurement conditions.** A concurrent GPU workload was running during the final paired timing runs and profiles. The reports preserve the measured values and relative behavior under that contention; repeat the timing measurements on an idle GPU before drawing clean throughput conclusions. Peak scratch is the Torch allocator statistic for this process. All PIDs, ranks and returned scores matched in all paired runs and repeats across the 10,467 saved queries.

| Dataset | Per-query QPS | Batched QPS | Per-query peak scratch | Batched peak scratch |
|---|---:|---:|---:|---:|
| Quora (10,000 queries) | 839.41 | 2,432.40 | 149.5 MB | 157.1 MB |
| LoTTE Lifestyle (417 queries) | 248.63 | 244.13 | 759.3 MB | 472.0 MB |
| TREC-COVID (50 queries) | 398.04 | 819.62 | 481.1 MB | 307.5 MB |

## CUDA profile

The first 32 queries were profiled after warm-up with Nsight Systems 2026.3.2. TREC-COVID's 48-token rows split the requested batch size of 32 into two microbatches. The count and launch differences are independent of the elapsed-time contention in this capture.

| Dataset | Per-query / batched GPU kernel launches | Per-query / batched stream sync calls | Per-query / batched device sync calls |
|---|---:|---:|---:|
| Quora | 3,491 / 2,562 | 161 / 12 | 2 / 1 |
| LoTTE Lifestyle | 3,491 / 2,560 | 161 / 98 | 2 / 1 |
| TREC-COVID | 3,491 / 2,596 | 161 / 39 | 2 / 1 |

The native selector runs once per prepared microbatch (one launch for Quora and LoTTE, two for TREC-COVID). LoTTE requires smaller in-flight waves due to its repeated large list; the remaining stream synchronizations drain these waves and transfer final results. The native merger and scorer still launch per query, and each prepared batch reads back the small exact count vector once. No per-query candidate count readback is needed to size its scorer or merger buffers.

```bash
make build-cuda
XTR_WARP_NATIVE_BATCH=1 XTR_WARP_NATIVE_SELECTOR=1 XTR_WARP_NATIVE_CUDA=1 XTR_WARP_NATIVE_MERGER=1 OMP_NUM_THREADS=4 .venv/bin/pytest tests/ -m ''
for dataset in quora lotte_lifestyle_dev_search trec-covid; do
    XTR_WARP_NATIVE_WAVE_ROWS=4000000 OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py "$dataset" --compare-batch --output "tmp/cuda-migration/$dataset-batch.json"
done
```

To profile a warmed batch, use the Phase 2 Nsight Systems command and append `--compare-batch --profile-mode native` or `--profile-mode legacy`.
