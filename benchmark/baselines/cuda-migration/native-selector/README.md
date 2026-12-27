# CUDA centroid selection with device MSE estimation, 2026-12-23

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

`XTR_WARP_NATIVE_SELECTOR=1` enables the native selector in a `make build-cuda` build. The dense centroid GEMM and sorted Torch top-k still provide the full configured bound. All padded token rows retain their known shape. A Rust kernel checks the active-token mask and centroid threshold, scans the global posting counts until the inclusive prefix reaches the configured t-prime (or bound is exhausted), and emits probes, validity bytes and MSE. Active zero scores are preserved. No dynamic token-count tensors or host reads are needed for this stage. Centroid score ties still follow Torch's top-k ordering; the adaptive-prefix experiment will need a consistent secondary centroid order.

## Paired full-search measurements

Native scoring and native merging are enabled in both modes. Indexes, query hashes, search options and warm-up protocol match the preceding experiments.

| Dataset | Selector | Median QPS | Median peak scratch | Recall@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| Quora, 10,000 queries | Legacy | 1,593.10 | 154.8 MB | 0.932334 | 0.851322 |
| Quora | Rust MSE and probes | 1,828.08 | 149.5 MB | 0.932334 | 0.851322 |
| LoTTE Lifestyle, 417 queries | Legacy | 318.04 | 745.2 MB | 0.507550 | 0.463430 |
| LoTTE Lifestyle | Rust MSE and probes | 329.64 | 745.2 MB | 0.507550 | 0.463430 |

Throughput increased 14.7% on Quora and 3.6% on LoTTE. All PID sets, rankings and scores matched bit-for-bit across modes and repeats for all 10,417 queries. The device reference test covers the inclusive target boundary, t-prime zero, empty postings, target beyond bound, real zero scores, padding, threshold rejection, NaN and empty token batches. All 88 Python regression tests passed with all three native stages enabled.

## CUDA profile

The first 32 queries were profiled after warm-up with Nsight Systems 2026.3.2.

| Dataset | Selector | GPU kernel launches | Total GPU kernel ms | Stream sync calls / total ms | Device sync calls |
|---|---|---:|---:|---:|---:|
| Quora | Legacy | 4,419 | 10.13 | 225 / 5.03 | 2 |
| Quora | Rust MSE and probes | 3,491 | 9.78 | 161 / 4.18 | 2 |
| LoTTE Lifestyle | Legacy | 4,419 | 85.74 | 225 / 70.46 | 2 |
| LoTTE Lifestyle | Rust MSE and probes | 3,491 | 88.46 | 161 / 72.04 | 2 |

The native selector removes 64 stream synchronization calls (two per query), plus 928 GPU kernel launches in each profile. Its single kernel per query takes 1.16 ms across Quora's 32 queries and 2.50 ms across LoTTE's. LoTTE sees a small increase in summed device kernel time on this separate capture, despite the full-search throughput improvement. The max-cell-ID and total-capacity reads in the decompressor remain, together with result transfers and batch stream dependencies. Adaptive top-k prefixes and dense operations are subsequent experiments.

```bash
make build-cuda
XTR_WARP_NATIVE_CUDA=1 XTR_WARP_NATIVE_MERGER=1 XTR_WARP_NATIVE_SELECTOR=1 OMP_NUM_THREADS=4 .venv/bin/pytest tests/ -m ''
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py quora --compare-selector --output tmp/cuda-migration/quora-selector.json
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py lotte_lifestyle_dev_search --compare-selector --output tmp/cuda-migration/lotte-selector.json
```

For the CUDA profiles, use the Phase 2 Nsight Systems command and append `--compare-selector --profile-mode native` or `--profile-mode legacy`.
