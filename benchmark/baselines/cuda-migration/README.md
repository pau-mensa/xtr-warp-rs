# CUDA migration baseline, 2026-12-23

Measured on the RTX 5090 with Torch 2.11.0+cu130 using the corrected legacy backend at `76f4f16` (Phase 0). All saved FP32 queries were resident on CUDA. Each budget was warmed before three alternating full search pairs with `top_k=10`, `batch_size=32`, `num_threads=1`, default streams and progress disabled. The indexes had no tombstones. Index loading is excluded from these timings.

| Dataset | D | Budget | Paired seconds | Median QPS | Recall@10 | nDCG@10 |
|---|---:|---:|---|---:|---:|---:|
| Quora (10,000 queries) | 96 | 15,900 | 9.532, 9.314, 9.298 | 1,073.63 | 0.932334 | 0.851263 |
| Quora | 96 | 10 | 8.712, 8.699, 8.640 | 1,149.56 | 0.932334 | 0.851242 |
| LoTTE Lifestyle dev search (417 queries) | 128 | 41,574 | 15.948, 15.988, 15.939 | 26.15 | 0.507550 | 0.463456 |
| LoTTE Lifestyle dev search | 128 | 10 | 15.934, 16.027, 15.937 | 26.17 | 0.507550 | 0.463406 |

Quora throughput increased by 7.1%. All three pairs returned identical top-10 PID sets, with 48 changed rankings per pair. LoTTE throughput increased by 0.07%, within the run-to-run variation. Its first pair changed the PID set of one query at a tied cutoff. Repeating the small budget also changed one PID set at a tied cutoff. Shared-score errors were up to 0.0001831 across repeats. Each report includes Torch allocator high-water marks, which include resident allocations and are sensitive to allocator reuse between runs.

The result-budget default stays at the legacy value. Explicit `max_candidates=top_k` enables the experiment. The Phase 0 CPU correction honors the sorted budget when tombstones consume results. Before automatically reducing the budget, the CUDA merger needs a consistent secondary PID order at tied cutoffs and tests of the tombstone budget. The LoTTE timings favor investigating repeated long posting lists first.

The JSON reports record the resolved search configuration, input and extension SHA-256 hashes, per-run metrics and paired/repeat comparisons. To reproduce and capture the first 32 query tensors and ranked results as NumPy fixtures, run from the project root.

```bash
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_migration_baseline.py quora --output tmp/cuda-migration/quora.json
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_migration_baseline.py lotte_lifestyle_dev_search --output tmp/cuda-migration/lotte_lifestyle_dev_search.json
```

The generated `.npz` files and full local indexes are needed for differential testing in another environment. The reports identify the exact inputs used here.

## Migration switches

The experiments in this directory used temporary switches to compare implementations
while the Torch adapter was available. Commits `756377a` and `1de369d` removed
the adapter and its runtime switches. Use the [current benchmark](../../README.md)
for native wheels.

| Retired switch | Purpose during migration | Current behavior |
| --- | --- | --- |
| `XTR_WARP_NATIVE_CUDA`, `XTR_WARP_NATIVE_MERGER` | Compare packed scoring and PID reduction separately | CUDA scoring updates token maxima directly on the GPU |
| `XTR_WARP_NATIVE_SELECTOR`, `XTR_WARP_NATIVE_GEMM` | Compare centroid ranking algorithms and matrix tile shapes | Native FP32 scoring and deterministic prefix selection |
| `XTR_WARP_NATIVE_BATCH`, `XTR_WARP_NATIVE_WAVE_ROWS`, `XTR_WARP_CUDA_SCORE_TILE_BYTES` | Batch requests and bound temporary candidate and dense matrices | Automatic workspace sizing with an optional `cuda_workspace_bytes` cap |
| `XTR_WARP_NATIVE_SHARD_ASSEMBLY`, `XTR_WARP_NATIVE_SHARD_STAGING` | Test device reduction and exercise host staging even with peer access | Device reduction with stream-ordered transfers via `cuMemcpyPeerAsync` |
| `XTR_WARP_NATIVE_ASSIGNMENT`, `XTR_WARP_NATIVE_ENCODER`, `XTR_WARP_NATIVE_CODEC_STATS` | Validate each native indexing stage against Torch | Native indexing on the selected device |
| `XTR_WARP_NATIVE_DISK_MUTATIONS` | Test native NPY updates and staged publication | Native publication for disk mutations |

`XTR_CUDA_PROBE_REQUIRE_GPU=1` is a test setting for the diagnostic wheel.
The existing `XTR_WARP_INT8=0` CPU precision option predates the migration.
