# Single-sort CUDA merger prototype, 2026-12-23

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

Enable the new merger in a `make build-cuda` build with `XTR_WARP_NATIVE_MERGER=1`. The comparison here uses the Phase 2 Rust range scorer in both modes. The merger sorts once by full signed 64-bit PID, then launches a Rust kernel over the sorted positions. Each PID run's head locates its end and calculates the maximum clamped delta for each token, using the original row index and cell prefix offsets to recover the token. Token tiles have a fixed size of 32 and support any padded query length. Each PID's sum is computed independently in token order, including runs crossing block boundaries. The kernel writes one encoded rank key at each valid head and an invalid key elsewhere. PyTorch top-k selects over these keys with ascending PID as the secondary order. This avoids packing the PID with the token count, the second PID sort, per-record token expansion and the global FP32 prefix subtraction. No per-query count readback is introduced by this merger.

The native reducer is an initial implementation with serial traversal by each run head. Its SM80 assembly uses 50 registers and a 272-byte local stack frame per thread, with no register spills. A pathologically long duplicate run may benefit from a parallel segmented reduction. Sort and top-k are the existing Torch operations. The merger's outputs and budgets are compatible with the legacy tombstone handling; the scorer and merger can be enabled independently.

## Paired full-search measurements

All dataset inputs, options and warm-up protocol match the Phase 2 experiment. Peak scratch is the Torch allocator high-water mark minus resident pre-search allocations.

| Dataset | Merger | Median QPS | Median peak scratch | Recall@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| Quora, 10,000 queries | Legacy | 1,235.88 | 176.6 MB | 0.932334 | 0.851286 |
| Quora | Rust PID runs | 1,581.91 | 155.4 MB | 0.932334 | 0.851322 |
| LoTTE Lifestyle, 417 queries | Legacy | 193.06 | 1.74 GB | 0.507550 | 0.463456 |
| LoTTE Lifestyle | Rust PID runs | 303.61 | 0.75 GB | 0.507550 | 0.463430 |

Relative to Phase 2, Quora throughput increased 28.0% and LoTTE increased 57.3%. Median peak scratch fell by 12% and 57%, respectively. Recall is identical on both datasets. Removing the global prefix subtraction and using deterministic tie ordering changed 24 Quora PID sets and 175 rankings, and one LoTTE PID set and eight rankings. Shared-score errors against the legacy global-prefix implementation reached 0.000528 and 0.000280. nDCG changed by +0.000037 and -0.000025, respectively. All native results and returned scores repeated bit-identically across three runs. The native merger remains opt-in while the replacement pipeline is evaluated.

A separate device test compares the native reduction to the explicit per-document, per-token scalar formula. It exercises negative and positive totals, deterministic ties at the budget cutoff, empty cells, duplicate runs longer than a CUDA block, 70 tokens, nonfinite score handling, and PIDs near the signed 64-bit limit. All 88 Python regression tests passed with both native stages enabled.

## CUDA profile

The first 32 queries were profiled after warm-up with Nsight Systems 2026.3.2. The remaining selector and decompressor scalar reads account for the unchanged synchronization count.

| Dataset | Merger | GPU kernel launches | Total GPU kernel ms | Stream sync calls / total ms | Device sync calls |
|---|---|---:|---:|---:|---:|
| Quora | Legacy | 5,827 | 14.16 | 225 / 5.87 | 2 |
| Quora | Rust PID runs | 4,419 | 10.16 | 225 / 5.19 | 2 |
| LoTTE Lifestyle | Legacy | 5,827 | 153.93 | 225 / 102.71 | 2 |
| LoTTE Lifestyle | Rust PID runs | 4,419 | 85.82 | 225 / 69.07 | 2 |

The native merger contributed 32 reduction launches totaling 1.38 ms on Quora and 32.31 ms on LoTTE. Profiled GPU time sums kernel durations and may differ from elapsed wall time. Driver allocations, including per-thread local memory, are outside the Torch allocator scratch statistic.

```bash
make build-cuda
XTR_WARP_NATIVE_CUDA=1 XTR_WARP_NATIVE_MERGER=1 OMP_NUM_THREADS=4 .venv/bin/pytest tests/ -m ''
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py quora --compare-merger --output tmp/cuda-migration/quora-merger.json
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py lotte_lifestyle_dev_search --compare-merger --output tmp/cuda-migration/lotte-merger.json
```

Use the Phase 2 Nsight Systems command with `--compare-merger --profile-mode native` or `--profile-mode legacy` to capture an equivalent profile. The JSON reports record each pair, the resolved configuration, input hashes and CUDA API counts.
