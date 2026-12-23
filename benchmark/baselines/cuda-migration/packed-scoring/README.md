# Isolated fused packed-residual scoring, 2026-12-23

RTX 5090, CUDA driver 615.71.09, Torch 2.11.0+cu130 and the pinned Rust CUDA kernels in this branch. Replayed all selected cells from the first saved query on each of the indexes identified by the Phase 0 input hashes. The Python control reproduces the legacy CUDA decompressor's mapping, bit unpacking, gather and einsum operations. Both paths include a host result copy, with the index and query inputs prepared before timing. The native call includes LUT preparation, descriptor construction and uploads, output allocation, and event-ordered D2H copy. GPU time is measured by CUDA events. Three warm-up rounds precede seven alternating-order measured rounds.

| Dataset | Rows | Implementation | Median wall ms | Median GPU ms | Device scratch bytes | Max absolute score error |
|---|---:|---|---:|---:|---:|---:|
| Quora, D=96 | 28,371 | Legacy expanded | 0.2430 | 0.2170 | 39,087,104 | 0 |
| Quora, D=96 | 28,371 | Rust thread | 0.1322 | 0.0057 | 315,820 | 1.19e-7 |
| LoTTE Lifestyle, D=128 | 3,295,161 | Legacy expanded | 19.2331 | 18.5554 | 6,015,826,944 | 0 |
| LoTTE Lifestyle, D=128 | 3,295,161 | Rust thread | 1.3175 | 0.2718 | 13,856,100 | 5.96e-8 |
| LoTTE Lifestyle, D=128 | 3,295,161 | Rust warp | 1.9227 | 0.8700 | 13,856,100 | 5.96e-8 |

LoTTE's 268,894-row centroid appears for 12 tokens in the captured query, accounting for 3,226,728 of its candidate visits. The thread specialization has 14.6x lower wall time and uses 434x less device scratch in this scoring-only comparison. D=96 also benefits from the generic thread kernel. The warp implementation changes addition order and passed the reference tolerance, but was slower in this test. Thread scoring is the initial integration choice.

The native scratch count includes the score array, token LUTs and tile descriptors. Legacy scratch is its Torch allocator high-water mark minus resident inputs. The native index stays resident across calls. Its initial module load and packed-index upload took 134.5 ms for LoTTE and 20.4 ms for Quora. The isolated native call incurs four stream synchronization calls for input staging, output initialization and the host result copy, plus two completed event synchronization calls for timing. The next experiment will pass the existing searcher's device buffers directly to a native launch and measure the complete search with its selector and merger.

The JSON files record the full selected-cell inputs and all seven runs. To reproduce, build and install the probe wheel into the benchmark environment, then run:

```bash
OMP_NUM_THREADS=4 python benchmark/cuda_packed_scoring.py quora --output tmp/cuda-migration/quora-packed-scoring.json
OMP_NUM_THREADS=4 python benchmark/cuda_packed_scoring.py lotte_lifestyle_dev_search --output tmp/cuda-migration/lotte-packed-scoring.json
```
