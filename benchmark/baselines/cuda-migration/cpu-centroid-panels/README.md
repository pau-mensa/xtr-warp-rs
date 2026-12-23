# CPU centroid panels

The experimental CPU centroid layout groups 64 FP32 centroids into
dimension-major panels. The AVX-512F kernel reuses each 64-wide vector across
up to four query tokens, retaining independent FP32 accumulators per centroid.
The original contiguous-row kernel and a portable panel implementation remain
available. Only the chosen layout stays resident after load. The last panel's
padded centroid columns are sliced off before thresholding and selection.

The Ryzen 9 9950X desktop continued running a game during these paired
measurements. Two alternating rounds on the same initial query samples,
with both native layouts loaded into separate owned snapshots.

| Dataset | Precision | Threads | Contiguous rows QPS | Panel QPS |
|---|---|---:|---:|---:|
| Quora D=96 | FP32 | 1 | 72.88 | 95.48 |
| Quora D=96 | int8 | 1 | 75.90 | 101.28 |
| Quora D=96 | FP32 | 4 | 281.27 | 373.01 |
| Quora D=96 | int8 | 4 | 297.30 | 392.60 |
| LoTTE D=128 | FP32 | 1 | 4.93 | 5.30 |
| LoTTE D=128 | int8 | 1 | 9.43 | 10.81 |
| LoTTE D=128 | FP32 | 4 | 17.58 | 19.27 |
| LoTTE D=128 | int8 | 4 | 29.64 | 34.60 |
| TREC-COVID D=96 | FP32 | 1 | 15.04 | 18.27 |
| TREC-COVID D=96 | int8 | 1 | 16.12 | 20.48 |
| TREC-COVID D=96 | FP32 | 4 | 56.66 | 67.88 |
| TREC-COVID D=96 | int8 | 4 | 62.09 | 75.12 |

All 338 sampled rankings matched. The full-query comparison uses four
threads and one paired round per precision.

| Dataset | Precision | Rows QPS | Panels QPS | Changed result orders | Changed PID sets |
|---|---|---:|---:|---:|---:|
| Quora (10,000) | FP32 | 285.29 | 374.66 | 4 | 0 |
| Quora (10,000) | int8 | 297.12 | 393.92 | 2 | 0 |
| LoTTE (417) | FP32 | 17.93 | 19.43 | 0 | 0 |
| LoTTE (417) | int8 | 29.61 | 35.41 | 0 | 0 |

Recall was identical in every comparison. The full Quora int8 nDCG rose by
0.00001309, while the other full-query nDCG values were unchanged. FP32
accumulation order changes near-tied centroid scores, accounting for the
largest shared document score difference of 0.01583 on Quora. LoTTE's maximum
shared-score difference was 0.00000763. A separate Rust test verifies exact
sequential FP32 FMA results, negative scores and partial centroid and token tiles.

The warm-cache index load measured 0.0325 s for rows and 0.0345 s for panels
on Quora; 0.1927 s and 0.1906 s respectively on LoTTE (panels loaded second).
The original FP32 centroid allocation is released after panel construction.
For non-multiples of 64, at most 63 additional centroid columns are resident.
For the 32,768 and 65,536-centroid workloads the resident centroid byte count
is identical. The initial conversion briefly requires both layouts.

Use `CpuSearcher(path, centroid_layout="panels")` to select this variant.
Contiguous rows remain the default pending evaluation on other CPUs.
