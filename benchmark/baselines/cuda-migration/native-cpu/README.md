# Native CPU search baseline

The standalone probe wheel now supports `CpuSearcher(path)` and contiguous
FP32 NumPy query batches, with scalar or int8 residual scoring. The
`--no-default-features` probe build needs neither CUDA nor Torch. The native
loader owns the posting buffers, supports 32-bit and 64-bit PIDs, and reads
the existing NPY files including the preferred repacked residual variant.
The current legacy benchmark loads postings with mmap. Load times are
therefore reported separately from warmed retrieval.

## Paired results

First 256 Quora queries and first 32 LoTTE Lifestyle dev search queries, file
order, top-10, identical Python-derived hyperparameters. Two alternating
rounds, Torch intra-op threads fixed to one. The local Ryzen 9 9950X desktop
was also running a game during these measurements.

| Dataset | Residual precision | Threads | Legacy QPS | Native QPS |
|---|---|---:|---:|---:|
| Quora D=96 | FP32 | 1 | 80.67 | 64.53 |
| Quora D=96 | int8 | 1 | 102.85 | 66.77 |
| Quora D=96 | FP32 | 4 | 294.71 | 249.85 |
| Quora D=96 | int8 | 4 | 357.92 | 259.74 |
| LoTTE D=128 | FP32 | 1 | 1.63 | 2.44 |
| LoTTE D=128 | int8 | 1 | 6.60 | 3.00 |
| LoTTE D=128 | FP32 | 4 | 5.98 | 7.73 |
| LoTTE D=128 | int8 | 4 | 14.31 | 9.02 |

Every top-10 PID ranking, recall and nDCG matched the corresponding legacy
precision. Native repeat scores were bitwise identical. The largest LoTTE
score difference was 0.00000573. Quora queries 97 and 243 (zero-based) selected
different fourth probes at one token each. The native AVX2/FMA dot products
changed the order of two centroids within 0.00000024 of one another, causing
five shared scores to differ by over 0.0001, with maximum difference 0.01583.
The centroid IDs and scores are recorded in the Quora report.

The initial native int8 implementation has a throughput gap to the legacy
CPU path, especially on repeated long lists. The measurements provide the
control for subsequent CPU selection, reduction and dense layout experiments.

Run from the root with a built probe wheel on the Python module path.

```bash
OMP_NUM_THREADS=1 python benchmark/cpu_native_search.py quora \
  --queries 256 --output /tmp/native-cpu-quora.json
OMP_NUM_THREADS=1 python benchmark/cpu_native_search.py lotte_lifestyle_dev_search \
  --queries 32 --output /tmp/native-cpu-lotte.json
```
