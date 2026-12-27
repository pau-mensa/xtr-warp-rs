# Torch-independent tiled FP32 centroid scoring, 2026-12-23

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

The portable native kernel computes `queries @ centroids.T` directly from row-major FP32 buffers. It cooperatively stages 32-wide K tiles, transposes the centroid tile into padded shared memory, and accumulates with explicit FP32 round-to-nearest FMA. Both output axes and partial dimension tiles are masked on load and store. The two tested tiles are M16×N32 and M32×N64 using 256 threads per block. SM80 assembly uses 40 and 48 registers respectively, 6,272 and 12,416 shared bytes, and no register spills or local stack frames.

`CudaRuntime::upload_centroids` and `score_centroids` provide a persistent Torch-independent Rust operation. The stripped diagnostic wheel exposes the same operation as `DenseScorer` accepting contiguous NumPy FP32 matrices. `XTR_WARP_NATIVE_GEMM=16x32` or `32x64` enables the corresponding kernel through the normal CUDA scorer, including hybrid placement. The default continues using the existing GEMM while performance variants are evaluated.

## Isolated measurements

The same saved D=96/D=128 queries and all index centroids are used for each variant at M=32, 256 and 1,024. Torch uses FP32 highest matmul precision; the native operation also returns FP32. Inputs and outputs are allocated before the CUDA event timing boundaries. The native operation returns the mean kernel time over five repeated launches, with its input and result copies outside these events. Three warmed rounds shuffle the order of the variants.

**Measurement conditions.** A concurrent GPU workload ran during these isolated and full-search timings. The measured numbers are kept for reproducibility; clean performance conclusions require repeating the same commands with the GPU available.

| Dataset | M | Torch median µs | Native 16×32 µs | Native 32×64 µs |
|---|---:|---:|---:|---:|
| Quora, D=96 | 32 | 13.87 | 18.96 | 12.96 |
| Quora | 256 | 57.41 | 118.69 | 61.96 |
| Quora | 1,024 | 166.04 | 605.23 | 232.05 |
| LoTTE Lifestyle, D=128 | 32 | 163.83 | 44.33 | 27.85 |
| LoTTE Lifestyle | 256 | 108.01 | 305.25 | 156.01 |
| LoTTE Lifestyle | 1,024 | 319.37 | 1,680.35 | 865.82 |

Every score was bit-identical to the Torch FP32 output for both variants across all six shapes, with identical top-four centroid membership. The 32×64 tile was faster than the 16×32 tile in each shape. Its larger-matrix timings suggest further optimization is needed for competitive dense throughput. The plan's FP16 Triton timings are a separate reduced-precision comparison; neither native FP32 variant uses mixed precision.

## End-to-end validation

The paired comparison enables batched preparation, native selection, packed scoring, and native merging in both modes. Only GEMM changes. All 10,417 returned rankings and scores matched bit-for-bit across all pairs and repeats. Median measured QPS under GPU contention was 2,499.88 for Torch and 2,499.80 for native on Quora, and 161.04 versus 168.45 on LoTTE. Median Torch peak scratch was approximately 157 MB for both Quora modes and 367 MB for both LoTTE modes.

The native GPU tests compare both tiles to an explicit scalar FMA reference at irregular M/N/D sizes. Installed-wheel NumPy tests exercise D=96, D=128 and partial tiles without importing Torch. All 89 Python regressions passed with the full native experimental search path; the differential tests also passed with either tile. The manylinux_2_34 diagnostic wheel has no Torch or CUDA runtime library dependencies according to `ldd`.

```bash
make build-cuda
XTR_WARP_NATIVE_GEMM=32x64 XTR_WARP_NATIVE_BATCH=1 XTR_WARP_NATIVE_SELECTOR=1 XTR_WARP_NATIVE_CUDA=1 XTR_WARP_NATIVE_MERGER=1 OMP_NUM_THREADS=4 .venv/bin/pytest tests/ -m ''
# Install the cuda-probe wheel into the benchmark environment first.
for dataset in quora lotte_lifestyle_dev_search; do
    OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_dense_scoring.py "$dataset" --output "tmp/cuda-migration/$dataset-dense.json"
    OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py "$dataset" --compare-gemm --gemm-tile 32x64 --output "tmp/cuda-migration/$dataset-gemm.json"
done
```
