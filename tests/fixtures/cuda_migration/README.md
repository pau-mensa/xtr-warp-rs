# Packed residual reference fixtures

Captured on the RTX 5090 from the local legacy indexes identified by the hashes in `benchmark/baselines/cuda-migration`. Each fixture contains the first saved query token, bucket weights, its best nonempty centroid ID and FP32 score, the first 32 packed residual rows from that centroid, and reference scores computed independently by unpacking the bits and using Torch CUDA einsum.

| Dataset | Dimension | Bits | Centroid ID |
|---|---:|---:|---:|
| Quora | 96 | 4 | 16464 |
| LoTTE Lifestyle dev search | 128 | 4 | 98 |

The Rust tests read these NPY arrays and compare the scalar packed scorer to the frozen scores without Python, Torch or CUDA. The separate scalar tests exercise both quantization widths and all 256 packed byte values.

To regenerate a fixture from the saved local inputs, run `python benchmark/capture_packed_fixture.py DATASET --output OUTPUT_DIR` in the legacy environment. Repeated CUDA runs can vary slightly in FP32 centroid and residual scores.
