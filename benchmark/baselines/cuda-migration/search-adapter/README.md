# End-to-end fused scoring adapter, 2026-12-23

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

Measured on the RTX 5090 with the same Torch version, index and FP32 query inputs as Phase 0. `make build-cuda` compiles the temporary adapter, and `XTR_WARP_NATIVE_CUDA=1` enables it per search. Selected ranges and prefix offsets stay on the GPU. A tile-count scan maps blocks to cells, and the Rust kernel emits the PID and score arrays consumed by the existing merger. The launch uses the current Torch stream, with completion events retaining the tensors and module. Subset searches use the legacy filtered scorer. The adapter runs on each CUDA shard, including hybrid placement.

Three alternating full-search pairs follow warm-ups for both modes. Index loading is outside the timings. Search options match Phase 0, including the default candidate budget, batch size 32, one host thread and the standard stream pool. Peak scratch is the difference between Torch's allocated high-water mark and its pre-search allocated bytes. The resident allocation varies across calls (also observed in Phase 0), so the table reports medians of the per-call differences.

| Dataset | Implementation | Median QPS | Median peak scratch | Recall@10 | nDCG@10 |
|---|---|---:|---:|---:|---:|
| Quora, 10,000 queries | Legacy | 1,077.91 | 454.6 MB | 0.932334 | 0.851263 |
| Quora | Rust ranges | 1,226.85 | 176.6 MB | 0.932334 | 0.851286 |
| LoTTE Lifestyle, 417 queries | Legacy | 25.93 | 13.43 GB | 0.507550 | 0.463456 |
| LoTTE Lifestyle | Rust ranges | 190.21 | 1.74 GB | 0.507550 | 0.463456 |

Quora throughput increased by 13.8%, with 61% lower median peak scratch. Two queries changed PID sets, one at an exactly tied cutoff, and 16 changed rank order. Recall is identical and nDCG increases by 0.000023. LoTTE throughput increased 7.34x with 87% lower scratch. All 417 rankings matched in all three pairs. Shared score differences reached 0.000122 for Quora and 0.000244 for LoTTE. The retained merger subtracts global FP32 prefix sums, which can amplify the much smaller residual-scoring rounding differences. The direct range test checks each emitted score against the scalar FP32 reference within 1e-6 and verifies every PID and output position.

## CUDA API and kernel profile

Nsight Systems 2026.3.2 captured search for the first 32 queries after warm-up, including the final synchronization. This is a separate profile from the paired throughput measurements.

| Dataset | Implementation | GPU kernel launches | Total GPU kernel ms | Stream sync calls / total ms | Device sync calls |
|---|---|---:|---:|---:|---:|
| Quora | Legacy | 6,852 | 18.23 | 225 / 6.08 | 2 |
| Quora | Rust ranges | 5,827 | 14.21 | 225 / 4.34 | 2 |
| LoTTE Lifestyle | Legacy | 9,201 | 993.01 | 225 / 693.21 | 2 |
| LoTTE Lifestyle | Rust ranges | 5,827 | 164.33 | 225 / 112.41 | 2 |

The Rust range kernel launched 32 times per profile, taking 0.203 ms total on Quora and 12.546 ms on LoTTE. The wait count stays at 225 stream and two device synchronizations. The adapter still inherits the selector's and decompressor's host scalar reads. In particular, max-cell-ID and total-capacity reads are remaining work before a fully native steady-state pipeline. The adapter also creates a module per search request and records completion events for foreign tensor and stream lifetimes. The `profiles.json` report lists observed CUDA API calls and aggregate device timings. The LoTTE profile includes repeated probes of its very long posting list, as described in the isolated scorer report. Grouping repeated lists and device-side subset membership remain further kernel experiments.

## Reproduction

```bash
make build-cuda
XTR_WARP_NATIVE_CUDA=1 OMP_NUM_THREADS=4 .venv/bin/pytest tests/ -m ''
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py quora --output tmp/cuda-migration/quora-adapter.json
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py lotte_lifestyle_dev_search --output tmp/cuda-migration/lotte-adapter.json
```

For each dataset and mode (`legacy` or `native`), profile a warmed batch using:

```bash
OMP_NUM_THREADS=4 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output=adapter \
    .venv/bin/python benchmark/cuda_search_adapter.py quora --profile-mode native
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum --format csv adapter.nsys-rep
```

The full-search reports contain the resolved parameters, input hashes, all measured timings and recall/ranking comparisons. The CUDA feature is optional and the Torch backend remains the default during migration.
