# Deterministic adaptive centroid prefixes, 2026-12-23

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

This experiment adds two opt-in modes to the native selector. `XTR_WARP_NATIVE_SELECTOR=ranked` computes the full configured bound using a signed 64-bit key made from the FP32 score order and descending centroid position (ascending centroid ID on ties). `XTR_WARP_NATIVE_SELECTOR=prefix` uses the same key order but selects only `min(bound, max(nprobe, 128))` initially. Each active token's block checks whether its inclusive posting-count prefix reaches t-prime or the bound. Only unresolved blocks run a weighted radix search over the full score row. This finds the score at the first qualifying cumulative posting count or the bound's final rank without a host retry count, a second sort or probe truncation. Full and adaptive modes share the deterministic key ordering, including ties crossing the prefix boundary.

The GPU test exercises full and adaptive selection against a scalar stable-sort reference, including weighted retries, a target beyond the bound, an all-tied score row with unequal posting sizes, nprobe larger than 128, masked tokens and nonfinite scores. All 88 Python regression tests passed with the prefix mode and both other native stages enabled.

## Paired search results

Native scoring and merging are enabled in both modes. The full-bound key selector and adaptive prefix returned identical PIDs, ranks and scores on every query in every paired run and repeat. TREC-COVID's judgments are evaluated as binary relevance (positive original grades count as relevant), consistent with the earlier Quora and LoTTE reports.

| Dataset | Active tokens | Retry tokens | Full ranked QPS | Adaptive QPS | Full / adaptive peak scratch |
|---|---:|---:|---:|---:|---:|
| Quora (10,000 queries) | 320,000 | 1 | 1,692.44 | 1,760.36 | 157.5 / 157.3 MB |
| LoTTE Lifestyle (417 queries) | 13,344 | 1 | 318.82 | 321.72 | 752.9 / 763.7 MB |
| TREC-COVID (50 queries) | 2,400 | 1,502 | 486.24 | 309.15 | 500.1 / 489.6 MB |

Adaptive selection increased throughput by 4.0% on Quora and 0.9% on LoTTE relative to the deterministic full-bound key implementation. TREC-COVID has a 62.6% retry rate and throughput decreased by 36.4%. The shorter prefix's gain is also insufficient to overcome the full score-key materialization when compared with the Phase 3 full-bound FP32 top-k results on Quora and LoTTE. Keep `XTR_WARP_NATIVE_SELECTOR=1` as the initial full-bound native selector and retain these other modes for further experimenting with the prefix and tie policy. A fixed cap of 128 is invalid for all three datasets.

## CUDA profile

The first 32 queries were profiled after warm-up with Nsight Systems 2026.3.2. Both ranked modes issue 3,907 GPU kernel launches, 161 stream synchronization calls and two device synchronization calls across the captured batch. The additional rank-key construction increases launches relative to the full-bound FP32 mode. In the first two workloads the prefix selection kernel itself takes about 0.92 ms / 1.03 ms for 32 queries in either ranked mode. TREC-COVID's weighted retry increases this kernel's total time from 3.59 to 38.87 ms and summed GPU kernel time from 57.17 to 91.26 ms. The raw report includes CUDA API counts and rank-key and selection-kernel timings. Retry coverage is measured in a separate, untimed replay of the saved FP32 queries with the deterministic keys.

The native radix retry is a correctness-first alternative to a compacted retry queue. A lower-overhead deterministic top-k and a faster retry strategy are needed before automatically enabling adaptive prefixes.

```bash
make build-cuda
XTR_WARP_NATIVE_CUDA=1 XTR_WARP_NATIVE_MERGER=1 XTR_WARP_NATIVE_SELECTOR=prefix OMP_NUM_THREADS=4 .venv/bin/pytest tests/ -m ''
for dataset in quora lotte_lifestyle_dev_search trec-covid; do
    OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py "$dataset" --compare-prefix --output "tmp/cuda-migration/$dataset-prefix.json"
done
```

To profile a warmed batch, use the Phase 2 Nsight Systems command and append `--compare-prefix --profile-mode native` or `--profile-mode legacy`.
