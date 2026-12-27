# Device-side hybrid candidate assembly

> Historical experiment. The [migration switches](../README.md#migration-switches) in this report have been retired.

Enable `XTR_WARP_NATIVE_SHARD_ASSEMBLY=1` with
`XTR_WARP_NATIVE_MERGER=1` in a CUDA-enabled build. The CUDA shard's candidate
arrays stay on the scoring GPU. CPU shards upload flat arrays in bulk per
wave. Each cell carries its global query-token ID, so the final PID reduction
can read shard-local cell order directly and apply MSE once across all shards.
The scoring stream records an event before dispatching the merge lanes, and
the input allocations stay owned through the final result copy.

The opt-in path overlaps CPU and GPU scoring within a wave. It caps dense
selection at 1,024 token rows where possible and derives waves from the
selected lists' unfiltered posting counts. A query above the wave limit runs
alone. The measurements below used one RTX 5090 and one CPU shard.

Remote CUDA candidates now use a native peer copy when the destination can
access the source context. Otherwise two reusable 4 MiB pinned slots carry
the chunks, with CUDA events ordering each download, upload and slot reuse.
The source and destination allocations and pinned pages stay alive through
completion. Set `XTR_WARP_NATIVE_SHARD_STAGING=1` to exercise staging even
on the scoring GPU. Local tests covered that mode and reuse across multiple
chunks and consumer streams. Physical peer transfers require a multi-GPU
machine and were unavailable locally.

## Paired results

All 10,000 Quora and 417 LoTTE Lifestyle queries, top-10, FP32 CUDA centroid
scoring, native packed scorer, native selector and native PID merger in both
modes. Placement was 50% CUDA and 50% CPU, rounded to whole posting lists.
The main runs alternate two rounds at four workers and batch size 32.

| Dataset | Batch size | Host assembly QPS | Device assembly QPS | Peak GPU scratch, host / device |
|---|---:|---:|---:|---:|
| Quora D=96 | 32 | 2,171.3 | 2,203.4 | 138 / 139 MB |
| LoTTE D=128 | 32 | 30.8 | 305.6 | 5,948 / 450 MB |
| LoTTE D=128 | 1 | 31.8 | 299.3 | 366 / 450 MB |

Scratch is the mean of per-round peak allocated bytes less resident bytes.
The batch-size-1 LoTTE control reduces the host path's scratch and retains
most of the throughput gap. Both modes use the same query parameters.
Every result PID, order and score matched across the comparisons.

## Warmed Quora transfer profile

The CUDA activity trace covers one 32-query search at four workers after
warm-up. Counts include selector and query transfers as well as result
copies.

| Trace measure | Host assembly | Device assembly |
|---|---:|---:|
| Device to host bytes | 16,303,964 | 6,548,480 |
| Host to device bytes | 14,196,036 | 4,456,536 |
| Device to device bytes | 27,770,168 | 27,770,168 |
| Runtime stream synchronizations | 368 | 309 |
| Runtime device synchronizations | 2 | 1 |

```bash
OMP_NUM_THREADS=4 .venv/bin/python benchmark/cuda_search_adapter.py quora \
    --compare-shard-assembly --num-threads 4 --rounds 2 --output /tmp/hybrid-quora.json
OMP_NUM_THREADS=4 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output=/tmp/hybrid \
    .venv/bin/python benchmark/cuda_search_adapter.py quora \
    --compare-shard-assembly --num-threads 4 --profile-mode native
```
