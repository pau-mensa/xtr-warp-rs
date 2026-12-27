# Native search pre-release benchmarks

The search benchmarks use the `ee01b1e` native release candidate and the
`1694601` control on a Ryzen 9 9950X and an RTX 5090 with driver 615.71.09.
The candidate ran from a stripped Linux wheel without Torch. The FastPlaid
comparison used FastPlaid 1.7.0.2110 and Torch 2.11.0 in a separate environment.

## README comparison

Each engine searched the same saved FP32 query embeddings at k=10. All
indexes used 4-bit residuals and the same document embeddings. The engines
used their own saved indexes. A fresh FastPlaid index for LoTTE Lifestyle dev
took 49.37 seconds to build. Search timing starts after loading and warm-up.

- CPU runs use the same 32 evenly spaced queries per dataset and four search
  workers. XTR-WARP uses mmap and its default int8 CPU scorer. FastPlaid
  uses four search workers with one Torch intra-op thread.
- CUDA and hybrid runs use up to 512 evenly spaced queries per dataset.
  XTR-WARP uses automatic search parameters. FastPlaid uses eight IVF probes
  and a full-score budget of 4,096. XTR-WARP hybrid targets 10% of posting
  rows on CUDA with the rest on CPU. Posting lists stay whole.
- Throughput uses the median of two CPU or three CUDA timed rounds. A
  separate warmed search measures peak RSS and per-process VRAM by sampling
  every 5 ms. Memory numbers include the loaded index, libraries, and
  allocator reservations. The JSON also records the post-load levels.

The [README tables](../../README.md#benchmarks) show throughput and memory.
The CUDA and hybrid runs returned the same ordered passage IDs across all
nine datasets. CPU and CUDA metrics for each engine are in the raw results.

### CUDA retrieval quality

| Dataset | Queries | FastPlaid recall@10 | XTR-WARP recall@10 | FastPlaid nDCG@10 | XTR-WARP nDCG@10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| ArguAna | 512 | 0.713 | 0.729 | 0.483 | 0.508 |
| FiQA | 512 | 0.478 | 0.408 | 0.413 | 0.357 |
| NFCorpus | 323 | 0.176 | 0.172 | 0.367 | 0.359 |
| Quora | 512 | 0.939 | 0.925 | 0.876 | 0.851 |
| SciDocs | 512 | 0.190 | 0.185 | 0.182 | 0.176 |
| SciFact | 300 | 0.861 | 0.835 | 0.743 | 0.721 |
| TREC-COVID | 50 | 0.023 | 0.022 | 0.837 | 0.790 |
| Webis-Touché 2020 | 49 | 0.157 | 0.160 | 0.245 | 0.241 |
| LoTTE Lifestyle dev | 417 | 0.565 | 0.508 | 0.516 | 0.463 |

BEIR uses the cached test qrels and removes a query's own document ID when
present. LoTTE uses the Lifestyle dev search answer passage IDs.

## Compare with `1694601`

The two XTR-WARP builds searched identical index snapshots. CPU cases use up
to 64 evenly spaced queries with four threads and mmap. CUDA cases use all
saved queries and compare automatic or fixed search parameters, with and
without a filter allowing PIDs 0 through 9,999. The fixed settings use
four probes, bound 128, target 8,000, threshold 0.4, candidate budget 256,
and batch size eight.

Every paired run matched ordered PIDs and FP32 score bits, so its recall and
nDCG matched as well. These timings come from a separate run series from
the README comparison.

| Dataset | CPU int8 previous → candidate QPS | CPU FP32 previous → candidate QPS | CUDA auto unfiltered previous → candidate QPS |
| --- | ---: | ---: | ---: |
| Quora | 298.1 → 750.4 | 285.1 → 691.5 | 7,011.0 → 8,324.8 |
| TREC-COVID | 65.0 → 120.8 | 58.9 → 101.5 | 1,764.1 → 2,378.5 |
| LoTTE Lifestyle dev | 31.7 → 42.1 | 18.9 → 21.9 | 1,640.7 → 2,826.6 |

### Fresh-process load and warmed single-query latency

These unfiltered candidate runs use automatic CUDA parameters. The load
measurement includes opening the index and preparing GPU-resident buffers.
The OS file cache was left in its normal state. The first query begins immediately
after load. The percentiles use sequential searches after warming up.

| Dataset | Load (s) | First query (ms) | Latency sample | p50 (ms) | p95 (ms) | p99 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Quora | 0.244 | 1.01 | 128 | 0.193 | 0.337 | 0.659 |
| TREC-COVID | 0.361 | 2.50 | 50 | 2.174 | 2.807 | 2.838 |
| LoTTE Lifestyle dev | 0.446 | 1.56 | 128 | 0.449 | 1.040 | 1.474 |

### Forced low-VRAM search

Each workload uses the same 48 queries with the fixed settings. The 3 MiB
per-device cap forces passage ID range rescans. Each pair matched passage
IDs and score bits. The memory column shows sampled total process VRAM,
including the resident index and allocator reservations.

| Dataset | Filter | Default QPS | 3 MiB cap QPS | Default peak VRAM (GiB) | Capped peak VRAM (GiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Quora | None | 9,595 | 222 | 1.10 | 0.94 |
| Quora | 10,000 PIDs | 8,440 | 243 | 1.10 | 0.94 |
| LoTTE Lifestyle dev | None | 2,878 | 386 | 3.58 | 3.40 |
| LoTTE Lifestyle dev | 10,000 PIDs | 4,522 | 260 | 3.58 | 3.40 |

### Filtered follow-up

Separate processes initially measured slower filtered candidate runs on
LoTTE and TREC-COVID. The follow-up loaded both builds in one process,
warmed both, and used eight pairs with alternating order. All timed ranks
and scores were identical. The initial runs and paired times are in the
raw data.

| Dataset | Settings | Previous QPS | Candidate QPS | Change |
| --- | --- | ---: | ---: | ---: |
| TREC-COVID | automatic | 1,694 | 1,874 | +10.6% |
| TREC-COVID | fixed | 3,828 | 4,214 | +10.1% |
| LoTTE Lifestyle dev | automatic | 3,222 | 3,772 | +17.1% |
| LoTTE Lifestyle dev | fixed | 3,879 | 3,922 | +1.1% |

### Bounded CPU single-thread sample

Single-threaded search uses 16 evenly spaced queries on each of three
datasets and two timed rounds. The main CPU comparison uses four workers.
FastPlaid reached the 150-second time limit on LoTTE.

| Dataset | Queries | FastPlaid QPS | XTR-WARP QPS |
| --- | ---: | ---: | ---: |
| SciFact | 16 | 2.26 | 274.66 |
| Quora | 16 | 8.41 | 191.81 |
| LoTTE Lifestyle dev | 16 | Timed out | 12.81 |

### LoTTE probe sweep

The candidate searched the same 417 queries while increasing the probe
count and scaling the target and candidate budget. The centroid score
threshold and bound use the automatic settings. This is a dev-set
sensitivity check.

| Probes | QPS | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: |
| 4 | 2,150 | 0.508 | 0.463 |
| 8 | 2,113 | 0.527 | 0.483 |
| 12 | 2,168 | 0.535 | 0.490 |
| 16 | 2,073 | 0.542 | 0.497 |
| 24 | 2,068 | 0.554 | 0.504 |
| 32 | 1,818 | 0.554 | 0.506 |

## Index lifecycle

Both backends built the same synthetic snapshot with 1,024 passages and
24,576 embedding rows, then passed add, update, delete, compact, and reload
checks. A separate interrupted metadata publication resumed with unchanged
postings on each backend. Peak disk numbers sample allocated space in the
index directory every 5 ms, counting hard-linked files once.

| Device | Build (s) | Peak index directory (MiB) | Final index (MiB) | Metadata resume (ms) |
| --- | ---: | ---: | ---: | ---: |
| cpu | 0.059 | 2.76 | 2.76 | 19.4 |
| cuda:0 | 0.334 | 2.76 | 2.76 | 16.1 |

A separate run terminated each encoder after the first committed chunk and
resumed the build. Both backends reused that payload byte for byte. Resume
took 0.23 seconds on CPU and 0.41 seconds on CUDA.

### Streamed index creation

The installed CUDA wheel from `62e0238` built Webis-Touché 2020 from six
paired NPY files with 382,545 documents and 56,058,010 FP32 token embeddings
of dimension 96 (20.05 GiB). Each build ran in a fresh process against a
fresh output directory, using the same source order, seed 42, four K-means
iterations, 4-bit residuals, and the default chunk and batch sizes.

- **Disk path** passes a directory containing only the six NPY pairs
  directly to `create()`.
- **Memory-mapped arrays** uses `np.load(..., mmap_mode="r")` for each matrix,
  splits it into per-document views at the cumulative document lengths, and
  passes that list to `create()`.
- **In-memory arrays** uses the same split with eager `np.load()`.

The README shows medians of two runs per input mode. The `create()` column
starts after input preparation. The total starts before opening the input so
it includes NumPy loading and splitting where applicable. Linux
`getrusage()` records peak RSS, including resident mapped pages. NVML
samples per-process VRAM every 5 ms. The runs used normal OS file caching.

## Release checks

- Both Linux distributions imported without Torch and ran CPU search on all
  five Python versions. The Python 3.13 CPU and CUDA wheels each passed 74
  tests in a container without a CUDA driver. CUDA cases skipped there.
- On the RTX 5090, the installed CUDA wheel passed 110 tests and five live
  DLPack checks. All 15 live Rust CUDA cases and 35 CPU Rust cases passed.
  Compute Sanitizer memcheck and synccheck each reported zero errors in the
  filtered tiny-workspace and aligned residual scorer fixtures.
- The candidate wheel passed both shard orders on two NVIDIA L4s with driver
  620.70.10 and peer access unavailable in either direction. The fixture
  covers automatic sizing and a forced 9,744-byte workspace cap.
- An Nsight Systems capture of eight warmed LoTTE queries recorded 149
  kernel launches, one 131,072-byte query upload, and one 1,280-byte result
  readback.
- Windows wheel tests exposed a flush failure during index creation.
  Commit `62e0238` opens staged files with write access on Windows before
  flushing them. The [build-only release workflow](https://github.com/pau-mensa/xtr-warp-rs/actions/runs/52129342131)
  checks the corrected build.

## Reproduce

Run [release_search.py](../release_search.py) with the installed wheel and
the saved embedding caches. The runner needs `psutil`, and the CUDA and
hybrid cases also need `nvidia-ml-py`. Use a separate environment containing
FastPlaid and Torch for the comparison engine. Keep the saved indexes in
their respective engine formats.

```bash
python benchmark/release_search.py quora .indices/quora /tmp/quora-cpu.json \
  --device cpu --threads 4 --queries 32 --rounds 2 --quality
python benchmark/release_search.py quora .indices/quora /tmp/quora-cuda.json \
  --device cuda:0 --queries 512 --quality
python benchmark/release_search.py quora .indices/quora /tmp/quora-hybrid.json \
  --device hybrid --threads 4 --queries 512 --quality
python benchmark/release_search.py quora /path/to/fastplaid/quora /tmp/quora-fastplaid.json \
  --engine fast-plaid --device cuda:0 --queries 512 --quality
```

[Raw benchmark results](pre-release-ee01b1e.json)
