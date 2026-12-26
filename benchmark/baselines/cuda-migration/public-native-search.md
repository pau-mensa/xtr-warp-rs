# Public native search throughput

The installed native wheel ran in a Python environment without Torch. The
measurements used the saved D=96 Quora and D=128 LoTTE Lifestyle dev search
indexes. The archived runs supply the previous QPS on the same saved workloads.
CPU measurements compare two warmed rounds using mmap. CUDA measurements compare
three warmed rounds on an RTX 5090 with driver 615.71.09.

## CUDA search with device document reduction

The same saved workload ran with on-device posting maxima and top-k.
Only the ranked results are copied back. A separate comparison against the
installed host-reduction wheel returned identical scores and ordered IDs in
all four workloads.

| Workload | Archived control QPS | Host reduction QPS | Device reduction QPS |
| --- | ---: | ---: | ---: |
| Quora, unfiltered | 953.81 | 728.02 | 6,930.38 |
| Quora, 10,000 allowed PIDs | 711.65 | 1,245.14 | 6,706.83 |
| LoTTE, unfiltered | 173.53 | 5.08 | 1,651.91 |
| LoTTE, 10,000 allowed PIDs | 141.11 | 26.35 | 3,675.58 |

[Device reduction runs](public-device-search.json)

The installed wheel also ran three warmed rounds over the complete saved query
sets with the same search options.

| Workload | Queries | Sustained QPS |
| --- | ---: | ---: |
| Quora, unfiltered | 10,000 | 3,955.14 |
| Quora, 10,000 allowed PIDs | 10,000 | 4,117.73 |
| LoTTE, unfiltered | 417 | 993.45 |
| LoTTE, 10,000 allowed PIDs | 417 | 2,705.83 |

Nsight Systems captured one 131,072-byte query upload and one 1,280-byte
ranked-results readback for a warmed batch of eight unfiltered LoTTE queries
at k=10. Index loading and warm-up were outside the capture range.

[Full query-set runs](public-device-sustained.json)

### Automatic CUDA workspace sizing

The previous and updated wheels returned identical ordered PIDs and scores
across the saved query sets on an RTX 5090. These are medians of three timed
rounds after a 32-query warm-up, using the same options as the sustained run.

| Workload | Previous QPS | Automatic workspace QPS |
| --- | ---: | ---: |
| Quora, unfiltered | 7,062 | 7,383 |
| Quora, 10,000 allowed PIDs | 7,062 | 7,372 |
| LoTTE, unfiltered | 1,430 | 1,485 |
| LoTTE, 10,000 allowed PIDs | 4,047 | 4,213 |

On the first 48 Quora queries, a 3 MiB scratch cap forced passage ID range
rescans and returned identical results. Unfiltered throughput went from
7,429 to 263 QPS. Filtered throughput went from 7,104 to 271 QPS.

## Archived CUDA search with host document reduction

| Workload | Previous QPS | Native QPS | Change |
| --- | ---: | ---: | ---: |
| Quora, unfiltered | 953.81 | 728.02 | −23.7% |
| Quora, 10,000 allowed PIDs | 711.65 | 1,245.14 | +75.0% |
| LoTTE, unfiltered | 173.53 | 5.08 | −97.1% |
| LoTTE, 10,000 allowed PIDs | 141.11 | 26.35 | −81.3% |

The public path matched the standalone native reference scores and ordered
top-10 IDs in all four cases. The earlier standalone comparison matched the
previous backend's ranking with a maximum shared-score difference of 0.00000763.
This implementation copied candidate PIDs and scores to a host document
reducer, with transfer and merge costs growing with the posting lists.

[Public CUDA runs](public-native-search.json) · [Archived CUDA control](owned-cuda-search/saved-queries.json)

## CPU

| Dataset and residual precision | Threads | Previous QPS | Native QPS | Change |
| --- | ---: | ---: | ---: | ---: |
| Quora FP32 | 1 | 80.67 | 72.03 | −10.7% |
| Quora int8 | 1 | 102.85 | 75.32 | −26.8% |
| Quora FP32 | 4 | 294.71 | 284.08 | −3.6% |
| Quora int8 | 4 | 357.92 | 297.47 | −16.9% |
| LoTTE FP32 | 1 | 1.63 | 4.94 | +203.9% |
| LoTTE int8 | 1 | 6.60 | 9.22 | +39.7% |
| LoTTE FP32 | 4 | 5.98 | 17.38 | +190.7% |
| LoTTE int8 | 4 | 14.31 | 27.50 | +92.1% |

The public mmap and native owned searches matched rankings and scores for every
run. Recall and nDCG matched the archived CPU control in both precisions on both
datasets.

[Public Quora CPU runs](public-native-cpu-quora.json) · [Public LoTTE CPU runs](public-native-cpu-lotte.json) · [Archived CPU controls](native-cpu/README.md)
