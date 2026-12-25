# Public native search throughput

The installed native wheel ran in a Python environment without Torch. The
measurements used the saved D=96 Quora and D=128 LoTTE Lifestyle dev search
indexes. The archived runs supply the previous QPS on the same saved workloads.
CPU measurements compare two warmed rounds using mmap. CUDA measurements compare
three warmed rounds on an RTX 5090 with driver 615.71.09.

## CUDA

| Workload | Previous QPS | Native QPS | Change |
| --- | ---: | ---: | ---: |
| Quora, unfiltered | 953.81 | 728.02 | −23.7% |
| Quora, 10,000 allowed PIDs | 711.65 | 1,245.14 | +75.0% |
| LoTTE, unfiltered | 173.53 | 5.08 | −97.1% |
| LoTTE, 10,000 allowed PIDs | 141.11 | 26.35 | −81.3% |

The public path matched the standalone native reference scores and ordered
top-10 IDs in all four cases. The earlier standalone comparison matched the
previous backend's ranking with a maximum shared-score difference of 0.00000763.
The native CUDA path uses a host document reducer, so workloads with large
posting lists still transfer candidate PIDs and scores to the host.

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
