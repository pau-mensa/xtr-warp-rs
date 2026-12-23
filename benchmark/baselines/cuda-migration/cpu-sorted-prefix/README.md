# CPU adaptive prefixes and sorted candidate reduction

The selector first sorts the best min(bound, max(nprobe, 128)) global
centroids. It extends an unresolved prefix through the full bound using the
same score/PID ordering. Candidates in each posting list collapse consecutive
equal PIDs directly. Unordered lists, including appended lower IDs after
incremental updates, are sorted and deduplicated. Token maxima and signed
document deltas are merged by linear PID scans, with reused scratch vectors.

## End-to-end throughput

Same first 256 Quora queries and first 32 LoTTE queries as the initial
[native CPU baseline](../native-cpu/README.md), two paired rounds with the
legacy CPU search. Desktop game still running. All 50 TREC-COVID queries
are included as a full-bound retry workload (one round).

| Dataset | Precision | Threads | Previous native QPS | New native QPS | Legacy QPS |
|---|---|---:|---:|---:|---:|
| Quora D=96 | FP32 | 1 | 64.53 | 72.52 | 79.20 |
| Quora D=96 | int8 | 1 | 66.77 | 75.96 | 99.43 |
| Quora D=96 | FP32 | 4 | 249.85 | 284.06 | 295.16 |
| Quora D=96 | int8 | 4 | 259.74 | 295.87 | 361.13 |
| LoTTE D=128 | FP32 | 1 | 2.44 | 4.80 | 1.61 |
| LoTTE D=128 | int8 | 1 | 3.00 | 9.22 | 6.77 |
| LoTTE D=128 | FP32 | 4 | 7.73 | 16.89 | 5.95 |
| LoTTE D=128 | int8 | 4 | 9.02 | 26.85 | 13.23 |
| TREC-COVID D=96 | FP32 | 1 | | 14.20 | 14.65 |
| TREC-COVID D=96 | int8 | 1 | | 15.39 | 23.83 |

All 338 queries in both precisions had identical rankings and scores to the
previous native wheel in a separate direct comparison at four threads.
Rankings, recall and nDCG matched the legacy CPU path, including TREC-COVID.
The long-list LoTTE workload benefits substantially from linear reduction,
while the Quora and TREC-COVID CPU int8 throughput gaps remain.
