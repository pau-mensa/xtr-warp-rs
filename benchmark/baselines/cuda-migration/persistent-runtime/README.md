# Loaded-index runtime ownership, 2026-12-23

A loaded index now lazily retains one primary CUDA context and embedded module per native device ordinal. Native scoring, reduction, selection and dense operations share cached function handles. A failed initialization is not inserted into the cache. Native stream-pool wrappers are also reused per device and role (scoring device or shard), replacing the pool when the configured stream count changes. Disabled native stages still use the legacy paths. The index retains its small centroid-size tensor on the scoring device and lazily caches the Rayon worker pool, replacing it when the requested thread count changes. Loading a CPU or legacy-only index needs no native CUDA driver initialization.

The index owns these resources until reload or free. Search requests clone function, stream-pool and worker-pool handles where required; completion events keep the device executable and foreign tensor owners alive through their final launch. This is the first runtime ownership migration; reusable candidate workspaces, pinned staging and detailed per-device allocation planning remain to be implemented.

A device-level test races two cache accesses, verifies they reuse the same runtime and function, tests an invalid function lookup, verifies distinct loaded caches, and checks reuse, disablement and resizing of stream pools. All 89 Python tests passed with all native stages enabled, including repeated searches, changed stream/thread counts, filtering, hybrid placement, reload and compaction. The default configuration passed all 84 original Python tests. All 11 ordinary Rust tests and ten explicit GPU tests passed.

The warmed Quora 32-query batch profile (`--compare-batch --profile-mode native`) shows the change in API calls relative to the preceding implementation. A concurrent GPU workload affected durations; the call counts demonstrate reuse.

| CUDA API | Before | After |
|---|---:|---:|
| `cuModuleLoadData` | 3 | 0 |
| `cuModuleUnload` | 3 | 0 |
| `cudaMemcpyAsync` | 229 | 228 |
| `cudaStreamSynchronize` | 12 | 11 |
| `cudaDeviceSynchronize` | 1 | 1 |

The profile excludes the first native request, as the module is now initialized lazily by the loaded index during warm-up. The removed copy/synchronization is the formerly repeated upload of centroid posting sizes.

```bash
make build-cuda
OMP_NUM_THREADS=4 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
    --capture-range=cudaProfilerApi --capture-range-end=stop --output=runtime-reuse \
    .venv/bin/python benchmark/cuda_search_adapter.py quora --compare-batch --profile-mode native
nsys stats --report cuda_api_sum --format csv runtime-reuse.nsys-rep
```
