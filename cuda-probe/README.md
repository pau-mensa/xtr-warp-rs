# Native backend diagnostic wheel

This independent PyO3 wheel exercises the native CPU searcher, CUDA decoder, fused scorer and centroid scoring without installing the production Python package. It uses the `xtr_warp_rs` Rust library with the legacy Torch feature disabled. The CUDA build embeds compiled PTX and dynamically loads the CUDA driver when requested.

The probe and main extension share the Rust `native-python` bindings.
A main extension built with both `legacy-torch` and `native-python`
also exposes those operations under `xtr_warp.xtr_warp_rs.native`.

Build from the repository root with CUDA Toolkit 13.0+ headers and libclang installed. The device artifact is generated as described in [cuda-kernels](../cuda-kernels/README.md).

```bash
maturin build --manifest-path cuda-probe/Cargo.toml --release --locked --strip --out /tmp/xtr-probe-wheels
uv venv /tmp/xtr-probe-env
uv pip install --python /tmp/xtr-probe-env/bin/python /tmp/xtr-probe-wheels/*.whl
```

A wheel install needs neither the CUDA Toolkit nor Torch. For an explicit CUDA request, driver initialization, unsupported devices and module load failures surface as Python errors. The auto setting uses a compatible CUDA device if one can be initialized and otherwise selects CPU. A decoder retains its native runtime across calls.

A CPU-only wheel can also be built on a host without CUDA development tools.

```bash
maturin build --manifest-path cuda-probe/Cargo.toml --release --locked --no-default-features --strip --out /tmp/xtr-probe-cpu-wheels
```

On CUDA, `DenseScorer.select(queries, sizes, bound, nprobe, t_prime)`
keeps the dense score matrix and centroid prefixes on the GPU. It returns
token-major centroid IDs, probe scores, validity and missing similarities.
Tied scores use ascending centroid ID.

The CUDA wheel also exposes `CudaSearcher(index_path)` for a single GPU.
Its `search` method accepts contiguous float32 NumPy queries of shape
`[tokens, dim]` or `[batch, padded_tokens, dim]`. Selection and packed
scoring run on CUDA, with a Rust host reference reducer for document
scores and top-k. The optional `max_rows_per_query` sets the capacity
limit before candidate buffers are allocated.

`CpuSearcher` reads an existing compacted index into owned native buffers.
It accepts contiguous FP32 NumPy arrays and CPU DLPack producers of shape `[tokens, dim]` or
`[batch, padded_tokens, dim]` and returns one list of (PID, score) pairs
per query. Explicit hyperparameters use the Rust defaults when omitted.

```python
import numpy as np
from xtr_warp_cuda_probe import CpuSearcher

searcher = CpuSearcher(".indices/quora")
queries = np.zeros((2, 32, searcher.dim), dtype=np.float32)
results = searcher.search(queries, top_k=10, num_threads=4)
```

`delete_passages(index_path, passage_ids)` publishes a sorted tombstone
snapshot without loading the postings. Reload the searcher to use that
snapshot or apply the same IDs to the loaded instance with
`update_tombstones(passage_ids)`. Use `compact_index(index_path)` to
remove tombstoned and superseded passages from the on-disk files.

Use `add_from_npy(embeddings_path, index_path)` to append documents and get
their assigned passage IDs, or `update_from_npy(embeddings_path, index_path,
passage_ids)` to replace documents under their existing IDs. Both use the
saved codec and stream the incoming NPY files and existing postings. The
add path updates the cluster threshold and keeps the existing codebook.
Reload a searcher after either operation.

Use `append_centroids(index_path, centroids)` with a float32 NumPy matrix to
extend the codebook with empty posting lists for future additions.

Use `build_from_codec` to build a new index from the same NPY files and
`.doclens.npy` sidecars used by the legacy package. Supply an existing index
for its saved centroids and quantization parameters. The output uses the
standard chunk and compacted file formats, and can be loaded by either
package. The CUDA wheel also accepts `device="cuda:0"`. If a build is
interrupted, rerun it with the same inputs and `resume=True` to continue
from the verified chunk prefix.

```python
from xtr_warp_cuda_probe import CpuSearcher, build_from_codec

build_from_codec("embeddings/", ".indices/quora", "new-index/", num_threads=4)
searcher = CpuSearcher("new-index/")
```

If you have a centroid matrix in an NPY file, `build_from_centroids` fits
the residual codec and builds the index in the same resumable pipeline.
Set `codec_sample_max_tokens` to cap the sample and `seed` to reproduce
sample selection.

To build from embeddings alone, use `build_index(embeddings_path,
index_path, seed=42, num_threads=4)`. It trains centroids using bounded
data and centroid tiles, then fits and applies the codec. With
`device="cuda:0"`, the CUDA wheel uses CUDA for centroid assignment and
residual encoding. Set `cuda_kmeans=True` to also use CUDA for the
k-means distance tiles.

For the CPU centroid experiment, pass `centroid_layout="panels"` at load
time. It prepares 64-centroid FP32 panels, uses AVX-512F when supported, and
has a portable fallback. The contiguous row layout is the default.

```python
from xtr_warp_cuda_probe import PackedDecoder

decoder = PackedDecoder("auto")
assert decoder.decode(bytes([0x12]), 4) == bytes([8, 4])
print(decoder.device)
```

`PackedScorer` uploads a contiguous NumPy packed-residual table once and retains it on the GPU. Its `score(queries, weights, cells, variant="thread")` method accepts contiguous FP32 query rows and codec weights plus selected cells represented by `(start, count, token, centroid_score)` tuples. It returns flat scores, cell offsets, device scratch bytes and CUDA event time for the scoring kernel. D=128 supports both thread and warp variants; the thread variant also supports generic packed dimensions.

`DenseScorer` retains a FP32 centroid table on CUDA. Its `score(queries)`
method accepts host NumPy rows or contiguous FP32 CUDA DLPack producers on
the requested full device ordinal. The CUDA path uses the producer's
device allocation directly and sends the native compute stream to the
producer. The managed capsule remains owned through the ordered result copy,
and is released after completion. Incompatible devices, dtypes and
strides produce errors.

Run the installed-wheel tests from a directory outside the source checkout. Set `XTR_CUDA_PROBE_REQUIRE_GPU=1` to require an actual GPU launch rather than allow CPU fallback. On Linux, the additional driver-error tests simulate absent and older drivers and missing symbols in isolated subprocesses.

```bash
XTR_CUDA_PROBE_REQUIRE_GPU=1 /tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_probe.py
XTR_CUDA_PROBE_REQUIRE_GPU=1 /tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_score.py
XTR_CUDA_PROBE_REQUIRE_GPU=1 /tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_dense.py
/tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_cpu_search.py
/tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_driver_errors.py
cargo test --release --no-default-features --features cuda -- --include-ignored
```

In an environment where CUDA Torch and the probe wheel are both installed,
`XTR_CUDA_PROBE_REQUIRE_GPU=1 python cuda-probe/tests/test_dlpack.py`
checks producer-stream ordering, temporary producer lifetimes, legacy and
versioned capsules, byte offsets and exactly-once deletion on success and
validation errors.

The probe is a migration test package. The main Python package continues to use its existing API through the legacy backend until its search and indexing entry points are migrated.
