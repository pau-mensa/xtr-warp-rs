<div align="center">
  <h1>Warp</h1>
  <p align="center">
    <img src="assets/logo.png" alt="Warp Logo" width="400">
  </p>
</div>
<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-blue.svg" alt="Python Versions">
  <img src="https://github.com/pau-mensa/xtr-warp-rs/actions/workflows/ci.yml/badge.svg" alt="CI Status">
  <img src="https://img.shields.io/badge/Platform-Ubuntu%7C%20macOS%20%7C%20Windows-lightgrey" alt="Platform">
  <img src="https://img.shields.io/badge/License-MIT-green.svg" alt="MIT License">
  <a href="https://github.com/rust-lang/rust"><img src="https://img.shields.io/badge/rust-%23000000.svg?style=for-the-badge&logo=rust&logoColor=white" alt="rust"></a>
  <a href="https://github.com/pyo3"><img src="https://img.shields.io/badge/PyO₃-%23000000.svg?style=for-the-badge&logo=rust&logoColor=white" alt="PyO₃"></a>
</p>
<div align="center">
    Decompression-free multi-vector retrieval
</div>

&nbsp;

## ⭐️ Overview

xtr-warp-rs implements [WARP](https://arxiv.org/abs/2501.17788) for multi-vector
retrieval. It selects centroid posting lists per query token and scores packed
residuals directly before merging document scores.

The native Rust search engine runs on CPU or CUDA. Indexes can be memory-mapped
on CPU, loaded on one GPU, or sharded across GPUs and RAM. The wheels run with
NumPy and support CUDA tensor input through DLPack.

The latest [search benchmarks](#benchmarks) cover nine datasets, including
LoTTE Lifestyle with 42.6 million embeddings.

&nbsp;

## Installation

```bash
uv pip install xtr-warp-rs
```

The CPU wheel runs on systems without a CUDA driver. The Linux CUDA wheel is
distributed as `xtr-warp-rs-cuda` and exposes the same `xtr_warp` Python module.
Use one of these distributions per environment. CUDA search requires an NVIDIA
driver compatible with CUDA 13 and a GPU with compute capability 8.0 or newer.

Linux and Windows wheels ship together. The release workflow's optional
`macos` target builds and tests the macOS ARM64 CPU wheels for Python
3.10–3.14 on one runner, with its own publishing step.

### Build from Source

**Install Rust:**

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

**Install `uv`:**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# or
pip install uv
```

**Clone and build the repo:**

```bash
git clone git@github.com:pau-mensa/xtr-warp-rs.git
cd xtr-warp-rs
make install
```

To build the CUDA extension, install the CUDA 13 development components and
Clang, set `CUDA_TOOLKIT_PATH` to the toolkit location, and run `make install-gpu`.
The extension ships with embedded PTX. See `scripts/build_cuda_kernels.sh` for
rebuilding it with the pinned Rust CUDA toolchain.
On a CUDA host, run `XTR_WARP_TEST_CUDA=1 make test` to include the live
DLPack, scorer, and decoder checks.

## ⚡️ Quick Start

```python
import numpy as np
from xtr_warp import XTRWarp

idx = XTRWarp(index="my_index")
embedding_dim = 128
rng = np.random.default_rng(42)


def embeddings(*shape):
    return rng.standard_normal(shape, dtype=np.float32)


# 1. Create the index with document metadata
metadata = [
    {"category": "science", "year": 2024, "tags": ["ml", "search"]},
    {"category": "history", "year": 2023, "tags": ["medieval"]},
    # ... one dict per document
]
idx.create(
    embeddings_source=[embeddings(300, embedding_dim) for _ in metadata],
    device="cpu",
    metadata=metadata,
)
idx.load(device="cpu", dtype=np.float32)

# 2. Search (returns list of lists of (passage_id, score) tuples)
results = idx.search(queries_embeddings=embeddings(2, 50, embedding_dim), top_k=10)

# 3. Filter by metadata, then search only matching documents
subset = idx.filter("category = ? AND year >= ?", ["science", 2024])
results = idx.search(queries_embeddings=embeddings(2, 50, embedding_dim), top_k=10, subset=subset)

# 4. Incremental mutations (metadata can be attached to new documents too)
new_ids = idx.add([embeddings(200, embedding_dim)], metadata=[{"category": "art", "year": 2025}])
idx.update(passage_ids=[1], embeddings_source=[embeddings(200, embedding_dim)])
idx.delete(passage_ids=[0])

# 5. Searches immediately reflect all changes
results = idx.search(queries_embeddings=embeddings(2, 50, embedding_dim), top_k=10)

# 6. Compact when convenient
idx.compact()
```

### CUDA search workspace

CUDA search checks free memory on every participating GPU before allocating
retrieval scratch. It can shrink query batches, score fewer tokens at a time,
and rescan postings in disjoint passage ID ranges. Each range sees every query
token and shard before CUDA merges the results. This preserves the requested
probes, ranking, and top-k. Rescans can increase latency.

Automatic sizing is the default. Pass `cuda_workspace_bytes=64 * 1024**2` to
`idx.search()` to cap retrieval scratch at 64 MiB per device. The index and
any prepared CUDA query tensors occupy separate memory. When even the smallest
partition cannot fit, search reports the required bytes and available budget
for the limiting device.

&nbsp;

## Benchmarks

Measured on a Ryzen 9 9950X and an RTX 5090 using saved 4-bit indexes, the same
FP32 query embeddings for both engines, and top-k of 10. Throughput is the
median of warmed runs. Peak RSS and VRAM are sampled per process during a
separate search pass and include resident index memory.

### CPU search

Both engines used four CPU workers on the same 32 evenly spaced queries per
dataset. XTR-WARP used memory mapping and its default int8 residual scorer.
The median per-dataset reduction in peak RSS was **92%** relative to FastPlaid.

| Dataset (passages) | FastPlaid QPS | XTR-WARP QPS | FastPlaid peak RSS (GiB) | XTR-WARP peak RSS (GiB) |
| --- | ---: | ---: | ---: | ---: |
| ArguAna (8,674) | 5.7 | 706.2 | 2.88 | 0.18 |
| FiQA (57,638) | 6.4 | 825.4 | 3.04 | 0.33 |
| NFCorpus (3,633) | 11.2 | 2,090.1 | 1.75 | 0.14 |
| Quora (522,931) | 24.3 | 695.0 | 1.89 | 0.34 |
| SciDocs (25,657) | 6.5 | 545.0 | 3.17 | 0.28 |
| SciFact (5,183) | 7.9 | 1,038.1 | 1.96 | 0.16 |
| TREC-COVID (171,332) | 2.9 | 121.6 | 8.77 | 0.82 |
| Webis-Touché 2020 (382,545) | 3.4 | 355.9 | 7.89 | 0.44 |
| LoTTE Lifestyle dev (268,893) | 1.0 | 39.7 | 15.70 | 0.61 |

### CUDA and hybrid search

Hybrid places approximately 10% of the postings on CUDA and the rest in RAM.
It reduced peak VRAM by a median of **52%** and retained a median of **7%**
of pure-CUDA throughput across the nine datasets. Ordered passage IDs
matched pure CUDA on every dataset.

| Dataset (passages) | Queries | FastPlaid CUDA QPS | XTR-WARP CUDA QPS | XTR-WARP hybrid QPS | FastPlaid CUDA GiB | XTR-WARP CUDA GiB | XTR-WARP hybrid GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ArguAna (8,674) | 512 | 259 | 14,488 | 1,171 | 2.60 | 0.90 | 0.53 |
| FiQA (57,638) | 512 | 176 | 14,971 | 999 | 3.33 | 1.22 | 0.56 |
| NFCorpus (3,633) | 323 | 443 | 32,856 | 1,719 | 1.10 | 0.87 | 0.53 |
| Quora (522,931) | 512 | 389 | 9,421 | 792 | 1.71 | 1.31 | 0.63 |
| SciDocs (25,657) | 512 | 242 | 11,732 | 693 | 2.63 | 1.10 | 0.56 |
| SciFact (5,183) | 300 | 328 | 19,951 | 1,753 | 1.48 | 0.87 | 0.53 |
| TREC-COVID (171,332) | 50 | 82 | 2,389 | 129 | 11.07 | 2.39 | 0.73 |
| Webis-Touché 2020 (382,545) | 49 | 96 | 6,306 | 292 | 7.62 | 3.83 | 0.89 |
| LoTTE Lifestyle dev (268,893) | 417 | 17 | 2,100 | 472 | 13.04 | 3.74 | 0.87 |

These comparisons use each engine's search settings and independently built
indexes. Retrieval quality varies by workload. For example, on LoTTE
Lifestyle the XTR-WARP CUDA run scored 0.463 nDCG@10 and FastPlaid scored
0.516. The report includes all quality metrics, the bounded single-thread
sample, tail latency, and forced low-VRAM results.
[Benchmark report](benchmark/baselines/pre-release-ee01b1e.md)

### Streaming index creation

When embeddings are already on disk, pass their path to `create()`. WARP
reads and compresses the rows in batches, avoids making a temporary copy of
the embeddings, and can resume from completed chunks. If your encoder
returns arrays, using this option requires writing paired embedding and
document-length files first.

On Webis-Touché 2020 (382,545 documents, 56.1 million token embeddings),
passing a disk path used about **90% less peak host RAM** than either
NumPy input mode. Peak VRAM was **3.64 GiB** in all runs because all three
modes share the same GPU training and compression batches.

| Embedding input | `create()` (s) | From cached files (s) | Peak RSS (GiB) | Peak VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Disk path | 77.5 | 77.5 | 2.36 | 3.64 |
| Memory-mapped NumPy arrays | 70.7 | 71.7 | 22.59 | 3.64 |
| In-memory NumPy arrays | 74.2 | 81.0 | 22.42 | 3.64 |

The disk build took a few seconds longer than passing arrays that were
already loaded or mapped. Starting from the cached files, its total time
fell between the two NumPy workflows. Build time will vary with storage
speed and caching. The NumPy modes stage a temporary copy and their peak RSS
includes any resident input pages.
[Benchmark method and raw results](benchmark/baselines/pre-release-ee01b1e.md#streamed-index-creation)

### Residual compression (`nbits={1, 2, 4}` & `CapCodec`)

XTR-WARP supports 1-bit, 2-bit, and 4-bit residual quantization end-to-end on
CPU and CUDA (including Stage-2 packed exact refinement, incremental mutations,
compaction, filtering, and sharding). With `codec="auto"` (default), 4-bit uses
the standard element-wise codec while 1-bit and 2-bit use the Householder
pole-aligned **Spherical-Cap codec (`CapCodec`)**, which stores `[alpha_u8, s_u8]`
per token (`18 B/tok` at 1-bit and `34 B/tok` at 2-bit for `D=128`) and omits
the Stage-2 inverse-norm scale table because reconstructed vectors already have
exact unit norm.

Measured on an RTX 5090 (batch 128, `probe_weighting="rq2"`, `t_prime=2000`):

| Dataset | Codec (`nbits`) | Resident index (MB) | `p=4` nDCG@10 | `p=4+R64` nDCG@10 | `p=16` nDCG@10 | `p=4+R64` QPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| NFCorpus (`D=96`, 0.85M tok) | `standard` (`nbits=4`) | 47.8 | 0.3729 | 0.3724 | 0.3701 | 12,042 |
| NFCorpus (`D=96`, 0.85M tok) | `cap` (`nbits=2`) | 28.9 | 0.3664 | 0.3703 | 0.3675 | 13,679 |
| NFCorpus (`D=96`, 0.85M tok) | `cap` (`nbits=2`, `dim_scales`) | 28.9 | 0.3667 | 0.3706 | 0.3690 | 13,862 |
| NFCorpus (`D=96`, 0.85M tok) | `standard` (`nbits=2`) | 27.2 | 0.3639 | 0.3656 | 0.3481 | 14,770 |
| NFCorpus (`D=96`, 0.85M tok) | `cap` (`nbits=1`) | 18.7 | 0.3607 | 0.3578 | 0.3630 | 14,552 |
| FiQA (`D=96`, 7.31M tok) | `standard` (`nbits=4`) | 393.4 | 0.3412 | 0.3952 | 0.3500 | 8,979 |
| FiQA (`D=96`, 7.31M tok) | `cap` (`nbits=2`) | 232.5 | 0.3373 | 0.3906 | 0.3503 | 9,567 |
| FiQA (`D=96`, 7.31M tok) | `standard` (`nbits=2`) | 217.9 | 0.3280 | 0.3920 | 0.3417 | 9,788 |
| FiQA (`D=96`, 7.31M tok) | `cap` (`nbits=1`) | 144.8 | 0.3295 | 0.3856 | 0.3406 | 9,871 |
| LoTTE shard 0 (`D=128`, 10.8M tok) | `standard` (`nbits=4`) | 750.5 | — | — | — | 7,300+ |
| LoTTE shard 0 (`D=128`, 10.8M tok) | `cap` (`nbits=2`) | 427.0 | — | — | — | 7,861 |
| LoTTE shard 0 (`D=128`, 10.8M tok) | `cap` (`nbits=1`) | 254.5 | — | — | — | 8,565 |

Nibble-grouped 16-entry LUTs accelerate CPU SIMD `nbits={1, 2}` by **+20% to +358%**
(up to 4.6× on `D=128` 1-bit) and CUDA `nbits=1` by **+3% to +15%** across all
corpus sizes; on CUDA `nbits=2`, nibble LUTs activate automatically when average
posting length is at least 256 rows/centroid (`+6.5%` on LoTTE `D=128`, avoiding
shared-memory staging overhead on shorter lists).

## Usage

### Automatic Hyperparameter Optimization

When search parameters are set to `None`, xtr-warp-rs automatically optimizes them based on index metadata and query characteristics. The optimization considers:

- **Index density** (`num_embeddings / num_partitions`): Determines how many embeddings are distributed across clusters
- **Corpus statistics**: Including total embeddings, number of partitions, and average document length
- **Query characteristics**: Number of tokens and desired `top_k` results
- **Dataset properties**: Dense vs sparse distributions, long vs short queries

The optimizer balances recall/accuracy against latency by adjusting parameters like `nprobe` (more probes for dense corpora or long queries), `bound` (larger for high partition counts), `t_prime` (adaptive based on corpus density and query length), and `max_candidates` (scaled with expected candidates).

### Search

```python
Parameter                   Default     Description
nprobe                      None        Number of centroids probed per query token (e.g 8)
bound                       None        Centroids considered before selecting top nprobe (e.g 128)
t_prime                     None        Missing-token penalty (larger = harsher, smaller = more forgiving) (e.g 5000)
centroid_score_threshold    None        Per-token filter to skip weak tokens, from 0 to 1 (e.g 0.5)
max_candidates              None        Cap on document candidates before final selection (e.g 64000)
batch_size                  8192        Upper bound on queries per CUDA centroid scoring batch
num_threads                 1           Upper bound for CPU parallelism during search (not used on CUDA)
subset                      None        List of passage IDs to restrict search to (from filter())
cuda_streams                None        Accepted for compatibility and ignored by native search
cuda_workspace_bytes        None        Optional per-device limit on CUDA retrieval scratch, in bytes
refine_candidates           None        Optional Stage-2 packed exact MaxSim shortlist depth (e.g. 64; 0/None disables)
probe_weighting             "rq2"       Per-token Stage-1 probe weighting ("rq2" or "uniform")
stage1_skip_frac            0.0         Fraction of lowest-r_q tokens skipped in Stage 1 when Stage-2 refinement is active
```

CPU search uses int8 residual lookup tables by default. Set
`XTR_WARP_INT8=0` for FP32 residual scoring when comparing precision or
investigating close rankings. This setting does not affect CUDA search.

### Indexing

The `create()` method accepts embeddings from multiple sources:

- **In-memory**: `list[np.ndarray]` or `np.ndarray` - embeddings already loaded in memory
- **Path-based**: `str` or `Path` - path to a directory or file containing `.npy` embeddings (enables streaming)

```python
Parameter                  Default     Description
embeddings_source          required    Source of document embeddings (see above)
device                     required    Device to use for index creation (e.g., "cpu", "cuda")
kmeans_niters              4           K-means iterations for clustering
max_points_per_centroid    256         Maximum points per centroid during K-means
nbits                      4           Residual quantization bits per coordinate: 1, 2, or 4
codec                      "auto"      Residual codec: "auto" ("cap" for nbits <= 2, "standard" for nbits == 4), "cap", or "standard"
residual_dim_scales        False       Persist per-coordinate residual std scaling (residual_dim_scales.npy), folded into query LUTs
angular_kmeans             "auto"      Build-time Decoupled Angular Tangent K-Means ("auto" when ||mu_D|| >= 0.75, "always", or "never")
polar_prune                False       Self-controlling Polar-Core Document Token Pruning (alpha_thresh=0.988, max_drop_frac=0.25)
n_samples_kmeans           None        Samples for K-means clustering
seed                       42          Random seed for reproducibility
use_triton_kmeans          None        Accepted for compatibility. The device selects the native K-means backend
metadata                   None        List of dicts (one per document) for metadata filtering
indexing_chunk_size        256         Documents per index chunk and restart checkpoint
compression_batch_size     32768       Maximum embedding rows per compression batch
kmeans_sample_max_bytes    2 GiB       Maximum size of the FP32 K-means sample
codec_sample_max_tokens    1000000     Maximum sampled embedding rows for residual quantization
resume                     False       Resume an interrupted disk-backed build from completed chunk checkpoints
```

> [!IMPORTANT]
> Highly recommended to build the index using `cuda` devices. For a large corpus using `cpu` can take forever.

> [!NOTE]
> When using path-based inputs, embeddings files must be 2D tensors (not 3D padded tensors) with accompanying `.doclens.npy` sidecars. See the streaming subsection below for format details.

#### Streaming from Disk

Pass a directory or a single `.npy` file to read embeddings from disk in bounded
batches. You can write batches as your encoder produces them, then release them
from RAM. The build reopens the source for training and compression, so it needs
read access to the files throughout. Keep them available if you want to resume
an interrupted build.

`indexing_chunk_size` controls checkpoint granularity. Tune
`compression_batch_size` and the training sample limits to adjust working
memory. A source file can span many indexing chunks.

```python
from xtr_warp import XTRWarp

index = XTRWarp(index="index").create(
    embeddings_source="/path/to/embeddings",
    device="cuda",
)
index.load(device="cpu")
```

Use a dedicated output directory for the index. A fresh build removes existing
NPY, JSON and DuckDB files there. Keep source embeddings outside that directory.

Each `.npy` file must contain a two-dimensional array of token embeddings.
Its matching `.doclens.npy` file holds the document lengths as integers.
The lengths must sum to the number of embedding rows. Use a numeric suffix
on each pair to preserve document order.

Example structure:
```
/path/to/embeddings/
├── embeddings_0.npy          # Shape: [total_tokens, 128]
├── embeddings_0.doclens.npy  # Shape: [num_docs], sum(doclens) = total_tokens
├── embeddings_1.npy
├── embeddings_1.doclens.npy
...
```

#### Resuming an Interrupted Build

Index creation from a disk-backed embedding source is resumable. During creation,
WARP saves its build state and marks each completed compression chunk atomically. If
the process is interrupted, call `create()` again with the same source and build
parameters, adding `resume=True`:

```python
from xtr_warp import XTRWarp

index = XTRWarp(index="index")
create_options = {
    "embeddings_source": "/path/to/embeddings",
    "device": "cuda",
    "indexing_chunk_size": 256,
    "compression_batch_size": 32_768,
}

# Initial build
index.create(**create_options)

# If the initial build is interrupted, restart the process and resume it
index = XTRWarp(index="index")
index.create(**create_options, resume=True)
```

The resumed build reuses saved centroids, residual-codec state, and the contiguous
prefix of completed chunks; an incomplete chunk is encoded again. Resuming requires
the original disk source and identical build parameters. WARP rejects changed inputs
or settings rather than combining incompatible checkpoints. It also rejects
`resume=True` for in-memory embeddings and for an already completed index.

### Loading

To help with memory management the API also exposes the `load` and `free` methods, which, as the name implies, load and free the index from memory respectively.

```python
Parameter                 Default        Description
device                    "auto"         Where to load the index. Accepts a single device str ("cpu", "cuda", "cuda:0", "auto"), a list[str] (auto-computed shard ratios filling accelerator VRAM first), or a dict[str, float] mapping each device to an explicit ratio
dtype                     np.float32  Query precision. The native search engines store centroid scores in FP32.
mmap                      True           Whether or not to load the large tensors ("codes" and "residuals") using memory mapping. Applied to CPU shards only when sharding is enabled
```

### Device placement

Pass a single device to `load()` for CPU or single-GPU search. Pass a list of
devices for automatic sharding based on available memory, or give each device
a share explicitly.

```python
idx.load({"cuda:0": 0.1, "cpu": 0.9})
```

The shares apply to posting rows and are rounded to whole posting lists.
Use `recommend_device_map(devices)` to propose a placement and
`estimate_index_memory()` to inspect estimated resident memory.
[CUDA workspace sizing](#cuda-search-workspace) describes how search uses
the free VRAM after loading.

### Index Mutability

WARP supports incremental index mutations without requiring a full rebuild. Documents can be added, updated, or deleted after the initial `create()` call, and all changes are immediately reflected in search results.

#### How it works

- **Deletions** are O(1) tombstone operations: passage IDs are written to a `deleted_pids.npy` file and filtered out at search time. No data is physically removed until compaction runs.
- **Additions** encode new embeddings into chunks and incrementally merge them into the existing compacted structures. Only the new chunks are processed — old data is left untouched. Small additions (< 2,000 documents) are coalesced into the last chunk to avoid file fragmentation.
- **Updates** combine both: the old passage IDs are tombstoned and the replacement embeddings are encoded with the same IDs, so the document identity is preserved.
- **Compaction** physically removes tombstoned data by rewriting chunks, pruning empty centroids, rebuilding the compacted layout, and recalibrating internal thresholds.

After each `add()`, the engine also checks for *outlier* embeddings (those far from any existing centroid). If enough outliers are found, it runs K-means on them and expands the centroid codebook, keeping cluster quality stable as the distribution shifts. The outlier detection threshold is recalibrated via a weighted average so it adapts to the evolving data.

> [!WARNING]
> If your index keeps growing with updates and you created the index with less than **3k docs** consider rebuilding when you have at least **3k docs** or when the initial size you used for indexing is less than **50%** of the total size of the index. Retrieval metrics can degrade otherwise due to a bad initialization of the centroids.

#### Delete

```python
xtr_warp.delete(passage_ids=[0, 3, 7])
```

```python
Parameter                   Default     Description
passage_ids                 required    List of passage IDs to mark as deleted
compact_threshold           0.2         Fraction of deleted passages that triggers auto-compaction. Set to None to disable
```

When the ratio of tombstoned passages exceeds `compact_threshold`, compaction runs automatically.

#### Add

```python
new_ids = xtr_warp.add(
    embeddings_source=[embeddings(200, 128) for _ in range(10)],
)
```

```python
Parameter                   Default     Description
embeddings_source           required    New document embeddings (same formats as create)
reload                      True        Auto-reload index after mutation so searches reflect the new data
min_outliers                50          Minimum outlier count to trigger centroid expansion
max_growth_rate             0.1         Maximum ratio of new centroids relative to current codebook size
max_points_per_centroid     256         Points per centroid for expansion K-means
metadata                    None        List of dicts (one per new document) for metadata filtering
```

Returns the list of newly assigned passage IDs.

Both CPU and CUDA builds use the native encoder and staged publication for
`add` and `update` with NPY disk sources.

#### Update

```python
xtr_warp.update(
    passage_ids=[0, 1],
    embeddings_source=[embeddings(200, 128), embeddings(150, 128)],
)
```

```python
Parameter                   Default     Description
passage_ids                 required    IDs of passages to replace
embeddings_source           required    Replacement embeddings (one per passage ID)
reload                      True        Auto-reload index after mutation
```

#### Compact

```python
xtr_warp.compact()
```

```python
Parameter                   Default     Description
reload                      True        Auto-reload index after compaction
```

Compaction rewrites all chunks to exclude deleted passages, prunes centroids that no longer have any assigned embeddings, rebuilds the centroid-sorted layout, and recalibrates the cluster threshold and average residual. Use it after a batch of deletions or updates to reclaim disk space and keep the index tight.

### Metadata Filtering

WARP supports document-level metadata filtering backed by [DuckDB](https://duckdb.org/). Metadata is stored as a DuckDB database alongside the index. Column types are inferred automatically from Python objects: scalars, lists, dicts (structs), and nested combinations are all supported.

`filter()` accepts a SQL WHERE clause fragment with `?` parameter placeholders. The full [DuckDB function set](https://duckdb.org/docs/sql/functions/overview) is available:

```python
idx.filter("category = ?", ["science"])                                      # equality
idx.filter("year >= ?", [2024])                                              # range
idx.filter("author.org = ?", ["ACME"])                                       # struct access
idx.filter("list_contains(tags, ?)", ["ml"])                                 # list operations
idx.filter("category = ? AND year >= ?", ["science", 2024])                  # combined
idx.filter("len(list_filter(sections, x -> x.word_count > 500)) > 0")       # lambdas
```

```python
Parameter                   Default     Description
condition                   required    SQL WHERE clause fragment (e.g. "category = ? AND year > ?")
parameters                  None        Values for ? placeholders in condition
```

Metadata is automatically kept in sync with index mutations: `delete()` and `compact()` remove metadata for deleted passages, and documents with different attribute sets coexist (missing fields are stored as `NULL`).

&nbsp;

## Citation

You can cite **xtr-warp-rs** in your work as follows:

```bibtex
@software{xtrwarprs,
  author = {Montserrat, Pau},
  title = {WARP: The Multi-Vector Search Engine To Rule Them All},
  year = {2025},
  url = {https://github.com/pau-mensa/xtr-warp-rs}
}
```

And for WARP (arXiv entry):

```bibtex
@misc{warp2025,
  title = {WARP: An Efficient Engine for Multi-Vector Retrieval},
  author = {Scheerer, Jan-Luca and Zaharia, Matei and Potts, Christopher and Alonso, Gustavo and Khattab, Omar},
  year = {2025},
  eprint = {2501.17788},
  archivePrefix = {arXiv},
  primaryClass = {cs.IR},
  url = {https://arxiv.org/abs/2501.17788}
}
```

## Contributing

This is an active in development project. Contributions are welcome, particularly in:
- Multi-gpu indexing

## Acknowledgments

I would like to personally acknowledge the creators and maintainers of the [FastPlaid](https://github.com/lightonai/fast-plaid/tree/main) library, from which I took most of the boilerplate code used here. Also give thanks to [Rohan Jha](https://github.com/robro612) for the support with XTR models and some algorithmic improvements.
