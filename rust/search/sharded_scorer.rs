use anyhow::{anyhow, Result};
use indicatif::ProgressBar;
use rayon::{prelude::*, ThreadPool};
use std::sync::Arc;
use tch::{Device, IndexOp, Kind, Tensor};

/// RAII guard that sets libtorch's internal BLAS thread count to 1 and
/// restores the previous value on drop.  Prevents catastrophic
/// oversubscription when rayon handles the outer parallelism (rayon
/// threads × BLAS threads).
struct BlasThreadGuard {
    prev: i32,
}

impl BlasThreadGuard {
    fn single_threaded() -> Self {
        let prev = tch::get_num_threads();
        tch::set_num_threads(1);
        Self { prev }
    }
}

impl Drop for BlasThreadGuard {
    fn drop(&mut self) {
        tch::set_num_threads(self.prev);
    }
}

use crate::utils::maybe_progress;

use crate::search::centroid_selector::CentroidSelector;
use crate::search::decompressor::CentroidDecompressor;
use crate::search::merger::{MergerConfig, ResultMerger};
use crate::search::candidate_assembly::{assemble_query_flats, concat_query_flats, BatchFlats};
use crate::utils::types::{
    DecompressedCentroidsOutput, IndexShard, Query, ReadOnlyTensor, SearchConfig, SearchResult,
    ShardedIndex,
};

#[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
#[path = "device_assembly.rs"]
mod device_assembly;

#[cfg(xtr_has_cuda_shim)]
use crate::utils::cuda_stream::{set_current_stream, SavedStream, StreamPool, DEFAULT_MERGER_STREAMS};

/// Round-robin-partition `items` across the pool's streams, dispatch each
/// lane on its own rayon thread pinned to its stream via `SavedStream` +
/// `set_current_stream`, and reassemble results in input order. `f`
/// receives `(ai, item, lane_idx)` — `ai` is the slot in `items`, `item`
/// is the query index, `lane_idx` is the assigned stream (use it as a tag
/// if you need per-producer-stream sync later, as Pass B does).
///
/// Closures that capture `ReadOnlyTensor` wrappers should add
/// `let _force_capture = (&a_ro, &b_ro, ...);` as the first line — without
/// it, Rust 2021 disjoint closure captures may grab `&a_ro.0` (a `&Tensor`,
/// not `Sync`), bypassing the wrapper's unsafe-Sync and failing rayon's
/// `Send+Sync` bound.
#[cfg(xtr_has_cuda_shim)]
fn lane_dispatch<R, F>(
    pool: &StreamPool,
    device_ix: i32,
    thread_pool: &ThreadPool,
    items: &[usize],
    f: F,
) -> Result<Vec<R>>
where
    F: Fn(usize, usize, usize) -> Result<R> + Sync + Send,
    R: Send,
{
    let num_streams = pool.len();
    let mut lanes: Vec<Vec<(usize, usize)>> = (0..num_streams).map(|_| Vec::new()).collect();
    for (ai, &item) in items.iter().enumerate() {
        lanes[ai % num_streams].push((ai, item));
    }

    let per_lane: Vec<Vec<(usize, R)>> =
        thread_pool.install(|| -> Result<Vec<Vec<(usize, R)>>> {
            lanes
                .into_par_iter()
                .enumerate()
                .map(|(lane_idx, lane)| -> Result<Vec<(usize, R)>> {
                    let _saved = SavedStream::save(device_ix);
                    if let Some(s) = pool.get(lane_idx) {
                        set_current_stream(s);
                    }
                    let mut out: Vec<(usize, R)> = Vec::with_capacity(lane.len());
                    for (ai, item) in lane {
                        out.push((ai, f(ai, item, lane_idx)?));
                    }
                    Ok(out)
                })
                .collect()
        })?;

    let mut results: Vec<Option<R>> = (0..items.len()).map(|_| None).collect();
    for lane in per_lane {
        for (ai, r) in lane {
            results[ai] = Some(r);
        }
    }
    Ok(results
        .into_iter()
        .map(|r| r.expect("lane_dispatch: every ai filled exactly once"))
        .collect())
}

/// Resolve the subset to apply for `query_idx`:
/// - `None` → no subset
/// - `Some(lists)` with a single entry → broadcast to every query
/// - `Some(lists)` with per-query entries → indexed lookup
#[inline]
fn resolve_subset<'a>(subsets: Option<&'a [Vec<i64>]>, query_idx: usize) -> Option<&'a [i64]> {
    match subsets {
        None => None,
        Some(lists) if lists.len() == 1 => Some(&lists[0]),
        Some(lists) => Some(&lists[query_idx]),
    }
}

/// Decompress one query's cells against one shard. Returns `None` when the
/// shard owns no cells for this query. `.to_device(shard.device)` on the
/// input tensors is a no-op for CPU shards and a launch for CUDA shards —
/// lets the same helper serve both paths.
fn decompress_query_shard(
    decompressor: &CentroidDecompressor,
    shard: &IndexShard,
    bucket_weights: &Tensor,
    qs: &QueryState,
    shard_idx: usize,
    batch_queries: &Tensor,
    b: usize,
    nprobe: usize,
    subset: Option<&[i64]>,
) -> Result<Option<DecompressedCentroidsOutput>> {
    let cells = &qs.shard_cells[shard_idx];
    if cells.is_empty() {
        return Ok(None);
    }

    let s_cids_v: Vec<i64> = cells.iter().map(|&i| qs.ids[i]).collect();
    let s_scores_v: Vec<f32> = cells.iter().map(|&i| qs.scores[i]).collect();
    let s_tok_v: Vec<i64> = cells.iter().map(|&i| qs.token_indices[i]).collect();

    let s_cids = Tensor::from_slice(&s_cids_v).to_device(shard.device);
    let s_cscores = Tensor::from_slice(&s_scores_v).to_device(shard.device);
    let s_query = batch_queries.i(b as i64).to_device(shard.device);
    let token_indices = Tensor::from_slice(&s_tok_v).to_device(shard.device);

    let d = decompressor.decompress_centroids_for_shard(
        &s_cids,
        &s_cscores,
        None,
        shard,
        bucket_weights,
        &s_query,
        nprobe,
        subset,
        Some(&token_indices),
    )?;
    Ok(Some(d))
}

/// Per-(query, shard) decompression output, always CPU-resident.
///
/// CUDA shards batch their D2H inside `prepare_batch` before populating this;
/// CPU shards write directly into it.
pub(super) struct ShardOut {
    pub(super) capacities: Vec<i64>,
    pub(super) sizes: Vec<i32>,
    pub(super) offsets: Vec<i64>,
    pub(super) passage_ids: Vec<i64>,
    pub(super) scores: Vec<f32>,
}

/// Per-query decompress output for one CUDA shard, still on the GPU.
/// Collected per-batch and drained by `batched_d2h_lanes` in a single
/// cat + D2H + split pass.
struct ShardLane {
    b: usize,
    capacities: Tensor,
    sizes: Tensor,
    passage_ids: Tensor,
    scores: Tensor,
}

impl ShardLane {
    #[inline]
    fn nc(&self) -> usize {
        self.capacities.size()[0] as usize
    }
    #[inline]
    fn nt(&self) -> usize {
        self.passage_ids.size()[0] as usize
    }
}

/// Per-query GPU top-k that hasn't been D2H'd yet. `lane_idx` records which
/// stream produced it so `deferred_d2h_drain` can sync just that stream
/// before the copy.
struct DeferredTopK {
    pids: Tensor,
    scores: Tensor,
    #[cfg_attr(not(xtr_has_cuda_shim), allow(dead_code))]
    lane_idx: usize,
}

/// Decompress every CPU shard's slice of a batch in parallel via rayon.
/// Returns `per_shard[si]` = `Vec<(b, ShardOut)>` for the queries that have
/// cells on shard `si`. CUDA shards are skipped (handled separately by
/// `phase_2_gpu_batch`)
fn decompress_cpu_shards(
    shards: &[IndexShard],
    decompressors: &[CentroidDecompressor],
    per_query: &[Option<QueryState>],
    batch_queries: &ReadOnlyTensor,
    subsets: Option<&[Vec<i64>]>,
    nprobe: usize,
    c: usize,
    batch_len: usize,
) -> Result<Vec<Vec<(usize, ShardOut)>>> {
    let num_shards = shards.len();
    let mut per_shard: Vec<Vec<(usize, ShardOut)>> = (0..num_shards).map(|_| Vec::new()).collect();

    for si in 0..num_shards {
        let shard = &shards[si];
        if shard.device.is_cuda() {
            continue;
        }
        let decompressor = &decompressors[si];

        let shard_results: Vec<Result<(usize, ShardOut)>> = (0..batch_len)
            .into_par_iter()
            .filter_map(|b| {
                let qs = per_query[b].as_ref()?;
                (|| -> Result<Option<(usize, ShardOut)>> {
                    let d = match decompress_query_shard(
                        decompressor,
                        shard,
                        &shard.bucket_weights,
                        qs,
                        si,
                        batch_queries,
                        b,
                        nprobe,
                        resolve_subset(subsets, c + b),
                    )? {
                        Some(d) => d,
                        None => return Ok(None),
                    };
                    Ok(Some((
                        b,
                        ShardOut {
                            capacities: d.capacities.try_into()?,
                            sizes: d.sizes.to_kind(Kind::Int).try_into()?,
                            offsets: d.offsets.try_into()?,
                            passage_ids: d.passage_ids.to_kind(Kind::Int64).try_into()?,
                            scores: d.scores.to_kind(Kind::Float).try_into()?,
                        },
                    )))
                })()
                .transpose()
            })
            .collect();

        for res in shard_results {
            let (b, out) = res?;
            per_shard[si].push((b, out));
        }
    }
    Ok(per_shard)
}

/// Cat each lane's GPU tensor column, do one D2H per column, then split
/// back into per-query `ShardOut`s. Replaces 4 × N per-query D2Hs with 4
/// big transfers. `cat` preserves input order, so `lanes` order is the
/// emission order.
fn batched_d2h_lanes(lanes: Vec<ShardLane>) -> Result<Vec<(usize, ShardOut)>> {
    if lanes.is_empty() {
        return Ok(Vec::new());
    }

    let caps_view: Vec<&Tensor> = lanes.iter().map(|l| &l.capacities).collect();
    let sizes_view: Vec<&Tensor> = lanes.iter().map(|l| &l.sizes).collect();
    let pids_view: Vec<&Tensor> = lanes.iter().map(|l| &l.passage_ids).collect();
    let scores_view: Vec<&Tensor> = lanes.iter().map(|l| &l.scores).collect();

    let caps_cat = Tensor::cat(&caps_view, 0);
    let sizes_cat = Tensor::cat(&sizes_view, 0).to_kind(Kind::Int);
    let pids_cat = Tensor::cat(&pids_view, 0).to_kind(Kind::Int64);
    let scores_cat = Tensor::cat(&scores_view, 0).to_kind(Kind::Float);

    let caps_vec: Vec<i64> = caps_cat.to_device(Device::Cpu).try_into()?;
    let sizes_vec: Vec<i32> = sizes_cat.to_device(Device::Cpu).try_into()?;
    let pids_vec: Vec<i64> = pids_cat.to_device(Device::Cpu).try_into()?;
    let scores_vec: Vec<f32> = scores_cat.to_device(Device::Cpu).try_into()?;

    drop((caps_view, sizes_view, pids_view, scores_view));

    let mut out: Vec<(usize, ShardOut)> = Vec::with_capacity(lanes.len());
    let mut cell_off = 0usize;
    let mut cand_off = 0usize;
    for lane in lanes {
        let nc = lane.nc();
        let nt = lane.nt();

        let capacities = caps_vec[cell_off..cell_off + nc].to_vec();
        let sizes = sizes_vec[cell_off..cell_off + nc].to_vec();
        let passage_ids = pids_vec[cand_off..cand_off + nt].to_vec();
        let scores = scores_vec[cand_off..cand_off + nt].to_vec();

        // Reconstruct per-query offsets from sizes (0, cumsum).
        let mut offsets = vec![0i64; nc + 1];
        for j in 0..nc {
            offsets[j + 1] = offsets[j] + sizes[j] as i64;
        }

        out.push((
            lane.b,
            ShardOut {
                capacities,
                sizes,
                offsets,
                passage_ids,
                scores,
            },
        ));

        cell_off += nc;
        cand_off += nt;
    }

    Ok(out)
}

/// Per-query state built during Phase 1 of `prepare_batch`. `None` for
/// queries with an empty subset — the corresponding `batch_results` slot is
/// pre-filled with an empty `SearchResult` in that case.
///
/// # Safety
/// Marked `Sync` so the CPU-shard rayon scope can borrow `&[Option<QueryState>]`.
/// `mse_estimate` is a `Tensor` (not `Sync`) but is never mutated after creation
/// — same invariant as `ReadOnlyTensor`.
pub(super) struct QueryState {
    mse_estimate: Tensor,
    /// Selected centroid IDs, on CPU (one entry per cell).
    ids: Vec<i64>,
    /// Per-cell centroid scores on CPU.
    scores: Vec<f32>,
    /// Per-cell query-token index (cell_idx / nprobe).
    token_indices: Vec<i64>,
    /// `shard_cells[si]` is the list of cell indices belonging to shard `si`.
    shard_cells: Vec<Vec<usize>>,
    /// Number of selected cells for this query.
    num_cells: usize,
}

impl QueryState {
    /// Read-only view used by `candidate_assembly`. Returning just the two
    /// fields it needs keeps `mse_estimate` unreachable from outside this
    /// module, which is what makes the manual `Sync` impl below sound.
    pub(super) fn assembly_view(&self) -> (usize, &[Vec<usize>]) {
        (self.num_cells, &self.shard_cells)
    }
}

// SAFETY: see struct docs — `mse_estimate` read-only after creation.
unsafe impl Sync for QueryState {}

/// Per-batch data produced by `prepare_batch`. Consumed by the CPU-shard
/// rayon scope in `rank_multi_shard` and then by its Phase 3 assembly.
struct PreparedBatch {
    c: usize,
    batch_len: usize,
    /// Wrapped in ReadOnlyTensor so it can cross thread boundaries in the
    /// CPU shard par_iter (tch::Tensor is !Sync).
    batch_queries: ReadOnlyTensor,
    /// Per-query centroid-selection state.
    per_query: Vec<Option<QueryState>>,
    /// Pre-populated with empty results for queries with empty subsets.
    batch_results: Vec<Option<SearchResult>>,
    /// Per (query, shard) decompress output. CUDA entries filled by
    /// `prepare_batch`'s batched D2H; CPU entries filled by the rayon scope.
    shard_outs: Vec<Vec<Option<ShardOut>>>,
}

/// Single-CUDA selection and posting ranges for a complete microbatch. The
/// count vector is the sole host readback needed before scoring these ranges.
struct PreparedCudaRanges {
    begins: ReadOnlyTensor,
    capacities: ReadOnlyTensor,
    scores: ReadOnlyTensor,
    mse: ReadOnlyTensor,
    totals: Vec<i64>,
}

#[cfg(xtr_has_cuda_shim)]
impl PreparedCudaRanges {
    /// Partition in-flight queries by total candidate visits. A query larger
    /// than the budget runs alone; no probes or results are discarded.
    fn waves(&self, active: &[usize], max_rows: u64) -> Vec<std::ops::Range<usize>> {
        candidate_waves(active.iter().map(|&query| self.totals[query] as u64), max_rows)
    }
}

#[cfg(xtr_has_cuda_shim)]
fn candidate_waves(totals: impl IntoIterator<Item = u64>, max_rows: u64) -> Vec<std::ops::Range<usize>> {
    let mut waves = Vec::new();
    let mut start = 0;
    let mut end = 0;
    let mut rows = 0u64;
    for (i, count) in totals.into_iter().enumerate() {
        if i > start && rows.saturating_add(count) > max_rows {
            waves.push(start..i);
            start = i;
            rows = 0;
        }
        rows = rows.saturating_add(count);
        end = i + 1;
    }
    if start < end {
        waves.push(start..end);
    }
    waves
}

fn native_wave_rows() -> Result<u64> {
    let rows = match std::env::var("XTR_WARP_NATIVE_WAVE_ROWS") {
        Ok(value) => value.parse::<u64>()?,
        Err(std::env::VarError::NotPresent) => 4_000_000,
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(rows > 0, "XTR_WARP_NATIVE_WAVE_ROWS must be positive");
    Ok(rows)
}

const DEFAULT_CUDA_SCORE_TILE_BYTES: u64 = 128 * 1024 * 1024;

fn cuda_score_tile_bytes() -> Result<u64> {
    let bytes = match std::env::var("XTR_WARP_CUDA_SCORE_TILE_BYTES") {
        Ok(value) => value.parse::<u64>()?,
        Err(std::env::VarError::NotPresent) => DEFAULT_CUDA_SCORE_TILE_BYTES,
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(bytes > 0, "XTR_WARP_CUDA_SCORE_TILE_BYTES must be positive");
    Ok(bytes)
}

/// Scorer for sharded indices. For single-shard indices, queries flow through
/// centroid selection, decompression and merging with no shard assembly.
/// For multi-shard, `rank_multi_shard` pipelines two batches: while batch N's
/// CPU shard decompression runs on the rayon pool, the main thread prepares
/// batch N+1 (einsum + Phase 1 + Phase 2 CUDA launches) on GPU.
pub struct ShardedScorer {
    index: Arc<ShardedIndex>,
    centroid_selector: CentroidSelector,
    #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
    native_gemm: Option<crate::backend::cuda::legacy_dense::NativeDenseGemm>,
    /// One decompressor per shard, configured for the shard's device.
    decompressors: Vec<CentroidDecompressor>,
    merger: ResultMerger,
    config: SearchConfig,
    thread_pool: Arc<ThreadPool>,
    scoring_device: Device,
    batch_size: i64,
    /// sizes_compacted pre-moved to scoring_device (avoids per-query transfer).
    sizes_on_scoring_device: Tensor,
    /// Pool of CUDA streams used by both the Pass A3 merger fan-out and
    /// the single-CUDA Phase-2 decompress fan-out. Empty when the shim
    /// isn't available or `config.cuda_streams` is 0. Per-query kernels
    /// are submitted to `streams[i % N]` so the mid-merger
    /// `unique_consecutive` syncs don't serialize the whole batch on
    /// the default stream.
    #[cfg(xtr_has_cuda_shim)]
    cuda_streams: Option<Arc<StreamPool>>,
    /// Per-shard stream pools, populated only when there are 2+ CUDA
    /// shards. Each CUDA shard's slot holds a pool on that shard's
    /// device so Phase 2 can fan its decompresses across multiple
    /// devices concurrently. CPU shards and single-CUDA configs hold
    /// `None` (the latter keeps using `cuda_streams` from the
    /// existing fast path). Indexed by shard position.
    #[cfg(xtr_has_cuda_shim)]
    shard_streams: Vec<Option<Arc<StreamPool>>>,
}

// SAFETY: ShardedScorer's tensor fields (sizes_on_scoring_device) are
// read-only after `new()`, the same invariant ShardedIndex / IndexShard
// rely on for their Sync impls. Required so multi-CUDA Phase 2 can
// dispatch one rayon task per CUDA shard while sharing &self.
unsafe impl Sync for ShardedScorer {}

impl ShardedScorer {
    pub(crate) fn new_for_request(
        index: &Arc<ShardedIndex>,
        mut config: SearchConfig,
        query_count: i64,
        token_count: i64,
    ) -> Result<Self> {
        if index.shared.scoring_device.is_cuda() && config.batch_size > 0 {
            let bytes_per_query = (index.shared.metadata.num_centroids as u64)
                .saturating_mul(token_count as u64)
                .saturating_mul(4)
                .max(1);
            // A longer query runs alone to keep its complete token set
            // and the same selection and merge semantics.
            let limit = (cuda_score_tile_bytes()? / bytes_per_query).max(1);
            let limit = limit.min(query_count.max(1) as u64) as i64;
            config.batch_size = config.batch_size.min(limit);
            #[cfg(xtr_has_cuda_shim)]
            {
                let lanes = config.cuda_streams.unwrap_or(DEFAULT_MERGER_STREAMS);
                config.cuda_streams = Some(lanes.min(config.batch_size as usize));
            }
        }
        Self::new(index, config)
    }

    pub fn new(index: &Arc<ShardedIndex>, mut config: SearchConfig) -> Result<Self> {
        let shared = &index.shared;
        let num_centroids = shared.metadata.num_centroids as u32;
        if config.nprobe > num_centroids {
            config.nprobe = num_centroids;
        }
        if config.bound > num_centroids as usize {
            config.bound = num_centroids as usize;
        }

        let scoring_device = shared.scoring_device;
        let batch_size = config.batch_size;
        anyhow::ensure!(batch_size > 0, "batch_size must be positive");
        let gemm_mode = std::env::var("XTR_WARP_NATIVE_GEMM").unwrap_or_default();
        let native_gemm_requested = scoring_device.is_cuda()
            && !matches!(gemm_mode.as_str(), "" | "0");
        #[cfg(not(all(feature = "cuda", xtr_has_cuda_shim)))]
        anyhow::ensure!(
            !native_gemm_requested,
            "XTR_WARP_NATIVE_GEMM requires a CUDA-enabled build with the Torch stream shim"
        );
        #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
        let native_gemm = match scoring_device {
            Device::Cuda(ordinal) if native_gemm_requested => Some(
                crate::backend::cuda::legacy_dense::NativeDenseGemm::new(
                    index.native_cuda.get(ordinal)?.as_ref(),
                    &gemm_mode,
                )?,
            ),
            _ => None,
        };

        let centroid_selector = CentroidSelector::new_for_device(
            &config,
            shared.metadata.num_embeddings as usize,
            shared.metadata.num_centroids,
            scoring_device,
            &index.native_cuda,
        )?;

        let num_threads = config
            .num_threads
            .unwrap_or_else(rayon::current_num_threads)
            .max(1);
        let thread_pool = index.worker_pool(num_threads)?;

        // One decompressor per shard, each configured for the shard's device
        let decompressors: Vec<CentroidDecompressor> = index
            .shards
            .iter()
            .map(|shard| {
                CentroidDecompressor::new_for_device(
                    shared.metadata.nbits,
                    shared.metadata.dim,
                    Arc::clone(&thread_pool),
                    shard.device,
                    &index.native_cuda,
                )
            })
            .collect::<Result<Vec<_>>>()?;

        let max_candidates = config.max_candidates.unwrap_or(256);
        // Merger device must match the decompressor format:
        // - CUDA decompressors produce unsorted/non-deduped data → needs CUDA merger
        // - CPU decompressors produce sorted/deduped data → works with CPU merger
        // Using scoring_device ensures CUDA merger when any accelerator is present.
        let merger_config = MergerConfig {
            max_candidates,
            num_threads: config.num_threads.unwrap_or(1),
            device: scoring_device,
        };
        let merger = ResultMerger::new_for_device(merger_config, &index.native_cuda)?;

        let sizes_on_scoring_device = index.sizes_on_scoring_device.shallow_clone();

        #[cfg(xtr_has_cuda_shim)]
        let stream_pool_size = config.cuda_streams.unwrap_or(DEFAULT_MERGER_STREAMS);
        #[cfg(xtr_has_cuda_shim)]
        let reuse_native = native_gemm_requested
            || centroid_selector.native_enabled()
            || decompressors.iter().any(CentroidDecompressor::native_enabled)
            || merger.native_enabled();
        #[cfg(xtr_has_cuda_shim)]
        let make_pool = |ix: usize, _for_shard: bool| -> Result<Option<Arc<StreamPool>>> {
            #[cfg(feature = "cuda")]
            if reuse_native {
                if let Some(runtime) = index.native_cuda.existing(ix)? {
                    return if _for_shard {
                        runtime.shard_pool(stream_pool_size)
                    } else {
                        runtime.scoring_pool(stream_pool_size)
                    };
                }
            }
            #[cfg(not(feature = "cuda"))]
            let _ = reuse_native;
            let pool = Arc::new(StreamPool::for_device(ix as i32, stream_pool_size));
            Ok((!pool.is_empty()).then_some(pool))
        };
        #[cfg(xtr_has_cuda_shim)]
        let cuda_streams = match scoring_device {
            Device::Cuda(ix) => make_pool(ix, false)?,
            _ => None,
        };

        // Per-shard stream pools for multi-CUDA Phase 2 fan-out. Only
        // built when there are 2+ CUDA shards — single-CUDA configs
        // continue to use `cuda_streams` for Phase 2.
        // Each pool is bound to its shard's device so kernels
        // launched on it land on the right GPU.
        #[cfg(xtr_has_cuda_shim)]
        let shard_streams: Vec<Option<Arc<StreamPool>>> = {
            let cuda_count = index.shards.iter().filter(|s| s.device.is_cuda()).count();
            if cuda_count >= 2 {
                index
                    .shards
                    .iter()
                    .map(|shard| match shard.device {
                        Device::Cuda(ix) => make_pool(ix, true),
                        _ => Ok(None),
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            }
        };

        Ok(Self {
            index: Arc::clone(index),
            centroid_selector,
            #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
            native_gemm,
            decompressors,
            merger,
            config,
            thread_pool: thread_pool,
            scoring_device,
            batch_size,
            sizes_on_scoring_device,
            #[cfg(xtr_has_cuda_shim)]
            cuda_streams,
            #[cfg(xtr_has_cuda_shim)]
            shard_streams,
        })
    }

    fn dense_centroid_scores(&self, queries: &Tensor, centroids: &Tensor) -> Result<Tensor> {
        #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
        if let Some(native) = &self.native_gemm {
            return native.score(queries, centroids);
        }
        Ok(Tensor::einsum(
            "btd,cd->btc",
            &[queries, centroids],
            None::<&[i64]>,
        ))
    }

    /// Gather validated posting ranges in token-major order and download one
    /// candidate count per query together. The blocking copy also completes
    /// the producers before the prepared tensors are read on the lane streams.
    fn prepare_cuda_ranges(
        &self,
        batch_mask: &Tensor,
        centroid_scores: &Tensor,
        k: usize,
    ) -> Result<PreparedCudaRanges> {
        let shard = &self.index.shards[0];
        let num_queries = centroid_scores.size()[0];
        let num_tokens = centroid_scores.size()[1];
        let nprobe = i64::from(self.config.nprobe);
        anyhow::ensure!(nprobe > 0, "nprobe must be greater than zero");
        let num_cells = num_tokens * nprobe;
        let selected = self.centroid_selector.select_centroids(
            &batch_mask.flatten(0, -1).to_device(self.scoring_device),
            &centroid_scores.flatten(0, 1),
            &self.sizes_on_scoring_device,
            k,
        )?;
        // The native selector emits IDs from top-k or a valid centroid zero
        // for padding. All IDs refer to the index's single validated shard.
        let ids = shard.localize_centroid_ids(&selected.centroid_ids.to_kind(Kind::Int64));
        let begins = shard.offsets_compacted.index_select(0, &ids);
        let ends = shard.offsets_compacted.index_select(0, &(&ids + 1));
        let capacities = (&ends - &begins)
            .masked_fill(&selected.valid_cells.logical_not(), 0)
            .view([num_queries, num_cells]);
        let totals: Vec<i64> = capacities
            .sum_dim_intlist(&[1i64][..], false, Kind::Int64)
            .to_device(Device::Cpu)
            .try_into()?;
        Ok(PreparedCudaRanges {
            begins: ReadOnlyTensor(begins.view([num_queries, num_cells])),
            capacities: ReadOnlyTensor(capacities),
            scores: ReadOnlyTensor(selected.scores.view([num_queries, num_cells])),
            mse: ReadOnlyTensor(selected.mse_estimate.view([num_queries, num_tokens])),
            totals,
        })
    }

    /// Score one query in the single-shard pipeline, using prepared ranges
    /// when the batched native path is active.
    fn score_single_query(
        &self,
        b: usize,
        batch_queries: &Tensor,
        centroid_scores: Option<&Tensor>,
        batch_mask: &Tensor,
        prepared: Option<&PreparedCudaRanges>,
        k: usize,
        subset: Option<&[i64]>,
    ) -> Result<(DecompressedCentroidsOutput, Tensor)> {
        let shard = &self.index.shards[0];
        let nprobe = self.config.nprobe as usize;
        let query_embeddings = batch_queries.i(b as i64);
        if let Some(prepared) = prepared {
            let d = self.decompressors[0].decompress_preselected_cuda(
                &prepared.begins.i(b as i64),
                &prepared.capacities.i(b as i64),
                &prepared.scores.i(b as i64),
                shard,
                &query_embeddings,
                nprobe,
                prepared.totals[b],
            )?;
            return Ok((d, prepared.mse.i(b as i64)));
        }

        let selected = self.centroid_selector.select_centroids(
            &batch_mask.i(b as i64).to_device(self.scoring_device),
            &centroid_scores.ok_or_else(|| anyhow!("Missing centroid scores"))?.i(b as i64),
            &self.sizes_on_scoring_device,
            k,
        )?;

        let cids = selected.centroid_ids.to_kind(Kind::Int64);

        let decompressed = self.decompressors[0].decompress_centroids_for_shard(
            &cids,
            &selected.scores,
            Some(&selected.valid_cells),
            shard,
            &shard.bucket_weights,
            &query_embeddings,
            nprobe,
            subset,
            None,
        )?;

        Ok((decompressed, selected.mse_estimate))
    }

    /// Phase 0: einsum (centroid scoring) + per-query centroid selection +
    /// per-shard cell partitioning. Returns a `PreparedBatch` with empty
    /// `shard_outs`. Callers fill the CUDA entries via `phase_2_gpu_batch`
    /// and the CPU entries via a rayon-spawned CPU decompress task.
    /// Drops the big `[B, T, num_centroids]` einsum output before returning
    /// so downstream allocations don't stack on top of it.
    fn phase_0_batch(
        &self,
        query: &Query,
        masks: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        c: usize,
        k: usize,
        bar: &ProgressBar,
        batch_size: usize,
    ) -> Result<PreparedBatch> {
        let shared = &self.index.shared;
        let nprobe = self.config.nprobe as usize;
        let n_queries = query.embeddings.size()[0] as usize;
        let num_shards = self.index.shards.len();
        let batch_len = batch_size.min(n_queries - c);

        let batch_queries_raw = query.embeddings.narrow(0, c as i64, batch_len as i64);
        let batch_mask = masks.narrow(0, c as i64, batch_len as i64);
        let batch_queries = batch_queries_raw.to_kind(Kind::Float);
        let centroid_scores = self.dense_centroid_scores(&batch_queries, &shared.centroids)?;

        // Centroid selection + cell partitioning
        let mut per_query: Vec<Option<QueryState>> = Vec::with_capacity(batch_len);
        let mut batch_results: Vec<Option<SearchResult>> = vec![None; batch_len];

        for b in 0..batch_len {
            let query_idx = c + b;
            let subset = resolve_subset(subsets, query_idx);

            if matches!(subset, Some(s) if s.is_empty()) {
                batch_results[b] = Some(SearchResult {
                    passage_ids: vec![],
                    scores: vec![],
                    query_id: query_idx + 1,
                });
                bar.inc(1);
                per_query.push(None);
                continue;
            }

            let selected = self.centroid_selector.select_centroids(
                &batch_mask.i(b as i64).to_device(self.scoring_device),
                &centroid_scores.i(b as i64),
                &self.sizes_on_scoring_device,
                k,
            )?;

            let centroid_ids = selected.centroid_ids.to_kind(Kind::Int64);
            let num_cells = centroid_ids.size()[0] as usize;
            let ids: Vec<i64> = centroid_ids
                .masked_fill(&selected.valid_cells.logical_not(), -1)
                .to_device(Device::Cpu)
                .try_into()?;
            let scores: Vec<f32> = selected.scores.to_device(Device::Cpu).try_into()?;
            let token_indices: Vec<i64> = (0..num_cells).map(|i| (i / nprobe) as i64).collect();

            let mut shard_cells: Vec<Vec<usize>> = vec![Vec::new(); num_shards];
            for (cell_idx, &cid) in ids.iter().enumerate() {
                if cid < 0 {
                    continue;
                }
                for (si, shard) in self.index.shards.iter().enumerate() {
                    if (cid as usize) >= shard.centroid_start && (cid as usize) < shard.centroid_end
                    {
                        shard_cells[si].push(cell_idx);
                        break;
                    }
                }
            }

            per_query.push(Some(QueryState {
                mse_estimate: selected.mse_estimate,
                ids,
                scores,
                token_indices,
                shard_cells,
                num_cells,
            }));
        }

        let shard_outs: Vec<Vec<Option<ShardOut>>> = (0..batch_len)
            .map(|_| (0..num_shards).map(|_| None).collect())
            .collect();

        // The big [B, T, C] einsum output isn't needed past per-query
        // centroid selection. Drop it now so Phase 2 GPU launches and
        // next-batch allocations don't stack on top of it.
        drop(centroid_scores);
        drop(batch_mask);

        Ok(PreparedBatch {
            c,
            batch_len,
            batch_queries: ReadOnlyTensor(batch_queries),
            per_query,
            batch_results,
            shard_outs,
        })
    }

    /// Phase 2 GPU: per-CUDA-shard decompression. Writes `shard_outs[b][si]`
    /// for each CUDA shard `si` and every query `b` that has cells in it.
    /// CPU shards are skipped (handled by the orchestrator's rayon spawn).
    /// Runs on the calling thread; when the CUDA shim and cuda_streams
    /// are available it fans per-query decompress launches out across the
    /// stream pool via `thread_pool.install` (Path C).
    fn phase_2_gpu_batch(
        &self,
        per_query: &[Option<QueryState>],
        batch_queries: &Tensor,
        shard_outs: &mut [Vec<Option<ShardOut>>],
        subsets: Option<&[Vec<i64>]>,
        c: usize,
        batch_len: usize,
    ) -> Result<()> {
        let num_shards = self.index.shards.len();
        let cuda_shards: Vec<usize> = (0..num_shards)
            .filter(|&si| self.index.shards[si].device.is_cuda())
            .collect();

        // Multi-CUDA-shard path: spawn one rayon task per CUDA shard so
        // multiple GPUs run their decompress concurrently. Each task
        // uses its own device-bound `shard_streams[si]` pool for the
        // within-shard Path C lane fan-out. Outputs are collected and
        // spliced into shard_outs after the join. Single-CUDA configs
        // (incl. {cuda, cpu}) take the serial fallback below — no
        // behavior change since the existing per-shard stream fan-out
        // already does Path C parallelism on one device.
        #[cfg(xtr_has_cuda_shim)]
        if cuda_shards.len() >= 2 && !self.shard_streams.is_empty() {
            // `tch::Tensor` is `!Sync`; wrap to cross rayon boundaries.
            let bq_ro = ReadOnlyTensor(batch_queries.shallow_clone());
            let per_shard: Vec<Result<(usize, Vec<(usize, ShardOut)>)>> =
                self.thread_pool.install(|| {
                    cuda_shards
                        .par_iter()
                        .map(|&si| -> Result<(usize, Vec<(usize, ShardOut)>)> {
                            let _force_capture = &bq_ro;
                            let pool = self.shard_streams[si].as_deref();
                            let items = self.phase_2_one_cuda_shard(
                                si, pool, per_query, &bq_ro.0, subsets, c, batch_len,
                            )?;
                            Ok((si, items))
                        })
                        .collect()
                });
            for r in per_shard {
                let (si, items) = r?;
                for (b, out) in items {
                    shard_outs[b][si] = Some(out);
                }
            }
            return Ok(());
        }

        // Single-CUDA / non-shim serial path. Each CUDA shard fans out
        // across `cuda_streams` (the existing pool — shared with Pass
        // A3, which runs after this phase, so no contention).
        for si in cuda_shards {
            #[cfg(xtr_has_cuda_shim)]
            let items = self.phase_2_one_cuda_shard(
                si,
                self.cuda_streams.as_deref(),
                per_query,
                batch_queries,
                subsets,
                c,
                batch_len,
            )?;
            #[cfg(not(xtr_has_cuda_shim))]
            let items =
                self.phase_2_one_cuda_shard(si, per_query, batch_queries, subsets, c, batch_len)?;
            for (b, out) in items {
                shard_outs[b][si] = Some(out);
            }
        }

        Ok(())
    }

    /// Decompress and D2H one CUDA shard's slice of the batch. Returns
    /// `(b, ShardOut)` pairs for queries that had cells on this shard.
    /// `parallel_pool` (shim-only) controls the within-shard lane fan-
    /// out: `Some(pool)` uses Path C streams; `None` runs serially.
    fn phase_2_one_cuda_shard(
        &self,
        si: usize,
        #[cfg(xtr_has_cuda_shim)] parallel_pool: Option<&StreamPool>,
        per_query: &[Option<QueryState>],
        batch_queries: &Tensor,
        subsets: Option<&[Vec<i64>]>,
        c: usize,
        batch_len: usize,
    ) -> Result<Vec<(usize, ShardOut)>> {
        let lanes = self.launch_cuda_shard_lanes(
            si,
            #[cfg(xtr_has_cuda_shim)]
            parallel_pool,
            per_query,
            batch_queries,
            subsets,
            c,
            batch_len,
        )?;
        batched_d2h_lanes(lanes)
    }

    fn launch_cuda_shard_lanes(
        &self,
        si: usize,
        #[cfg(xtr_has_cuda_shim)] parallel_pool: Option<&StreamPool>,
        per_query: &[Option<QueryState>],
        batch_queries: &Tensor,
        subsets: Option<&[Vec<i64>]>,
        c: usize,
        batch_len: usize,
    ) -> Result<Vec<ShardLane>> {
        let nprobe = self.config.nprobe as usize;
        let shard = &self.index.shards[si];

        // CUDA kernels are async: launches return immediately, kernels
        // execute in the background while the main thread moves on.
        // `offsets` isn't transferred — it's rebuilt CPU-side by
        // `batched_d2h_lanes` from `sizes` (offsets[i+1] = offsets[i] +
        // sizes[i]), the invariant the decompressor maintains.
        let mut lanes: Vec<ShardLane> = Vec::new();

        // Pre-filter queries with work on this shard: skip empty-subset
        // queries (per_query[b] = None) and queries whose selected cells
        // don't overlap this shard's centroid range.
        let mut candidates: Vec<usize> = Vec::with_capacity(batch_len);
        for b in 0..batch_len {
            let qs = match &per_query[b] {
                Some(qs) => qs,
                None => continue,
            };
            if qs.shard_cells[si].is_empty() {
                continue;
            }
            candidates.push(b);
        }

        let parallel_available;
        #[cfg(xtr_has_cuda_shim)]
        {
            parallel_available = parallel_pool.map_or(false, |p| p.len() > 1);
        }
        #[cfg(not(xtr_has_cuda_shim))]
        {
            parallel_available = false;
        }

        // Single-candidate batches skip the stream fan-out: the
        // `pool.synchronize_all()` + per-lane `SavedStream::save` +
        // rayon dispatch overhead dwarfs any benefit when only one
        // query has work on this shard (latency-harness, interactive).
        if parallel_available && candidates.len() > 1 {
            #[cfg(xtr_has_cuda_shim)]
            {
                let pool = parallel_pool.unwrap();
                let device_ix = match shard.device {
                    Device::Cuda(ix) => ix as i32,
                    _ => unreachable!("shard.device.is_cuda() checked above"),
                };

                // Tensor is !Sync; wrap to cross rayon thread boundaries.
                let bq_ro = ReadOnlyTensor(batch_queries.shallow_clone());
                let bw_ro = ReadOnlyTensor(shard.bucket_weights.shallow_clone());
                let per_query_ref = &per_query;
                let decompressor = &self.decompressors[si];
                let shard_ref: &IndexShard = shard;

                type LaneOut = (Tensor, Tensor, Tensor, Tensor);
                let results: Vec<LaneOut> = lane_dispatch(
                    pool,
                    device_ix,
                    &self.thread_pool,
                    &candidates,
                    |_ai, b, _lane_idx| -> Result<LaneOut> {
                        let _force_capture = (&bq_ro, &bw_ro);
                        let qs = per_query_ref[b]
                            .as_ref()
                            .expect("candidate b has per_query Some");
                        let subset = resolve_subset(subsets, c + b);
                        let d = decompress_query_shard(
                            decompressor,
                            shard_ref,
                            &bw_ro.0,
                            qs,
                            si,
                            &bq_ro.0,
                            b,
                            nprobe,
                            subset,
                        )?
                        .expect("candidate pre-filtered to have cells");
                        Ok((d.capacities, d.sizes, d.passage_ids, d.scores))
                    },
                )?;

                // Drain all pool streams before the cat below — the cat
                // runs on this thread's current stream and would race
                // against lane-stream writes otherwise.
                pool.synchronize_all();

                lanes.reserve(results.len());
                for (ai, (capacities, sizes, passage_ids, scores)) in
                    results.into_iter().enumerate()
                {
                    lanes.push(ShardLane {
                        b: candidates[ai],
                        capacities,
                        sizes,
                        passage_ids,
                        scores,
                    });
                }
            }
        } else {
            // Serial fallback: no shim, pool disabled, or
            // single-candidate batch.
            for &b in &candidates {
                let qs = per_query[b]
                    .as_ref()
                    .expect("candidate b has per_query Some");
                let subset = resolve_subset(subsets, c + b);
                let d = decompress_query_shard(
                    &self.decompressors[si],
                    shard,
                    &shard.bucket_weights,
                    qs,
                    si,
                    batch_queries,
                    b,
                    nprobe,
                    subset,
                )?
                .expect("candidate pre-filtered to have cells");
                lanes.push(ShardLane {
                    b,
                    capacities: d.capacities,
                    sizes: d.sizes,
                    passage_ids: d.passage_ids,
                    scores: d.scores,
                });
            }
        }

        Ok(lanes)
    }

    /// Runs Phase 0 then Phase 2 GPU sequentially. Used by the cross-batch
    /// pipelined path, where the main thread's "prep" call is interleaved
    /// with the previous batch's CPU decompress on the pool. The single-
    /// batch path calls `phase_0_batch` and `phase_2_gpu_batch` separately
    /// so Phase 2 GPU can overlap with Phase 2 CPU.
    fn prepare_batch(
        &self,
        query: &Query,
        masks: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        c: usize,
        k: usize,
        bar: &ProgressBar,
    ) -> Result<PreparedBatch> {
        let mut prep = self.phase_0_batch(query, masks, subsets, c, k, bar, self.batch_size as usize)?;
        self.phase_2_gpu_batch(
            &prep.per_query,
            &prep.batch_queries.0,
            &mut prep.shard_outs,
            subsets,
            prep.c,
            prep.batch_len,
        )?;
        Ok(prep)
    }

    /// Dispatch to either the cross-batch pipelined path (the throughput
    /// default) or the within-batch overlap path (single-batch latency).
    /// Threshold: `n_queries <= batch_size` — at one batch there's no
    /// next batch to interleave with, so we switch to overlapping Phase 2
    /// GPU and Phase 2 CPU inside the batch instead.
    fn rank_multi_shard(
        &self,
        query: &Query,
        masks: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        k: usize,
        bar: &ProgressBar,
    ) -> Result<Vec<SearchResult>> {
        let n_queries = query.embeddings.size()[0] as usize;
        if n_queries == 0 {
            return Ok(Vec::new());
        }
        if self.scoring_device.is_cuda()
            && std::env::var("XTR_WARP_NATIVE_SHARD_ASSEMBLY").as_deref() == Ok("1")
        {
            #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
            {
                anyhow::ensure!(self.merger.native_enabled(),
                    "XTR_WARP_NATIVE_SHARD_ASSEMBLY=1 requires XTR_WARP_NATIVE_MERGER=1");
                return self.rank_multi_shard_device_assembly(query, masks, subsets, k, bar);
            }
            #[cfg(not(all(feature = "cuda", xtr_has_cuda_shim)))]
            anyhow::bail!("Native shard assembly requires the CUDA-enabled build with Torch stream shim");
        }
        if (n_queries as i64) <= self.batch_size {
            self.rank_multi_shard_single_batch(query, masks, subsets, k, bar)
        } else {
            self.rank_multi_shard_pipelined(query, masks, subsets, k, bar)
        }
    }

    /// Cross-batch pipelined path — the multi-batch default.
    ///
    /// Timeline per steady-state iteration:
    /// ```text
    ///   main:  [prep N+1 (GPU: ein+P1+P2c)]       [Phase 3 N]
    ///   pool:                [P2_cpu N (rayon)]
    /// ```
    /// While batch N's CPU-shard decompression saturates the rayon pool,
    /// the main thread calls `prepare_batch(N+1)` — the GPU is mostly idle
    /// during P2_cpu, so its einsum + Phase 1 + Phase 2 CUDA launches slot
    /// neatly into that window. Phase 3 for batch N runs after the scope,
    /// once both N+1's prep and N's CPU work have completed. For
    /// `n_queries <= batch_size` there's no next batch, so the main thread
    /// would sit idle during P2_cpu — the caller dispatches to
    /// `rank_multi_shard_single_batch` instead.
    fn rank_multi_shard_pipelined(
        &self,
        query: &Query,
        masks: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        k: usize,
        bar: &ProgressBar,
    ) -> Result<Vec<SearchResult>> {
        let n_queries = query.embeddings.size()[0] as usize;
        let mut all_results = Vec::with_capacity(n_queries);

        let nprobe = self.config.nprobe as usize;

        // Kick off the first batch. Subsequent batches are prepared inside
        // the scope (pipelined with the previous batch's CPU work).
        let mut prepared: Option<PreparedBatch> =
            Some(self.prepare_batch(query, masks, subsets, 0, k, bar)?);

        while let Some(current) = prepared.take() {
            let next_c = current.c + current.batch_len;
            let has_next = next_c < n_queries;

            // Channel for returning CPU shard results from the spawned task.
            type CpuOut = Result<Vec<Vec<(usize, ShardOut)>>>;
            let (cpu_tx, cpu_rx) = std::sync::mpsc::sync_channel::<CpuOut>(1);
            let mut next_prep_result: Option<Result<PreparedBatch>> = None;

            // in_place_scope runs the op on the calling thread, so we can
            // freely use &self here. The spawn body moves to a pool thread,
            // so it only captures Send values.
            self.thread_pool.in_place_scope(|s| {
                let shards = &self.index.shards;
                let decompressors = self.decompressors.clone();
                let per_query = &current.per_query;
                let batch_queries = &current.batch_queries;
                let batch_len = current.batch_len;
                let c = current.c;

                s.spawn(move |_| {
                    let _ = cpu_tx.send(decompress_cpu_shards(
                        shards,
                        &decompressors,
                        per_query,
                        batch_queries,
                        subsets,
                        nprobe,
                        c,
                        batch_len,
                    ));
                });

                // Main thread: while P2_cpu runs on the pool, prep the next
                // batch (einsum + Phase 1 + Phase 2 CUDA launches).
                if has_next {
                    next_prep_result =
                        Some(self.prepare_batch(query, masks, subsets, next_c, k, bar));
                }
            });

            // Scope has joined: both the CPU work and the next prep are done.
            let cpu_per_shard = cpu_rx
                .recv()
                .map_err(|_| anyhow!("CPU shard worker disconnected"))??;

            // Merge CPU shard results into current.shard_outs.
            let mut current = current;
            for (si, cpu_outs) in cpu_per_shard.into_iter().enumerate() {
                for (b, out) in cpu_outs {
                    current.shard_outs[b][si] = Some(out);
                }
            }

            // Stage next iteration's input.
            prepared = match next_prep_result {
                Some(Ok(p)) => Some(p),
                Some(Err(e)) => return Err(e),
                None => None,
            };

            let mut batch_out = self.run_phase_3(current, bar)?;
            all_results.append(&mut batch_out);
        }

        Ok(all_results)
    }

    /// Within-batch overlap path — used when `n_queries <= batch_size`.
    ///
    /// Timeline (one batch only):
    /// ```text
    ///   main:  [phase_0]  [P2_gpu     ]   [Phase 3]
    ///   pool:             [P2_cpu     ]
    /// ```
    /// The cross-batch path would run `P2_gpu` serially inside `prep` and
    /// then sit idle during `P2_cpu` (no next batch to prep), giving
    /// wall time `phase_0 + P2_gpu + P2_cpu + phase_3`. This path scopes
    /// `P2_gpu || P2_cpu`, so wall time becomes
    /// `phase_0 + max(P2_gpu, P2_cpu) + phase_3`. Strictly ≤ cross-batch
    /// for a single batch. For `n_queries == 1`, CPU and GPU each work on
    /// one query; for larger (but still-single-batch) n, the rayon pool
    /// is shared between the main thread's Path-C stream lanes and the
    /// spawned CPU decompress par_iter — work stealing balances them.
    fn rank_multi_shard_single_batch(
        &self,
        query: &Query,
        masks: &ReadOnlyTensor,
        subsets: Option<&[Vec<i64>]>,
        k: usize,
        bar: &ProgressBar,
    ) -> Result<Vec<SearchResult>> {
        let nprobe = self.config.nprobe as usize;

        // Phase 0 on main thread (einsum + centroid selection + partitioning).
        let prep = self.phase_0_batch(query, masks, subsets, 0, k, bar, self.batch_size as usize)?;

        // Destructure so the spawn closure can borrow per_query/batch_queries
        // while main borrows &mut shard_outs via phase_2_gpu_batch. As
        // separate bindings these are independent, disjoint borrows.
        let PreparedBatch {
            c,
            batch_len,
            batch_queries,
            per_query,
            batch_results,
            shard_outs,
        } = prep;
        let mut shard_outs = shard_outs;

        // Phase 2 CPU (rayon pool) || Phase 2 GPU (main thread).
        type CpuOut = Result<Vec<Vec<(usize, ShardOut)>>>;
        let (cpu_tx, cpu_rx) = std::sync::mpsc::sync_channel::<CpuOut>(1);
        let mut gpu_result: Option<Result<()>> = None;

        self.thread_pool.in_place_scope(|s| {
            let shards = &self.index.shards;
            let decompressors = self.decompressors.clone();
            let per_query_ref = &per_query;
            let batch_queries_ref = &batch_queries;
            let batch_len_cp = batch_len;
            let c_cp = c;

            s.spawn(move |_| {
                let _ = cpu_tx.send(decompress_cpu_shards(
                    shards,
                    &decompressors,
                    per_query_ref,
                    batch_queries_ref,
                    subsets,
                    nprobe,
                    c_cp,
                    batch_len_cp,
                ));
            });

            // Main thread: Phase 2 GPU overlaps with the pool's CPU decompress.
            gpu_result = Some(self.phase_2_gpu_batch(
                &per_query,
                &batch_queries.0,
                &mut shard_outs,
                subsets,
                c,
                batch_len,
            ));
        });

        gpu_result.expect("gpu_result set inside scope")?;
        let cpu_per_shard = cpu_rx
            .recv()
            .map_err(|_| anyhow!("CPU shard worker disconnected"))??;
        for (si, cpu_outs) in cpu_per_shard.into_iter().enumerate() {
            for (b, out) in cpu_outs {
                shard_outs[b][si] = Some(out);
            }
        }

        let current = PreparedBatch {
            c,
            batch_len,
            batch_queries,
            per_query,
            batch_results,
            shard_outs,
        };
        self.run_phase_3(current, bar)
    }

    /// Phase 3: assembly + merge + top-k + D2H. Called after both CUDA and
    /// CPU shard decompression have fully populated `shard_outs`. Structure:
    ///   A1a: parallel per-query CPU assembly into per-query flats.
    ///   A1b: serial concat into master arrays (preserving batch order).
    ///   A2:  batched H2D of master arrays (4 big H2Ds per batch).
    /// Drain deferred-D2H GPU top-k tensors into CPU-resident SearchResults.
    /// Used by Phase 3 Pass B and by the accelerator path. For each unfilled
    /// slot: sync the producing lane stream (when the stream pool is live),
    /// D2H `pids`/`scores`, and write the result. `query_id = c + b + 1`
    /// matches the other result-writing sites.
    fn deferred_d2h_drain(
        &self,
        batch_results: &mut [Option<SearchResult>],
        gpu_topk: &mut [Option<DeferredTopK>],
        c: usize,
        bar: &ProgressBar,
    ) -> Result<()> {
        for b in 0..batch_results.len() {
            if batch_results[b].is_some() {
                continue;
            }
            let topk = gpu_topk[b].take().unwrap();
            #[cfg(xtr_has_cuda_shim)]
            if let Some(pool) = self.cuda_streams.as_ref() {
                if let Some(s) = pool.get(topk.lane_idx) {
                    s.synchronize();
                }
            }
            let pids: Vec<i64> = topk.pids.to_device(Device::Cpu).try_into()?;
            let scores: Vec<f32> = topk
                .scores
                .to_kind(Kind::Float)
                .to_device(Device::Cpu)
                .try_into()?;
            batch_results[b] = Some(SearchResult {
                passage_ids: pids,
                scores,
                query_id: c + b + 1,
            });
            bar.inc(1);
        }
        Ok(())
    }

    /// Drain a bounded CUDA wave after its lane streams complete. Concatenate
    /// the already-known output lengths on-device and copy two flat arrays,
    /// rather than synchronizing and downloading each query separately.
    #[cfg(xtr_has_cuda_shim)]
    fn drain_native_wave(
        &self,
        pool: &StreamPool,
        active: &[usize],
        topk: Vec<DeferredTopK>,
        batch_results: &mut [Option<SearchResult>],
        c: usize,
        bar: &ProgressBar,
    ) -> Result<()> {
        for lane in 0..active.len().min(pool.len()) {
            pool.get(lane).unwrap().synchronize();
        }
        self.collect_native_topk(active, topk, batch_results, c, bar)
    }

    #[cfg(xtr_has_cuda_shim)]
    fn collect_native_topk(
        &self,
        active: &[usize],
        topk: Vec<DeferredTopK>,
        batch_results: &mut [Option<SearchResult>],
        c: usize,
        bar: &ProgressBar,
    ) -> Result<()> {
        let pid_tensors: Vec<&Tensor> = topk.iter().map(|t| &t.pids).collect();
        let score_tensors: Vec<&Tensor> = topk.iter().map(|t| &t.scores).collect();
        let pids: Vec<i64> = Tensor::f_cat(&pid_tensors, 0)?
            .f_to_device(Device::Cpu)?
            .try_into()?;
        let scores: Vec<f32> = Tensor::f_cat(&score_tensors, 0)?
            .f_to_kind(Kind::Float)?
            .f_to_device(Device::Cpu)?
            .try_into()?;
        let mut start = 0usize;
        for (&b, result) in active.iter().zip(&topk) {
            let end = start + result.pids.numel();
            batch_results[b] = Some(SearchResult {
                passage_ids: pids[start..end].to_vec(),
                scores: scores[start..end].to_vec(),
                query_id: c + b + 1,
            });
            start = end;
            bar.inc(1);
        }
        Ok(())
    }

    ///   A3:  per-query merger launches, optionally fanned across streams.
    ///   B:   deferred-D2H drain of per-query top-k results.
    /// See the Lever F / sync-free / Path B notes in `HYBRID_SEARCH_PERF.md`.
    fn run_phase_3(&self, current: PreparedBatch, bar: &ProgressBar) -> Result<Vec<SearchResult>> {
        let merge_device = self.scoring_device;
        let nprobe = self.config.nprobe as usize;
        let num_shards = self.index.shards.len();
        let k = self.config.k;

        let PreparedBatch {
            c,
            batch_len,
            per_query,
            mut batch_results,
            shard_outs,
            ..
        } = current;

        let use_defer_d2h = merge_device.is_cuda();

        // Pass A1a: parallel per-query CPU assembly. `shard_outs` is always
        // CPU-resident by this point (CUDA D2H already happened upstream).
        let early_resolved: Vec<bool> = batch_results.iter().map(Option::is_some).collect();
        let query_flats = assemble_query_flats(
            &self.thread_pool,
            num_shards,
            &early_resolved,
            &per_query,
            shard_outs,
        );

        // Pass A1b: serial concat into master arrays (preserves batch order).
        let batch_flats = concat_query_flats(query_flats, batch_len);
        let BatchFlats {
            active,
            capacities: all_caps,
            sizes: all_sizes,
            passage_ids: all_pids,
            scores: all_scores,
            cell_offsets,
            cand_offsets,
        } = batch_flats;

        let mut gpu_topk: Vec<Option<DeferredTopK>> = if use_defer_d2h {
            (0..batch_len).map(|_| None).collect()
        } else {
            Vec::new()
        };

        #[cfg(xtr_has_cuda_shim)]
        let num_streams = self.cuda_streams.as_ref().map(|p| p.len()).unwrap_or(0);
        #[cfg(not(xtr_has_cuda_shim))]
        let num_streams: usize = 0;

        if !active.is_empty() {
            // Pass A2: batched H2D.
            let caps_all_t = Tensor::from_slice(&all_caps)
                .to_kind(Kind::Int64)
                .to_device(merge_device);
            let sizes_all_t = Tensor::from_slice(&all_sizes)
                .to_kind(Kind::Int)
                .to_device(merge_device);
            let pids_all_t = Tensor::from_slice(&all_pids)
                .to_kind(Kind::Int64)
                .to_device(merge_device);
            let scores_all_t = Tensor::from_slice(&all_scores)
                .to_kind(Kind::Float)
                .to_device(merge_device);

            // Cross-stream RAW safety: the H2Ds above run on the default
            // stream; Pass A3 reads on pool streams. One device-wide sync
            // here removes the hazard globally.
            if num_streams > 0 {
                if let Device::Cuda(ix) = merge_device {
                    tch::Cuda::synchronize(ix as i64);
                }
            }

            #[cfg(xtr_has_cuda_shim)]
            let parallel_a3 =
                use_defer_d2h && num_streams > 0 && matches!(merge_device, Device::Cuda(_));
            #[cfg(not(xtr_has_cuda_shim))]
            let parallel_a3 = false;

            // Single-active-query skips the stream fan-out (same reason as
            // Path C's single-candidate guard): the pre-A3 device-wide
            // `Cuda::synchronize` + lane dispatch + per-stream D2H sync
            // in Pass B dominate the work for n=1 workloads. Serial path
            // stays on the default stream and avoids all three.
            if parallel_a3 && active.len() > 1 {
                #[cfg(xtr_has_cuda_shim)]
                {
                    let device_ix = match merge_device {
                        Device::Cuda(ix) => ix as i32,
                        _ => unreachable!("parallel_a3 implies CUDA"),
                    };
                    let pool = self
                        .cuda_streams
                        .as_ref()
                        .expect("parallel_a3 implies pool exists");

                    let sizes_ro = ReadOnlyTensor(sizes_all_t.shallow_clone());
                    let pids_ro = ReadOnlyTensor(pids_all_t.shallow_clone());
                    let scores_ro = ReadOnlyTensor(scores_all_t.shallow_clone());
                    let cell_offsets_ref = &cell_offsets;
                    let cand_offsets_ref = &cand_offsets;
                    let per_query_ref = &per_query;
                    let merger = &self.merger;

                    let results: Vec<DeferredTopK> = lane_dispatch(
                        pool,
                        device_ix,
                        &self.thread_pool,
                        &active,
                        |ai, b, lane_idx| -> Result<DeferredTopK> {
                            let _force_capture = (&sizes_ro, &pids_ro, &scores_ro);
                            let cell_start = cell_offsets_ref[ai] as i64;
                            let cell_len = (cell_offsets_ref[ai + 1] - cell_offsets_ref[ai]) as i64;
                            let cand_start = cand_offsets_ref[ai] as i64;
                            let cand_len = (cand_offsets_ref[ai + 1] - cand_offsets_ref[ai]) as i64;

                            let sz_t = sizes_ro.0.narrow(0, cell_start, cell_len);
                            let pid_t = pids_ro.0.narrow(0, cand_start, cand_len);
                            let sc_t = scores_ro.0.narrow(0, cand_start, cand_len);

                            let mse = &per_query_ref[b].as_ref().unwrap().mse_estimate;
                            let mse_dev = mse.to_device(merge_device);

                            let (pids, scores) = merger.merge_candidate_scores_cuda(
                                &sz_t, &pid_t, &sc_t, &mse_dev, nprobe, k,
                            )?;
                            Ok(DeferredTopK {
                                pids,
                                scores,
                                lane_idx,
                            })
                        },
                    )?;

                    for (ai, topk) in results.into_iter().enumerate() {
                        gpu_topk[active[ai]] = Some(topk);
                    }
                }
            } else {
                // Serial fallback: no streams / CPU scoring device.
                for (ai, &b) in active.iter().enumerate() {
                    let cell_start = cell_offsets[ai] as i64;
                    let cell_len = (cell_offsets[ai + 1] - cell_offsets[ai]) as i64;
                    let cand_start = cand_offsets[ai] as i64;
                    let cand_len = (cand_offsets[ai + 1] - cand_offsets[ai]) as i64;

                    let cap_t = caps_all_t.narrow(0, cell_start, cell_len);
                    let sz_t = sizes_all_t.narrow(0, cell_start, cell_len);
                    let pid_t = pids_all_t.narrow(0, cand_start, cand_len);
                    let sc_t = scores_all_t.narrow(0, cand_start, cand_len);

                    let mse = &per_query[b].as_ref().unwrap().mse_estimate;
                    let mse_dev = mse.to_device(merge_device);

                    if use_defer_d2h {
                        let (pids, scores) = self.merger.merge_candidate_scores_cuda(
                            &sz_t, &pid_t, &sc_t, &mse_dev, nprobe, k,
                        )?;
                        gpu_topk[b] = Some(DeferredTopK {
                            pids,
                            scores,
                            lane_idx: 0,
                        });
                    } else {
                        let (pids, scores) = self.merger.merge_candidate_scores(
                            &cap_t, &sz_t, &pid_t, &sc_t, &mse_dev, nprobe, k,
                        )?;
                        batch_results[b] = Some(SearchResult {
                            passage_ids: pids,
                            scores,
                            query_id: c + b + 1,
                        });
                        bar.inc(1);
                    }
                }
            }
        }

        // Pass B: D2H the deferred GPU top-k results (CUDA path only).
        if use_defer_d2h {
            self.deferred_d2h_drain(&mut batch_results, &mut gpu_topk, c, bar)?;
        }

        let mut out = Vec::with_capacity(batch_len);
        for r in batch_results {
            out.push(r.unwrap());
        }
        Ok(out)
    }

    /// Rank all queries in a batch through the sharded pipeline.
    pub fn rank(
        &self,
        query: &Query,
        subsets: Option<&[Vec<i64>]>,
        show_progress: bool,
    ) -> Result<Vec<SearchResult>> {
        let _guard = tch::no_grad_guard();

        // When rayon handles outer parallelism, constrain libtorch's
        // internal BLAS threading to 1.  On macOS (Accelerate/GCD) this
        // prevents catastrophic oversubscription; on Linux (OpenMP) it's
        // a harmless no-op since OpenMP already disables nested parallelism.
        let num_threads = self.config.num_threads.unwrap_or(1);
        let _blas_guard = if num_threads > 1 {
            Some(BlasThreadGuard::single_threaded())
        } else {
            None
        };

        let k = self.config.k;
        let n_queries = query.embeddings.size()[0] as usize;
        if k == 0
            || query.embeddings.size()[1] == 0
            || self.index.shared.metadata.num_embeddings == 0
        {
            return Ok((1..=n_queries)
                .map(|query_id| SearchResult {
                    passage_ids: vec![],
                    scores: vec![],
                    query_id,
                })
                .collect());
        }
        let masks = ReadOnlyTensor(query.embeddings.ne(0).any_dim(2, false));
        let shared = &self.index.shared;
        let bar = maybe_progress(show_progress, n_queries as u64, "Searching");

        // Multi-shard: batch-level shard processing with pipelining.
        if self.index.shards.len() > 1 {
            let results = self.rank_multi_shard(query, &masks, subsets, k, &bar)?;
            bar.finish_and_clear();
            return Ok(results);
        }

        if self.scoring_device == Device::Cpu {
            // CPU scoring: rayon parallel across queries (single-shard only,
            // multi-shard returned early above).
            let queries: Vec<ReadOnlyTensor> = (0..n_queries)
                .map(|b| ReadOnlyTensor(query.embeddings.select(0, b as i64)))
                .collect();

            let centroid_selector = self.centroid_selector.clone();
            let decompressor = self.decompressors[0].clone();
            let merger = self.merger.clone();
            let index = Arc::clone(&self.index);
            let nprobe = self.config.nprobe as usize;
            let scoring_device = self.scoring_device;
            let bar_clone = bar.clone();

            let results = self.thread_pool.install(move || {
                queries
                    .into_par_iter()
                    .enumerate()
                    .map(|(idx, query_embeddings)| {
                        let subset = resolve_subset(subsets, idx);

                        if matches!(subset, Some(s) if s.is_empty()) {
                            bar_clone.inc(1);
                            return Ok(SearchResult {
                                passage_ids: vec![],
                                scores: vec![],
                                query_id: idx + 1,
                            });
                        }

                        // CPU: compute in Float32 (x86 has no native FP16 ALU)
                        let query_f32 = query_embeddings.to_kind(Kind::Float);
                        let centroids_f32 = index.shared.centroids.to_kind(Kind::Float);
                        let centroid_scores = query_f32.matmul(&centroids_f32.transpose(0, 1));
                        let query_mask = masks.i(idx as i64);

                        let selected = centroid_selector.select_centroids(
                            &query_mask.to_device(scoring_device),
                            &centroid_scores,
                            &index.shared.sizes_compacted,
                            k,
                        )?;

                        let cids = selected.centroid_ids.to_kind(Kind::Int64);
                        let shard = &index.shards[0];

                        let decompressed = decompressor.decompress_centroids_for_shard(
                            &cids,
                            &selected.scores,
                            Some(&selected.valid_cells),
                            shard,
                            &shard.bucket_weights,
                            &query_f32,
                            nprobe,
                            subset,
                            None,
                        )?;

                        let (pids, scores) = merger.merge_candidate_scores(
                            &decompressed.capacities,
                            &decompressed.sizes,
                            &decompressed.passage_ids,
                            &decompressed.scores,
                            &selected.mse_estimate,
                            nprobe,
                            k,
                        )?;

                        bar_clone.inc(1);

                        Ok(SearchResult {
                            passage_ids: pids,
                            scores,
                            query_id: idx + 1,
                        })
                    })
                    .collect()
            });

            bar.finish_and_clear();
            results
        } else {
            // Accelerator scoring path: batch centroid matmul. When the
            // stream pool is available, fan per-query decompress+merger
            // across rayon lanes, each pinned to its own CUDA stream (same
            // Path B pattern as the sharded A3 dispatch). Results stay on
            // the GPU until a single deferred-D2H pass at the end of each
            // batch — no CPU-assembly roundtrip, unlike the multi-shard
            // Phase 3 (which needs one to merge CPU-shard outputs in).
            let nprobe = self.config.nprobe as usize;
            let mut results: Vec<SearchResult> = Vec::with_capacity(n_queries);
            let batch_native = self.scoring_device.is_cuda()
                && subsets.is_none()
                && std::env::var("XTR_WARP_NATIVE_BATCH").as_deref() == Ok("1");
            if batch_native {
                anyhow::ensure!(
                    self.centroid_selector.native_enabled() && self.decompressors[0].native_enabled(),
                    "XTR_WARP_NATIVE_BATCH=1 requires native CUDA scoring and selection"
                );
            }
            // The configured batch size is an upper bound. Limit the native
            // selection's dense score matrix to 1024 token rows where possible.
            let batch_limit = if batch_native {
                self.batch_size.min((1024 / query.embeddings.size()[1]).max(1))
            } else {
                self.batch_size
            };
            // Temporary candidate-based workspace budget for the adapter.
            // The observed native merger uses roughly 128–256 bytes per row
            // across allocations; four million visits keep ordinary waves
            // near a gigabyte while allowing one oversized query to finish.
            let wave_rows = if batch_native {
                native_wave_rows()?
            } else {
                0
            };
            #[cfg(not(xtr_has_cuda_shim))]
            let _ = wave_rows;

            #[cfg(xtr_has_cuda_shim)]
            let use_streams = self.cuda_streams.as_ref().map_or(false, |p| p.len() > 1)
                && matches!(self.scoring_device, Device::Cuda(_));
            #[cfg(not(xtr_has_cuda_shim))]
            let use_streams = false;

            for c in (0..n_queries).step_by(batch_limit as usize) {
                let batch_size = batch_limit.min((n_queries - c) as i64);
                let batch_queries = query.embeddings.narrow(0, c as i64, batch_size);
                let batch_mask = masks.narrow(0, c as i64, batch_size);

                let batch_queries_f32 = batch_queries.to_kind(Kind::Float);
                let centroid_scores = self.dense_centroid_scores(&batch_queries_f32, &shared.centroids)?;
                let prepared = if batch_native {
                    Some(self.prepare_cuda_ranges(&batch_mask, &centroid_scores, k)?)
                } else {
                    None
                };
                let centroid_scores = if prepared.is_some() {
                    drop(centroid_scores);
                    None
                } else {
                    Some(centroid_scores)
                };

                let bs = batch_size as usize;
                let mut batch_results: Vec<Option<SearchResult>> = vec![None; bs];
                let mut active: Vec<usize> = Vec::with_capacity(bs);
                for b in 0..bs {
                    let query_idx = c + b;
                    let subset = resolve_subset(subsets, query_idx);
                    if matches!(subset, Some(s) if s.is_empty()) {
                        batch_results[b] = Some(SearchResult {
                            passage_ids: vec![],
                            scores: vec![],
                            query_id: query_idx + 1,
                        });
                        bar.inc(1);
                    } else {
                        active.push(b);
                    }
                }

                let mut gpu_topk: Vec<Option<DeferredTopK>> = (0..bs).map(|_| None).collect();

                // Single-active-query batches (latency harness, interactive
                // search) skip the stream fan-out: there's no parallelism to
                // harvest, but the serial path avoids the device-wide sync,
                // 8-lane rayon dispatch, and per-stream D2H sync overhead.
                if use_streams && active.len() > 1 {
                    #[cfg(xtr_has_cuda_shim)]
                    {
                        let pool = self.cuda_streams.as_ref().unwrap();
                        let device_ix = match self.scoring_device {
                            Device::Cuda(ix) => ix as i32,
                            _ => unreachable!("use_streams implies CUDA"),
                        };

                        // Cross-stream RAW: einsum above ran on the default
                        // stream and produced batch_queries_f32 / centroid_scores;
                        // lane streams are about to read them. One device-wide
                        // sync here covers all pool-stream reads in this batch
                        // (same pattern as Phase 3's pre-A3 sync).
                        if prepared.is_none() {
                            tch::Cuda::synchronize(device_ix as i64);
                        }
                        let bq_ro = ReadOnlyTensor(batch_queries_f32.shallow_clone());
                        let cs_ro = centroid_scores
                            .as_ref()
                            .map(|t| ReadOnlyTensor(t.shallow_clone()));
                        let bm_ro = ReadOnlyTensor(batch_mask.shallow_clone());
                        let merger = &self.merger;

                        let waves = prepared.as_ref().map_or_else(
                            || vec![0..active.len()],
                            |p| p.waves(&active, wave_rows),
                        );
                        for wave in waves {
                            let items = &active[wave];
                            let dispatched = lane_dispatch(
                                pool,
                                device_ix,
                                &self.thread_pool,
                                items,
                                |_ai, b, lane_idx| -> Result<DeferredTopK> {
                                    let _force = (&bq_ro, &cs_ro, &bm_ro);
                                    let subset = resolve_subset(subsets, c + b);
                                    let (d, mse) = self.score_single_query(
                                        b,
                                        &bq_ro.0,
                                        cs_ro.as_ref().map(|t| &t.0),
                                        &bm_ro.0,
                                        prepared.as_ref(),
                                        k,
                                        subset,
                                    )?;
                                    let (pids, scores) = merger.merge_candidate_scores_cuda(
                                        &d.sizes,
                                        &d.passage_ids,
                                        &d.scores,
                                        &mse,
                                        nprobe,
                                        k,
                                    )?;
                                    Ok(DeferredTopK {
                                        pids,
                                        scores,
                                        lane_idx,
                                    })
                                },
                            );
                            // On error, complete outstanding cross-stream readers
                            // before dropping the shared input tensors.
                            if dispatched.is_err() {
                                pool.synchronize_all();
                            }
                            let results: Vec<DeferredTopK> = dispatched?;
                            if prepared.is_some() {
                                self.drain_native_wave(
                                    pool, items, results, &mut batch_results, c, &bar,
                                )?;
                            } else {
                                for (&b, topk) in items.iter().zip(results) {
                                    gpu_topk[b] = Some(topk);
                                }
                            }
                        }
                    }

                    if prepared.is_none() {
                        self.deferred_d2h_drain(&mut batch_results, &mut gpu_topk, c, &bar)?;
                    }
                } else {
                    // Serial fallback: no streams (MPS, shim disabled, or
                    // pool unavailable). The merger downloads each query's
                    // result synchronously.
                    for &b in &active {
                        let subset = resolve_subset(subsets, c + b);
                        let (d, mse) = self.score_single_query(
                            b,
                            &batch_queries_f32,
                            centroid_scores.as_ref(),
                            &batch_mask,
                            prepared.as_ref(),
                            k,
                            subset,
                        )?;
                        let (pids, scores) = self.merger.merge_candidate_scores(
                            &d.capacities,
                            &d.sizes,
                            &d.passage_ids,
                            &d.scores,
                            &mse,
                            nprobe,
                            k,
                        )?;
                        batch_results[b] = Some(SearchResult {
                            passage_ids: pids,
                            scores,
                            query_id: c + b + 1,
                        });
                        bar.inc(1);
                    }
                }

                for r in batch_results {
                    results.push(r.expect("every slot filled (empty or filled path)"));
                }
            }

            bar.finish_and_clear();
            Ok(results)
        }
    }
}
