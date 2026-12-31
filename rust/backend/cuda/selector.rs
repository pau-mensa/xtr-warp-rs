//! CUDA centroid selection with device-owned score and prefix buffers.

use super::{
    dense::launch_dense, query::buffer_prefix, CudaCentroidIndex, CudaRuntime, DenseKernel,
};
use anyhow::{ensure, Context, Result};
use cuda_core::{
    launch_kernel_on_stream, memory::memset_d8_async, DeviceBuffer, Function, Module, Stream,
};
use std::ffi::c_void;
use std::sync::Arc;

const TILE: u32 = 256;
const FINISH_BLOCK: u32 = 256;
const INITIAL_PREFIX: usize = 128;
const FUSED_PREFIX_LIMIT: u32 = 256;

#[derive(Clone, Copy, Debug)]
pub struct SelectionOptions {
    pub bound: usize,
    pub nprobe: usize,
    pub t_prime: i64,
    pub threshold: f32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AdaptiveSelectionArgs {
    pub(super) token_nprobes: u64,
    pub(super) probe_offsets: u64,
    pub(super) probe_offset_base: u32,
    pub(super) max_token_nprobe: usize,
    pub(super) total_cells: usize,
}

pub struct CudaPostingSizes {
    sizes: DeviceBuffer<i64>,
    pub(super) offsets: DeviceBuffer<i64>,
    pub(super) total: i64,
}

/// Output uses token-major probe order and one missing similarity per token.
#[derive(Debug, PartialEq)]
pub struct CentroidSelection {
    pub ids: Vec<i32>,
    pub scores: Vec<f32>,
    pub valid: Vec<u8>,
    pub missing_similarity: Vec<f32>,
}

#[derive(Clone)]
pub(super) struct SelectionKernels {
    fused: Function,
    tiles: Function,
    merge: Function,
    finish: Function,
}

impl SelectionKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            fused: module.load_function("xtr_select_centroids_fused")?,
            tiles: module.load_function("xtr_sort_centroid_tiles")?,
            merge: module.load_function("xtr_merge_centroid_prefixes")?,
            finish: module.load_function("xtr_finish_native_selection")?,
        })
    }
}

/// Device scratch for a sorted prefix of one contiguous score row.
pub(super) struct ScoreRanker {
    first: DeviceBuffer<i64>,
    second: DeviceBuffer<i64>,
    count: u32,
    keep: u32,
}

impl ScoreRanker {
    pub(super) fn new(stream: &Arc<Stream>, count: u32, keep: u32) -> Result<Self> {
        let [first, second] = Self::capacity(count, keep)?;
        // SAFETY: sort and merge initialize every key before it is read.
        unsafe {
            Ok(Self {
                first: DeviceBuffer::uninitialized_async(stream, first)?,
                second: DeviceBuffer::uninitialized_async(stream, second)?,
                count,
                keep,
            })
        }
    }

    pub(super) fn capacity(count: u32, keep: u32) -> Result<[usize; 2]> {
        let runs = Runs {
            count: count.div_ceil(TILE),
            width: keep.min(TILE),
        };
        runs.capacity(keep, 1)
    }

    #[cfg(feature = "native-python")]
    pub(super) fn rank(
        &self,
        runtime: &CudaRuntime,
        scores: &DeviceBuffer<f32>,
    ) -> Result<&DeviceBuffer<i64>> {
        self.rank_prefix(runtime, scores, self.count)
    }

    pub(super) fn rank_prefix(
        &self,
        runtime: &CudaRuntime,
        scores: &DeviceBuffer<f32>,
        count: u32,
    ) -> Result<&DeviceBuffer<i64>> {
        ensure!(
            count > 0 && count <= self.count,
            "Invalid score rank extent"
        );
        let limit = runtime.context.launch_limits()?.max_grid_dim().0;
        let stream = &runtime.compute_stream;
        let keep = self.keep.min(count);
        let mut runs = Runs {
            count: count.div_ceil(TILE),
            width: keep.min(TILE),
        };
        ensure!(runs.count <= limit, "Score rank exceeds CUDA grid limits");
        let mut active = &self.first;
        let mut scratch = &self.second;
        runtime
            .selection
            .sort_tiles(stream, scores, active, count, runs, runs.count)?;
        while runs.count > 1 {
            let next = runs.next(keep);
            runtime
                .selection
                .merge_runs(stream, active, scratch, 1, runs, next, limit)?;
            std::mem::swap(&mut active, &mut scratch);
            runs = next;
        }
        Ok(active)
    }
}

/// Shape for one level of token-local, sorted centroid runs.
#[derive(Clone, Copy)]
pub(super) struct Runs {
    pub(super) count: u32,
    pub(super) width: u32,
}

impl Runs {
    pub(super) fn next(self, prefix: u32) -> Self {
        Self {
            count: self.count.div_ceil(2),
            width: self.width.saturating_mul(2).min(prefix),
        }
    }

    fn len(self, tokens: u32) -> Result<usize> {
        (tokens as usize)
            .checked_mul(self.count as usize)
            .and_then(|n| n.checked_mul(self.width as usize))
            .context("Centroid prefix storage size overflow")
    }

    pub(super) fn capacity(mut self, prefix: u32, tokens: u32) -> Result<[usize; 2]> {
        let mut capacity = [0; 2];
        let mut slot = 0;
        loop {
            capacity[slot] = capacity[slot].max(self.len(tokens)?);
            if self.count <= 1 {
                return Ok(capacity);
            }
            self = self.next(prefix);
            slot ^= 1;
        }
    }
}

fn selection_runs(centroids: u32, options: SelectionOptions, max_token_nprobe: usize) -> (Runs, u32) {
    let prefix = options
        .bound
        .min(max_token_nprobe.max(INITIAL_PREFIX))
        .max(max_token_nprobe)
        .min(centroids as usize) as u32;
    let runs = Runs {
        count: centroids.div_ceil(TILE),
        width: prefix.min(TILE),
    };
    (runs, prefix)
}

fn use_fused_selection(centroids: u32, prefix: u32, rows: usize) -> bool {
    prefix <= FUSED_PREFIX_LIMIT && (rows >= 64 || centroids <= 4096)
}

pub(super) fn selection_scratch_bytes(
    centroids: u32,
    options: SelectionOptions,
    max_token_nprobe: usize,
    rows: usize,
    cells: usize,
) -> Result<usize> {
    let (runs, prefix) = selection_runs(centroids, options, max_token_nprobe);
    let keys_bytes = if use_fused_selection(centroids, prefix, rows) {
        0
    } else {
        let [first, second] = runs.capacity(prefix, 1)?;
        (first + second) * 8
    };
    // Dense scores, optional ranking buffers (when prefix > 256 or tiny single-query
    // launches where multi-block tile sort saturates more SMs), missing similarity,
    // query token mask per token row; plus selected IDs/scores/valid per cell.
    let per_row = (centroids as usize) * 4 + keys_bytes + 5;
    Ok(rows.saturating_mul(per_row).saturating_add(cells.saturating_mul(9)))
}

pub(super) struct DeviceSelection {
    pub(super) ids: DeviceBuffer<i32>,
    pub(super) scores: DeviceBuffer<f32>,
    pub(super) valid: DeviceBuffer<u8>,
    pub(super) mse: DeviceBuffer<f32>,
}

impl DeviceSelection {
    fn new(stream: &Arc<Stream>, tokens: u32, probes: usize) -> Result<Self> {
        // SAFETY: the finish kernel writes every active element on this stream
        // before any consumer or readback runs.
        unsafe {
            Ok(Self {
                ids: DeviceBuffer::uninitialized_async(stream, probes)?,
                scores: DeviceBuffer::uninitialized_async(stream, probes)?,
                valid: DeviceBuffer::uninitialized_async(stream, probes)?,
                mse: DeviceBuffer::uninitialized_async(stream, tokens as usize)?,
            })
        }
    }

    pub(super) fn read(&self, stream: &Stream) -> Result<CentroidSelection> {
        Ok(CentroidSelection {
            ids: self.ids.to_host_vec(stream)?,
            scores: self.scores.to_host_vec(stream)?,
            valid: self.valid.to_host_vec(stream)?,
            missing_similarity: self.mse.to_host_vec(stream)?,
        })
    }

    fn prefix(&self, tokens: usize, probes: usize) -> Result<Self> {
        // SAFETY: the selector has enqueued writes to these prefixes on
        // this stream. The views share their allocation and access tracker.
        unsafe {
            Ok(Self {
                ids: buffer_prefix(&self.ids, probes)?,
                scores: buffer_prefix(&self.scores, probes)?,
                valid: buffer_prefix(&self.valid, probes)?,
                mse: buffer_prefix(&self.mse, tokens)?,
            })
        }
    }
}

pub(super) struct SelectionScratch {
    pub(super) mask: DeviceBuffer<u8>,
    pub(super) dense: DeviceBuffer<f32>,
    keys: [DeviceBuffer<i64>; 2],
    output: DeviceSelection,
}

impl SelectionScratch {
    pub(super) fn new(
        stream: &Arc<Stream>,
        rows: usize,
        centroids: usize,
        options: SelectionOptions,
        max_token_nprobe: usize,
        total_cells: usize,
    ) -> Result<Self> {
        let dense_len = rows
            .checked_mul(centroids)
            .context("Dense score size overflow")?;
        let tokens = u32::try_from(rows)?;
        let centroids_u32 = u32::try_from(centroids)?;
        let (initial, prefix) = selection_runs(centroids_u32, options, max_token_nprobe);
        let [first, second] = if use_fused_selection(centroids_u32, prefix, rows) {
            [0, 0]
        } else {
            initial.capacity(prefix, tokens)?
        };
        // SAFETY: all buffers are filled by the selector before use and
        // subsequent batches reuse them in stream order.
        unsafe {
            Ok(Self {
                mask: DeviceBuffer::uninitialized_async(stream, rows)?,
                dense: DeviceBuffer::uninitialized_async(stream, dense_len)?,
                keys: [
                    DeviceBuffer::uninitialized_async(stream, first)?,
                    DeviceBuffer::uninitialized_async(stream, second)?,
                ],
                output: DeviceSelection::new(stream, tokens, total_cells)?,
            })
        }
    }

    fn retain_after_stream_failure(&self) {
        for storage in [
            self.mask.storage(),
            self.dense.storage(),
            self.keys[0].storage(),
            self.keys[1].storage(),
            self.output.ids.storage(),
            self.output.scores.storage(),
            self.output.valid.storage(),
            self.output.mse.storage(),
        ] {
            std::mem::forget(storage.clone());
        }
    }
}

impl CudaRuntime {
    pub fn upload_posting_sizes(&mut self, values: &[i64]) -> Result<CudaPostingSizes> {
        i32::try_from(values.len()).context("Centroid count exceeds selected ID ABI")?;
        let mut offsets = Vec::with_capacity(values.len() + 1);
        offsets.push(0);
        let mut total = 0i64;
        for &size in values {
            ensure!(size >= 0, "Negative posting size");
            total = total.checked_add(size).context("Posting count overflow")?;
            offsets.push(total);
        }
        Ok(CudaPostingSizes {
            sizes: DeviceBuffer::from_host(&self.compute_stream, values)?,
            offsets: DeviceBuffer::from_host(&self.compute_stream, &offsets)?,
            total,
        })
    }

    /// Score and select on one stream. Only the selected probes and missing
    /// similarities cross back to the host.
    pub fn select_centroids(
        &self,
        index: &CudaCentroidIndex,
        sizes: &CudaPostingSizes,
        queries: &[f32],
        variant: DenseKernel,
        options: SelectionOptions,
    ) -> Result<CentroidSelection> {
        self.with_selection(
            index,
            sizes,
            queries,
            variant,
            options,
            |runtime, _, output| output.read(&runtime.compute_stream),
        )
        .map(|selected| {
            selected.unwrap_or_else(|| CentroidSelection {
                ids: Vec::new(),
                scores: Vec::new(),
                valid: Vec::new(),
                missing_similarity: vec![0.0; queries.len() / index.dim],
            })
        })
    }

    /// Keep the query and selection buffers alive for a same-stream consumer.
    /// The consumer must complete or retain its own outstanding accesses.
    pub(super) fn with_selection<T>(
        &self,
        index: &CudaCentroidIndex,
        sizes: &CudaPostingSizes,
        queries: &[f32],
        variant: DenseKernel,
        options: SelectionOptions,
        consume: impl FnOnce(&Self, &DeviceBuffer<f32>, &DeviceSelection) -> Result<T>,
    ) -> Result<Option<T>> {
        let uploaded = DeviceBuffer::from_host(&self.compute_stream, queries)?;
        self.with_device_selection(index, sizes, &uploaded, variant, options, None, None, consume)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_device_selection<T>(
        &self,
        index: &CudaCentroidIndex,
        sizes: &CudaPostingSizes,
        queries: &DeviceBuffer<f32>,
        variant: DenseKernel,
        options: SelectionOptions,
        adaptive: Option<AdaptiveSelectionArgs>,
        scratch: Option<&SelectionScratch>,
        consume: impl FnOnce(&Self, &DeviceBuffer<f32>, &DeviceSelection) -> Result<T>,
    ) -> Result<Option<T>> {
        let max_token_nprobe = adaptive.map_or(options.nprobe, |a| a.max_token_nprobe);
        ensure!(
            sizes.sizes.len() == index.count && queries.len() % index.dim == 0,
            "Centroid or query shape mismatch"
        );
        ensure!(
            max_token_nprobe <= index.count && options.bound <= index.count,
            "Invalid centroid selection limits"
        );
        ensure!(
            sizes.sizes.storage().context().as_ref() == self.context.as_ref()
                && index.centroids.storage().context().as_ref() == self.context.as_ref()
                && queries.storage().context().as_ref() == self.context.as_ref(),
            "Centroid selection inputs belong to a different CUDA context"
        );
        let rows = queries.len() / index.dim;
        if rows == 0 || options.bound == 0 {
            return Ok(None);
        }
        let total_cells = match adaptive {
            Some(a) => a.total_cells,
            None => rows
                .checked_mul(options.nprobe)
                .context("Probe count overflow")?,
        };

        let tokens = u32::try_from(rows)?;
        let centroids = u32::try_from(index.count)?;
        let dim = u32::try_from(index.dim)?;
        let limits = self.context.launch_limits()?.max_grid_dim();
        let dense_grid = variant.grid(tokens, centroids, limits)?;
        let (initial, prefix) = selection_runs(centroids, options, max_token_nprobe);
        let tile_grid = initial
            .count
            .checked_mul(tokens)
            .context("Centroid tile count overflow")?;
        ensure!(
            tile_grid <= limits.0 && tokens <= limits.0,
            "Centroid selection exceeds CUDA grid limits"
        );

        let stream = &self.compute_stream;
        let owned;
        let scratch = match scratch {
            Some(scratch) => scratch,
            None => {
                owned = SelectionScratch::new(
                    stream,
                    rows,
                    index.count,
                    options,
                    max_token_nprobe,
                    total_cells,
                )?;
                &owned
            },
        };
        let SelectionScratch {
            mask,
            dense,
            keys: [first, second],
            output,
        } = scratch;
        ensure!(
            rows <= mask.len() && total_cells <= output.valid.len(),
            "CUDA selection exceeds reserved scratch"
        );

        let function = self.dense.get(variant);
        let result = (|| {
            self.query.mask(stream, queries, tokens, dim, mask)?;
            // SAFETY: all buffers are correctly sized, disjoint, and live on
            // this runtime's context and stream through the final readback.
            unsafe {
                launch_dense(
                    function,
                    stream,
                    dense_grid,
                    queries.cu_deviceptr(),
                    index.centroids.cu_deviceptr(),
                    dense.cu_deviceptr(),
                    tokens,
                    centroids,
                    dim,
                )?;
            }
            if let Some(a) = adaptive {
                if a.total_cells > 0 {
                    self.context.bind_to_thread()?;
                    // SAFETY: output.valid covers total_cells bytes on this stream.
                    unsafe {
                        memset_d8_async(
                            output.valid.cu_deviceptr(),
                            0,
                            a.total_cells,
                            stream.cu_stream(),
                        )?;
                    }
                }
            }
            // Always use fused selection if `keys` wasn't allocated for this scratch
            // (e.g. a small remainder batch reusing a larger batch's fused scratch).
            if prefix <= FUSED_PREFIX_LIMIT
                && (use_fused_selection(centroids, prefix, rows) || first.is_empty())
            {
                self.selection.fused_select(
                    stream,
                    tokens,
                    dense,
                    sizes,
                    mask,
                    output,
                    centroids,
                    prefix,
                    options,
                    adaptive,
                )?;
            } else {
                self.selection
                    .sort_tiles(stream, dense, first, centroids, initial, tile_grid)?;
                let mut active = first;
                let mut scratch = second;
                let mut runs = initial;
                while runs.count > 1 {
                    let next = runs.next(prefix);
                    self.selection
                        .merge_runs(stream, active, scratch, tokens, runs, next, limits.0)?;
                    std::mem::swap(&mut active, &mut scratch);
                    runs = next;
                }
                debug_assert_eq!(runs.width, prefix);
                self.selection.finish(
                    stream,
                    tokens,
                    dense,
                    active,
                    sizes,
                    mask,
                    output,
                    centroids,
                    prefix,
                    options,
                    adaptive,
                )?;
            }
            consume(self, queries, &output.prefix(rows, total_cells)?)
        })();
        if result.is_err() && stream.synchronize().is_err() {
            scratch.retain_after_stream_failure();
            std::mem::forget((
                queries.storage().clone(),
                index.centroids.storage().clone(),
                sizes.sizes.storage().clone(),
                function.clone(),
                self.selection.clone(),
                stream.clone(),
            ));
        }
        result.map(Some)
    }
}

impl SelectionKernels {
    fn sort_tiles(
        &self,
        stream: &Stream,
        scores: &DeviceBuffer<f32>,
        keys: &DeviceBuffer<i64>,
        mut centroids: u32,
        runs: Runs,
        grid: u32,
    ) -> Result<()> {
        let mut scores = scores.cu_deviceptr();
        let mut keys = keys.cu_deviceptr();
        let Runs {
            count: mut tiles,
            width: mut keep,
        } = runs;
        let mut args = [
            arg(&mut scores),
            arg(&mut keys),
            arg(&mut centroids),
            arg(&mut tiles),
            arg(&mut keep),
        ];
        // SAFETY: the caller allocated a score row and an output run per tile.
        unsafe {
            launch_kernel_on_stream(
                &self.tiles,
                (grid, 1, 1),
                (TILE, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
        .context("Sorting centroid tiles")
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn merge_runs(
        &self,
        stream: &Stream,
        input: &DeviceBuffer<i64>,
        output: &DeviceBuffer<i64>,
        tokens: u32,
        runs: Runs,
        next: Runs,
        max_grid: u32,
    ) -> Result<()> {
        let len = runs.len(tokens)?;
        let grid = u32::try_from(len.div_ceil(TILE as usize))?;
        ensure!(
            grid <= max_grid,
            "Centroid prefix merge exceeds CUDA grid limits"
        );
        let mut input = input.cu_deviceptr();
        let mut output = output.cu_deviceptr();
        let mut len = u64::try_from(len)?;
        let Runs {
            count: mut runs,
            mut width,
        } = runs;
        let mut keep = next.width;
        let mut args = [
            arg(&mut input),
            arg(&mut output),
            arg(&mut len),
            arg(&mut runs),
            arg(&mut width),
            arg(&mut keep),
        ];
        // SAFETY: the caller keeps two distinct buffers sized for the input
        // and output runs. Each key gets a unique output rank or is discarded.
        unsafe {
            launch_kernel_on_stream(
                &self.merge,
                (grid, 1, 1),
                (TILE, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
        .context("Merging centroid prefixes")
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_select(
        &self,
        stream: &Stream,
        tokens: u32,
        dense: &DeviceBuffer<f32>,
        sizes: &CudaPostingSizes,
        mask: &DeviceBuffer<u8>,
        output: &DeviceSelection,
        mut centroids: u32,
        mut prefix: u32,
        options: SelectionOptions,
        adaptive: Option<AdaptiveSelectionArgs>,
    ) -> Result<()> {
        let mut dense = dense.cu_deviceptr();
        let mut sizes = sizes.sizes.cu_deviceptr();
        let mut mask = mask.cu_deviceptr();
        let mut ids = output.ids.cu_deviceptr();
        let mut scores = output.scores.cu_deviceptr();
        let mut valid = output.valid.cu_deviceptr();
        let mut mse = output.mse.cu_deviceptr();
        let mut bound = u32::try_from(options.bound)?;
        let mut nprobe = u32::try_from(options.nprobe)?;
        let mut target = options.t_prime;
        let mut threshold = options.threshold;
        let mut token_nprobes = adaptive.map_or(0, |a| a.token_nprobes);
        let mut probe_offsets = adaptive.map_or(0, |a| a.probe_offsets);
        let mut probe_offset_base = adaptive.map_or(0, |a| a.probe_offset_base);
        let mut args = [
            arg(&mut dense),
            arg(&mut sizes),
            arg(&mut mask),
            arg(&mut ids),
            arg(&mut scores),
            arg(&mut valid),
            arg(&mut mse),
            arg(&mut centroids),
            arg(&mut bound),
            arg(&mut prefix),
            arg(&mut nprobe),
            arg(&mut target),
            arg(&mut threshold),
            arg(&mut token_nprobes),
            arg(&mut probe_offsets),
            arg(&mut probe_offset_base),
        ];
        // SAFETY: every block owns one token row of dense scores and its disjoint
        // output slice; prefix <= 256 fits in block shared memory.
        unsafe {
            launch_kernel_on_stream(
                &self.fused,
                (tokens, 1, 1),
                (FINISH_BLOCK, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
        .context("Fused centroid top-k and MSE selection")
    }

    #[allow(clippy::too_many_arguments)]
    fn finish(
        &self,
        stream: &Stream,
        tokens: u32,
        dense: &DeviceBuffer<f32>,
        keys: &DeviceBuffer<i64>,
        sizes: &CudaPostingSizes,
        mask: &DeviceBuffer<u8>,
        output: &DeviceSelection,
        mut centroids: u32,
        mut prefix: u32,
        options: SelectionOptions,
        adaptive: Option<AdaptiveSelectionArgs>,
    ) -> Result<()> {
        let mut dense = dense.cu_deviceptr();
        let mut keys = keys.cu_deviceptr();
        let mut sizes = sizes.sizes.cu_deviceptr();
        let mut mask = mask.cu_deviceptr();
        let mut ids = output.ids.cu_deviceptr();
        let mut scores = output.scores.cu_deviceptr();
        let mut valid = output.valid.cu_deviceptr();
        let mut mse = output.mse.cu_deviceptr();
        let mut bound = u32::try_from(options.bound)?;
        let mut nprobe = u32::try_from(options.nprobe)?;
        let mut target = options.t_prime;
        let mut threshold = options.threshold;
        let mut token_nprobes = adaptive.map_or(0, |a| a.token_nprobes);
        let mut probe_offsets = adaptive.map_or(0, |a| a.probe_offsets);
        let mut probe_offset_base = adaptive.map_or(0, |a| a.probe_offset_base);
        let mut args = [
            arg(&mut dense),
            arg(&mut keys),
            arg(&mut sizes),
            arg(&mut mask),
            arg(&mut ids),
            arg(&mut scores),
            arg(&mut valid),
            arg(&mut mse),
            arg(&mut centroids),
            arg(&mut bound),
            arg(&mut prefix),
            arg(&mut nprobe),
            arg(&mut target),
            arg(&mut threshold),
            arg(&mut token_nprobes),
            arg(&mut probe_offsets),
            arg(&mut probe_offset_base),
        ];
        // SAFETY: every token has one complete prefix and accesses only its
        // score row and output segment. The size table covers all centroid IDs.
        unsafe {
            launch_kernel_on_stream(
                &self.finish,
                (tokens, 1, 1),
                (FINISH_BLOCK, 1, 1),
                0,
                stream,
                &mut args,
            )
        }
        .context("Selecting probes and missing similarities")
    }
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn native_selection_matches_stable_reference() -> Result<()> {
        let mut runtime = CudaRuntime::new(0)?;
        let dim = 8;
        let mut queries = vec![0.0; 5 * dim];
        for token in 0..3 {
            queries[token * dim + token] = 1.0;
        }
        queries[4 * dim] = f32::NAN;
        for count in [1, 257, 513, 1025] {
            let mut centroids = vec![0.0; count * dim];
            let mut sizes = vec![0; count];
            for i in 0..count {
                centroids[i * dim] = -(i as f32) / 1024.0;
                centroids[i * dim + 1] = (i % 5) as f32;
                centroids[i * dim + 2] = -2.0;
                sizes[i] = if i % 7 == 0 { 0 } else { (i % 17) as i64 };
            }
            let index = runtime.upload_centroids(&centroids, dim)?;
            let device_sizes = runtime.upload_posting_sizes(&sizes)?;
            for (bound, nprobe) in [
                (0, 0),
                (1, 0),
                (count.min(195), count.min(4)),
                (count, count.min(130)),
                (count, count),
            ] {
                for target in [0, 1, 333, 3000, i64::MAX] {
                    let actual = runtime.select_centroids(
                        &index,
                        &device_sizes,
                        &queries,
                        DenseKernel::Tile32x64,
                        SelectionOptions {
                            bound,
                            nprobe,
                            t_prime: target,
                            threshold: -1.0,
                        },
                    )?;
                    let expected = reference(&centroids, &sizes, dim, bound, nprobe, target);
                    assert_eq!(
                        actual, expected,
                        "centroids {count}, bound {bound}, nprobe {nprobe}, target {target}"
                    );
                }
            }
        }
        assert!(runtime.upload_posting_sizes(&[-1]).is_err());
        assert!(runtime.upload_posting_sizes(&[i64::MAX, 1]).is_err());
        Ok(())
    }

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn weighted_rank_fallback_matches_exact_sorted_reference_across_edge_cases() -> Result<()> {
        let mut runtime = CudaRuntime::new(0)?;
        let dim = 8;
        // 6 query tokens covering distinct score distributions:
        // 0: tight cosine-like cluster in [0.5, 0.99] (heavily collides in top byte 0xBF)
        // 1: heavy ties across identical values with mixed zero/nonzero sizes
        // 2: negative + -0.0 / +0.0 + subnormals + large values
        // 3: all identical scores
        // 4: below threshold (inactive)
        // 5: zero-norm masked token (inactive)
        let mut queries = vec![0.0f32; 6 * dim];
        for tok in 0..5 {
            queries[tok * dim + tok] = 1.0;
        }

        for count in [257usize, 513, 1025, 4099] {
            let mut centroids = vec![0.0f32; count * dim];
            let mut sizes = vec![0i64; count];
            for i in 0..count {
                // Token 0: tightly clustered in [0.5, 0.99] (single Pass-0 radix bin 0xBF)
                centroids[i * dim] = 0.5 + 0.49 * ((i * 7919) % count) as f32 / count as f32;
                // Token 1: 8 distinct tied levels
                centroids[i * dim + 1] = ((i % 8) as f32 - 2.0) * 0.25;
                // Token 2: signed zeros, negatives, subnormals, positives
                centroids[i * dim + 2] = match i % 7 {
                    0 => -0.0,
                    1 => 0.0,
                    2 => -((i as f32) * 1e-3),
                    3 => f32::from_bits(1 + (i as u32 % 16)),
                    4 => 1e6 + (i as f32),
                    5 => -1e6 - (i as f32),
                    _ => 0.125 + (i as f32) * 1e-6,
                };
                // Token 3: all identical
                centroids[i * dim + 3] = 0.75;
                // Token 4: below threshold (-10.0)
                centroids[i * dim + 4] = -10.0;

                // Mix of zero, small, and large sizes (total stays well under i64::MAX)
                sizes[i] = match i % 11 {
                    0 | 3 => 0,
                    5 => 10_000,
                    _ => (i % 23 + 1) as i64,
                };
            }

            let index = runtime.upload_centroids(&centroids, dim)?;
            let device_sizes = runtime.upload_posting_sizes(&sizes)?;
            let total_size: i64 = sizes.iter().sum();

            // Exercise bound > INITIAL_PREFIX (128) with targets that miss top-128.
            // Token 4 (-10.0) stays below threshold = -5.0, token 5 is zero-norm masked.
            for (bound, nprobe) in [(200, 4), (count.min(1024), 16), (count, 1)] {
                for target in [
                    0,
                    1,
                    total_size / 4,
                    total_size / 2,
                    total_size - 1,
                    total_size,
                    total_size + 1,
                    i64::MAX,
                ] {
                    let threshold = -5.0f32;
                    let actual = runtime.select_centroids(
                        &index,
                        &device_sizes,
                        &queries,
                        DenseKernel::Tile32x64,
                        SelectionOptions {
                            bound,
                            nprobe,
                            t_prime: target,
                            threshold,
                        },
                    )?;
                    let expected = reference_with_threshold(
                        &centroids,
                        &sizes,
                        dim,
                        6,
                        bound,
                        nprobe,
                        target,
                        threshold,
                    );
                    assert_eq!(
                        actual.ids, expected.ids,
                        "ids mismatch count={count} bound={bound} nprobe={nprobe} target={target}"
                    );
                    assert_eq!(
                        actual.valid, expected.valid,
                        "valid mismatch count={count} bound={bound} nprobe={nprobe} target={target}"
                    );
                    for tok in 0..6 {
                        assert_eq!(
                            actual.missing_similarity[tok].to_bits(),
                            expected.missing_similarity[tok].to_bits(),
                            "mse bits mismatch tok={tok} count={count} bound={bound} nprobe={nprobe} target={target}: got {} vs {}",
                            actual.missing_similarity[tok],
                            expected.missing_similarity[tok]
                        );
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn reference_with_threshold(
        centroids: &[f32],
        sizes: &[i64],
        dim: usize,
        tokens: usize,
        bound: usize,
        nprobe: usize,
        target: i64,
        threshold: f32,
    ) -> CentroidSelection {
        let mut result = CentroidSelection {
            ids: vec![0; tokens * nprobe],
            scores: vec![0.0; tokens * nprobe],
            valid: vec![0; tokens * nprobe],
            missing_similarity: vec![0.0; tokens],
        };
        if bound == 0 {
            return result;
        }
        for token in 0..4 {
            let score = |i: usize| centroids[i * dim + token];
            let mut order: Vec<_> = (0..sizes.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                score(b).partial_cmp(&score(a)).unwrap().then(a.cmp(&b))
            });
            if score(order[0]) < threshold {
                continue;
            }
            let mut cumulative = 0i64;
            let missing = order[..bound]
                .iter()
                .copied()
                .find(|&id| {
                    cumulative += sizes[id];
                    cumulative >= target
                })
                .unwrap_or(order[bound - 1]);
            let mse = score(missing);
            result.missing_similarity[token] = if mse == 0.0 { 0.0 } else { mse };
            for (i, &id) in order[..nprobe].iter().enumerate() {
                let pos = token * nprobe + i;
                result.ids[pos] = id as i32;
                result.scores[pos] = score(id);
                result.valid[pos] = 1;
            }
        }
        result
    }

    fn reference(
        centroids: &[f32],
        sizes: &[i64],
        dim: usize,
        bound: usize,
        nprobe: usize,
        target: i64,
    ) -> CentroidSelection {
        let mut result = CentroidSelection {
            ids: vec![0; 5 * nprobe],
            scores: vec![0.0; 5 * nprobe],
            valid: vec![0; 5 * nprobe],
            missing_similarity: vec![0.0; 5],
        };
        if bound == 0 {
            return result;
        }
        // The first two inputs select one coordinate each. Tokens 2 to 4
        // are below threshold, all zeros, and nonfinite, respectively.
        for token in 0..2 {
            let score = |i: usize| centroids[i * dim + token];
            let mut order: Vec<_> = (0..sizes.len()).collect();
            order.sort_unstable_by(|&a, &b| {
                score(b).partial_cmp(&score(a)).unwrap().then(a.cmp(&b))
            });
            let mut cumulative = 0;
            let missing = order[..bound]
                .iter()
                .copied()
                .find(|&id| {
                    cumulative += sizes[id];
                    cumulative >= target
                })
                .unwrap_or(order[bound - 1]);
            result.missing_similarity[token] = score(missing);
            for (i, &id) in order[..nprobe].iter().enumerate() {
                let pos = token * nprobe + i;
                result.ids[pos] = id as i32;
                result.scores[pos] = score(id);
                result.valid[pos] = 1;
            }
        }
        result
    }
}
