//! CUDA retrieval with device-resident candidate scoring and ranking.

use super::{
    ranges::{DevicePostingRanges, RangeShape},
    selector::{DeviceSelection, ScoreRanker},
    CudaIndex, CudaRuntime, DenseKernel, SelectionOptions,
};
use crate::backend::cpu::search::CpuSearchResult;
use anyhow::{ensure, Context, Result};
use cuda_core::{
    launch_kernel_on_stream, memory::memset_d8_async, DeviceBuffer, DeviceCopy, Function, Module,
};
use std::ffi::c_void;
use std::sync::Arc;

const DENSE_TILE_BYTES: usize = 128 * 1024 * 1024;
const MAXIMA_TILE_BYTES: usize = 64 * 1024 * 1024;
const LANES: u32 = 256;

#[derive(Clone, Copy, Debug)]
pub struct CudaSearchOptions {
    pub selection: SelectionOptions,
    pub k: usize,
    pub max_candidates: usize,
    pub batch_size: usize,
    /// Controls the number of posting tiles scheduled concurrently.
    /// CUDA tiles stride over long posting lists with fixed scratch.
    pub max_rows_per_query: usize,
}

impl Default for CudaSearchOptions {
    fn default() -> Self {
        Self {
            selection: SelectionOptions {
                bound: 128,
                nprobe: 4,
                t_prime: 8000,
                threshold: 0.4,
            },
            k: 100,
            max_candidates: 256,
            batch_size: 32,
            max_rows_per_query: 4_000_000,
        }
    }
}

pub(super) struct SearchKernels {
    scatter: [Function; 4],
    mark_allowed: Function,
    sum: Function,
    add_baseline: Function,
    write: Function,
}

impl SearchKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            scatter: [
                module.load_function("xtr_scatter_2bit_d128")?,
                module.load_function("xtr_scatter_4bit_d128")?,
                module.load_function("xtr_scatter_2bit_generic")?,
                module.load_function("xtr_scatter_4bit_generic")?,
            ],
            mark_allowed: module.load_function("xtr_mark_allowed_documents")?,
            sum: module.load_function("xtr_sum_token_maxima")?,
            add_baseline: module.load_function("xtr_add_missing_similarity")?,
            write: module.load_function("xtr_write_search_results")?,
        })
    }
}

impl CudaIndex {
    /// Search a contiguous [batch, padded tokens, dim] FP32 query buffer.
    /// The only readback is the fixed-size ranked result for each query.
    pub fn search(
        &self,
        queries: &[f32],
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let width = tokens
            .checked_mul(self.metadata.dim)
            .context("Query shape overflow")?;
        ensure!(
            width.checked_mul(batch) == Some(queries.len()),
            "Query shape does not match buffer"
        );
        ensure!(
            queries.iter().all(|v| v.is_finite()),
            "Query values must be finite"
        );
        let selection = self.search_selection(batch, options, subsets)?;
        if batch == 0
            || tokens == 0
            || options.k == 0
            || selection.nprobe == 0
            || self.documents.count == 0
        {
            return Ok(vec![CpuSearchResult::default(); batch]);
        }
        let dense_per_query = tokens
            .saturating_mul(self.metadata.num_centroids)
            .saturating_mul(4)
            .max(1);
        let batch_size = options
            .batch_size
            .min(batch)
            .min((DENSE_TILE_BYTES / dense_per_query).max(1));
        let workspace = SearchWorkspace::new(self, tokens, options, batch_size, subsets.is_some())?;
        let shared_filter = match subsets {
            Some([filter]) => self.upload_subset(&workspace, filter)?,
            _ => None,
        };
        let mut output = Vec::with_capacity(batch);
        for input in queries.chunks(width * batch_size) {
            let first = output.len();
            let shape =
                RangeShape::for_queries(input, self.metadata.dim, tokens, selection.nprobe)?;
            let results = self.runtime.with_posting_ranges(
                &self.centroids,
                &self.sizes,
                self.local_sizes.as_ref().unwrap_or(&self.sizes),
                input,
                tokens,
                DenseKernel::Tile32x64,
                selection,
                &shape,
                |_, queries, selected, ranges| {
                    let cells = shape.cells_per_query as usize;
                    for i in 0..shape.queries as usize {
                        let query_filter = match subsets {
                            Some(filters) if filters.len() > 1 => {
                                self.upload_subset(&workspace, &filters[first + i])?
                            },
                            _ => None,
                        };
                        let filter = query_filter.as_ref().or(shared_filter.as_ref());
                        self.enqueue_query_lut(queries, &workspace.lut, i * width, width)?;
                        let view = QueryRanges::new(
                            selected,
                            ranges,
                            i * cells,
                            cells,
                            i * tokens,
                            tokens,
                        )?;
                        for start in (0..tokens).step_by(workspace.token_tile) {
                            let count = workspace.token_tile.min(tokens - start);
                            self.scatter_maxima(&workspace, &view, filter.is_some(), start, count)?;
                            workspace.sum_token_tile(&self.runtime, &view, start, count)?;
                        }
                        self.finish_device_query(&workspace, i)?;
                    }
                    workspace.read_results(&self.runtime, shape.queries as usize)
                },
            )?;
            output.extend(results.context("CUDA posting selection did not run")?);
        }
        Ok(output)
    }

    pub(super) fn search_selection(
        &self,
        batch: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<SelectionOptions> {
        ensure!(options.batch_size > 0, "Batch size must be positive");
        ensure!(
            options.max_rows_per_query > 0,
            "Posting row budget must be positive"
        );
        ensure!(
            options.selection.threshold.is_finite(),
            "Centroid threshold must be finite"
        );
        if let Some(subsets) = subsets {
            ensure!(
                subsets.len() == 1 || subsets.len() == batch,
                "Expected one subset or one per query"
            );
        }
        let mut selection = options.selection;
        selection.nprobe = selection.nprobe.min(self.metadata.num_centroids);
        selection.bound = selection
            .bound
            .max(selection.nprobe)
            .min(self.metadata.num_centroids);
        Ok(selection)
    }

    /// Apply a deletion to this loaded snapshot after publishing it to disk.
    pub fn update_tombstones(&mut self, pids: &[i64]) {
        self.deleted.extend(pids);
    }

    fn upload_subset(
        &self,
        workspace: &SearchWorkspace,
        subset: &[i64],
    ) -> Result<Option<DeviceBuffer<i64>>> {
        let mut subset = subset.to_vec();
        subset.sort_unstable();
        subset.dedup();
        let stream = &self.runtime.compute_stream;
        let ids = DeviceBuffer::from_host(stream, &subset)?;
        clear(&self.runtime, &workspace.allowed, workspace.allowed.len())?;
        if !ids.is_empty() {
            let mut pointers = [workspace.allowed.cu_deviceptr(), self.documents.pointer()];
            let mut docs = self.documents.count;
            let mut ids_ptr = ids.cu_deviceptr();
            let mut len = u64::try_from(ids.len())?;
            let mut args = [
                arg(&mut pointers[0]),
                arg(&mut pointers[1]),
                arg(&mut docs),
                arg(&mut ids_ptr),
                arg(&mut len),
            ];
            // SAFETY: the uploaded IDs are distinct and the mask has one byte per slot.
            unsafe {
                launch(
                    &self.runtime,
                    &self.runtime.search.mark_allowed,
                    grid(ids.len())?,
                    LANES,
                    &mut args,
                )?
            };
        }
        Ok(Some(ids))
    }

    fn scatter_maxima(
        &self,
        workspace: &SearchWorkspace,
        ranges: &QueryRanges,
        filtered: bool,
        start: usize,
        count: usize,
    ) -> Result<()> {
        clear(
            &self.runtime,
            &workspace.maxima,
            count * self.documents.count as usize,
        )?;
        let mut ptrs = [
            self.residuals.cu_deviceptr(),
            self.pids.cu_deviceptr(),
            workspace.lut.cu_deviceptr(),
            ranges.begins,
            ranges.counts,
            ranges.tile_ends,
            ranges.scores,
            ranges.mse,
            self.documents.pointer(),
            if filtered {
                workspace.allowed.cu_deviceptr()
            } else {
                0
            },
            workspace.maxima.cu_deviceptr(),
        ];
        let mut values = [
            u32::try_from(start)?,
            u32::try_from(count)?,
            ranges.nprobe,
            u32::try_from(self.metadata.dim / (8 / usize::from(self.metadata.nbits)))?,
            self.pid_width,
            self.documents.count,
        ];
        let mut args = ptrs
            .iter_mut()
            .map(arg)
            .chain(values.iter_mut().map(arg))
            .collect::<Vec<_>>();
        let variant =
            usize::from(self.metadata.dim != 128) * 2 + usize::from(self.metadata.nbits == 4);
        // SAFETY: the ranges and LUT were initialized on this stream. Every
        // posting maps to its token's distinct row of atomic document maxima.
        unsafe {
            launch(
                &self.runtime,
                &self.runtime.search.scatter[variant],
                workspace.score_grid,
                LANES,
                &mut args,
            )
        }
    }

    fn finish_device_query(&self, workspace: &SearchWorkspace, query: usize) -> Result<()> {
        let runtime = &self.runtime;
        let mut ptr = workspace.totals.cu_deviceptr();
        let mut documents = self.documents.count;
        let mut args = [arg(&mut ptr), arg(&mut documents)];
        // SAFETY: sum_token_tile initialized scores and the baseline in totals.
        unsafe {
            launch(
                runtime,
                &runtime.search.add_baseline,
                grid(documents as usize)?,
                LANES,
                &mut args,
            )?
        };
        let ranked = workspace.ranker.rank(runtime, &workspace.totals)?;
        let mut pointers = [
            ranked.cu_deviceptr(),
            self.documents.pointer(),
            workspace.deleted.cu_deviceptr(),
            workspace
                .output
                .slice(query * workspace.k * 2..(query + 1) * workspace.k * 2)?
                .cu_deviceptr(),
        ];
        let mut args = pointers.iter_mut().map(arg).collect::<Vec<_>>();
        let mut candidates = workspace.candidates;
        let mut deleted = workspace.deleted.len() as u64;
        let mut k = u32::try_from(workspace.k)?;
        args.extend([arg(&mut candidates), arg(&mut deleted), arg(&mut k)]);
        // SAFETY: ranking completed on this stream and this query owns its output slice.
        unsafe { launch(runtime, &runtime.search.write, 1, 1, &mut args) }
    }
}

struct SearchWorkspace {
    maxima: DeviceBuffer<u32>,
    totals: DeviceBuffer<f32>,
    allowed: DeviceBuffer<u8>,
    lut: DeviceBuffer<f32>,
    output: DeviceBuffer<i64>,
    deleted: DeviceBuffer<i64>,
    ranker: ScoreRanker,
    token_tile: usize,
    score_grid: u32,
    k: usize,
    candidates: u32,
}

impl SearchWorkspace {
    fn new(
        index: &CudaIndex,
        tokens: usize,
        options: &CudaSearchOptions,
        batch: usize,
        filtered: bool,
    ) -> Result<Self> {
        let stream = &index.runtime.compute_stream;
        let docs = index.documents.count as usize;
        let mut deleted = index.deleted.iter().copied().collect::<Vec<_>>();
        deleted.sort_unstable();
        let k = options.k.min(docs);
        let candidates = u32::try_from(
            k.max(options.max_candidates)
                .min(k.saturating_add(deleted.len()))
                .min(docs),
        )?;
        let deleted = DeviceBuffer::from_host(stream, &deleted)?;
        let token_tile = tokens.min((MAXIMA_TILE_BYTES / (docs * size_of::<u32>())).max(1));
        let lut_len = tokens
            .checked_mul(index.metadata.dim)
            .and_then(|n| n.checked_mul(index.weights.len()))
            .context("Query LUT size overflow")?;
        let output_len = k
            .checked_mul(batch)
            .and_then(|n| n.checked_mul(2))
            .context("CUDA result size overflow")?;
        let score_grid = options
            .max_rows_per_query
            .div_ceil(LANES as usize)
            .min(2048) as u32;
        // SAFETY: each scratch allocation is initialized by its first producer
        // and used only on this allocation stream.
        unsafe {
            Ok(Self {
                maxima: DeviceBuffer::uninitialized_async(stream, token_tile * docs)?,
                totals: DeviceBuffer::uninitialized_async(stream, docs + 1)?,
                allowed: DeviceBuffer::uninitialized_async(
                    stream,
                    if filtered { docs } else { 0 },
                )?,
                lut: DeviceBuffer::uninitialized_async(stream, lut_len)?,
                output: DeviceBuffer::uninitialized_async(stream, output_len)?,
                deleted,
                ranker: ScoreRanker::new(stream, index.documents.count, candidates)?,
                token_tile,
                score_grid,
                k,
                candidates,
            })
        }
    }

    fn sum_token_tile(
        &self,
        runtime: &CudaRuntime,
        view: &QueryRanges,
        start: usize,
        count: usize,
    ) -> Result<()> {
        let mut ptrs = [
            self.maxima.cu_deviceptr(),
            view.mse + (start * size_of::<f32>()) as u64,
            self.totals.cu_deviceptr(),
        ];
        let mut docs = u32::try_from(self.totals.len() - 1)?;
        let mut token_count = u32::try_from(count)?;
        let mut reset = u32::from(start == 0);
        let mut args = ptrs.iter_mut().map(arg).collect::<Vec<_>>();
        args.extend([arg(&mut docs), arg(&mut token_count), arg(&mut reset)]);
        // SAFETY: maxima contains count token rows, and MSE covers those tokens.
        unsafe {
            launch(
                runtime,
                &runtime.search.sum,
                grid(self.totals.len())?,
                LANES,
                &mut args,
            )
        }
    }

    fn read_results(&self, runtime: &CudaRuntime, batch: usize) -> Result<Vec<CpuSearchResult>> {
        let len = batch * self.k * 2;
        let view = self.output.slice(0..len)?;
        // SAFETY: the result kernels initialized the entire prefix and share
        // its allocation and stream with this read.
        let prefix =
            unsafe { DeviceBuffer::<i64>::from_storage_copy(view.storage().clone(), len)? };
        let output = prefix.to_host_vec(&runtime.compute_stream)?;
        Ok(output
            .chunks_exact(self.k * 2)
            .map(|query| {
                let (passage_ids, scores) = query
                    .chunks_exact(2)
                    .take_while(|pair| pair[0] >= 0)
                    .map(|pair| (pair[0], f32::from_bits(pair[1] as u32)))
                    .unzip();
                CpuSearchResult {
                    passage_ids,
                    scores,
                }
            })
            .collect())
    }
}

struct QueryRanges {
    begins: u64,
    counts: u64,
    tile_ends: u64,
    scores: u64,
    mse: u64,
    nprobe: u32,
}

impl QueryRanges {
    fn new(
        selected: &DeviceSelection,
        postings: &DevicePostingRanges,
        first_cell: usize,
        cells: usize,
        first_token: usize,
        tokens: usize,
    ) -> Result<Self> {
        let range = first_cell..first_cell + cells;
        Ok(Self {
            begins: postings.begins.slice(range.clone())?.cu_deviceptr(),
            counts: postings.counts.slice(range.clone())?.cu_deviceptr(),
            tile_ends: postings.tile_ends.slice(range.clone())?.cu_deviceptr(),
            scores: selected.scores.slice(range)?.cu_deviceptr(),
            mse: selected
                .mse
                .slice(first_token..first_token + tokens)?
                .cu_deviceptr(),
            nprobe: u32::try_from(cells / tokens)?,
        })
    }
}

fn clear<T: DeviceCopy>(runtime: &CudaRuntime, buffer: &DeviceBuffer<T>, len: usize) -> Result<()> {
    ensure!(len <= buffer.len(), "CUDA scratch size mismatch");
    runtime.context.bind_to_thread()?;
    // SAFETY: the buffer covers len elements and belongs to this stream's context.
    unsafe {
        memset_d8_async(
            buffer.cu_deviceptr(),
            0,
            len * size_of::<T>(),
            runtime.compute_stream.cu_stream(),
        )?
    };
    Ok(())
}

fn grid(len: usize) -> Result<u32> {
    Ok(u32::try_from(len.div_ceil(LANES as usize))?)
}

fn arg<T>(value: &mut T) -> *mut c_void {
    std::ptr::from_mut(value).cast()
}

/// Callers retain initialized inputs and outputs on the runtime's stream.
unsafe fn launch(
    runtime: &CudaRuntime,
    function: &Function,
    grid: u32,
    lanes: u32,
    args: &mut [*mut c_void],
) -> Result<()> {
    ensure!(
        grid <= runtime.context.launch_limits()?.max_grid_dim().0,
        "CUDA search exceeds grid limits"
    );
    unsafe {
        launch_kernel_on_stream(
            function,
            (grid, 1, 1),
            (lanes, 1, 1),
            0,
            &runtime.compute_stream,
            args,
        )
    }
    .context("Launching CUDA search kernel")
}
