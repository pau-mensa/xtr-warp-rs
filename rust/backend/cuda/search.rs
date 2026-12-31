//! CUDA retrieval with device-resident candidate scoring and ranking.

use super::{
    query::{upload_prefix, QueryInput},
    ranges::{DevicePostingRanges, RangeShape, SearchRangeScratch},
    refine::{CudaPostingMap, RefineWorkspace},
    selector::{AdaptiveSelectionArgs, DeviceSelection, ScoreRanker},
    workspace::{rank_limits, ProbeBudget, SearchPlan, WorkspaceBudget, UPLOAD_CHUNK},
    CudaIndex, CudaRuntime, DenseKernel, SelectionOptions,
};
use crate::backend::cpu::search::CpuSearchResult;
#[cfg(feature = "native-python")]
use crate::storage::pole::allocate_query_nprobes_from_rq;
use crate::storage::pole::{
    allocate_batch_nprobes, uses_per_token_nprobes, AdaptiveProbePlan, ProbeWeighting,
};
use crate::storage::posting_map::effective_refine_depth;
use anyhow::{ensure, Context, Result};
use cuda_core::{
    launch_kernel_on_stream, memory::memset_d8_async, DeviceBuffer, DeviceCopy, Function, Module,
};
use std::ffi::c_void;
use std::ops::Range;
use std::sync::Arc;

const LANES: u32 = 256;
const FUSED_DOC_TOPK_LIMIT: u32 = 256;

fn doc_partials_shape(documents: u32, candidates: u32) -> (u32, u32) {
    let docs_per_thread = if documents <= 65_536 {
        1
    } else if documents <= 600_000 || candidates > 128 {
        2
    } else {
        4
    };
    let docs_per_block = LANES * docs_per_thread;
    let blocks = documents.div_ceil(docs_per_block).max(1);
    (blocks, docs_per_thread)
}

pub(super) fn doc_partials_capacity(documents: u32, candidates: u32) -> usize {
    if candidates == 0 || candidates > FUSED_DOC_TOPK_LIMIT {
        0
    } else {
        let (blocks, _) = doc_partials_shape(documents, candidates);
        blocks as usize * candidates as usize
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CudaSearchOptions {
    pub selection: SelectionOptions,
    pub k: usize,
    pub max_candidates: usize,
    pub batch_size: usize,
    /// Controls the number of posting tiles scheduled concurrently.
    /// CUDA tiles stride over long posting lists with fixed scratch.
    pub max_rows_per_query: usize,
    /// Optional per-device scratch limit for retrieval, in bytes.
    pub cuda_workspace_bytes: Option<usize>,
    /// Optional Stage-2 packed exact refinement shortlist depth.
    /// `None` or `Some(0)` disables refinement; positive values enforce `>= k`.
    pub refine_candidates: Option<usize>,
    /// Per-token Stage-1 probe weighting (`Rq2` or `Uniform`).
    pub probe_weighting: ProbeWeighting,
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
            cuda_workspace_bytes: None,
            refine_candidates: None,
            probe_weighting: ProbeWeighting::Rq2,
        }
    }
}

pub(super) struct SearchKernels {
    scatter_1bit_nib_shared: Function,
    scatter_1bit_nib_shared_bytes: Function,
    scatter_2bit_shared: Function,
    scatter_4bit_shared: Function,
    scatter_2bit_generic: Function,
    scatter_4bit_generic: Function,
    mark_allowed: Function,
    sum: Function,
    add_baseline: Function,
    doc_sum_block_topk: Function,
    finalize_doc_topk: Function,
    merge_prefixes: Function,
    write: Function,
    #[cfg(feature = "native-python")]
    combine: Function,
    #[cfg(feature = "native-python")]
    scatter_cpu: Function,
}

impl SearchKernels {
    pub(super) fn load(module: &Arc<Module>) -> Result<Self> {
        Ok(Self {
            scatter_1bit_nib_shared: module.load_function("xtr_scatter_1bit_nib_shared")?,
            scatter_1bit_nib_shared_bytes: module
                .load_function("xtr_scatter_1bit_nib_shared_bytes")?,
            scatter_2bit_shared: module.load_function("xtr_scatter_2bit_shared")?,
            scatter_4bit_shared: module.load_function("xtr_scatter_4bit_shared")?,
            scatter_2bit_generic: module.load_function("xtr_scatter_2bit_generic")?,
            scatter_4bit_generic: module.load_function("xtr_scatter_4bit_generic")?,
            mark_allowed: module.load_function("xtr_mark_allowed_documents")?,
            sum: module.load_function("xtr_sum_token_maxima")?,
            add_baseline: module.load_function("xtr_add_missing_similarity")?,
            doc_sum_block_topk: module.load_function("xtr_doc_sum_and_block_topk")?,
            finalize_doc_topk: module.load_function("xtr_finalize_doc_topk")?,
            merge_prefixes: module.load_function("xtr_merge_document_prefixes")?,
            write: module.load_function("xtr_write_search_results")?,
            #[cfg(feature = "native-python")]
            combine: module.load_function("xtr_combine_token_maxima")?,
            #[cfg(feature = "native-python")]
            scatter_cpu: module.load_function("xtr_scatter_cpu_postings")?,
        })
    }

    fn scatter_fn(&self, nbits: u8, dim: usize, packed_width: usize) -> &Function {
        let word_aligned = packed_width.is_multiple_of(size_of::<u64>());
        let fits_shared = dim <= 128;
        match (nbits, fits_shared, word_aligned) {
            (1, true, true) => &self.scatter_1bit_nib_shared,
            (1, true, false) => &self.scatter_1bit_nib_shared_bytes,
            (1, false, _) => &self.scatter_4bit_generic,
            (2, true, true) => &self.scatter_2bit_shared,
            (2, _, _) => &self.scatter_2bit_generic,
            (4, true, true) => &self.scatter_4bit_shared,
            (4, _, _) => &self.scatter_4bit_generic,
            _ => unreachable!("Validated residual width"),
        }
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
        self.search_input(QueryInput::Host(queries), batch, tokens, options, subsets)
    }

    #[cfg(feature = "native-python")]
    pub(crate) fn search_prepared(
        &self,
        queries: &DeviceBuffer<f32>,
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        self.search_input(
            QueryInput::Device(queries, &self.runtime.compute_stream),
            batch,
            tokens,
            options,
            subsets,
        )
    }

    pub(super) fn search_input(
        &self,
        queries: QueryInput<'_>,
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
        queries.check()?;
        let selection = self.search_selection(batch, options, subsets)?;
        if batch == 0
            || tokens == 0
            || options.k == 0
            || selection.nprobe == 0
            || self.documents.count == 0
        {
            return Ok(vec![CpuSearchResult::default(); batch]);
        }
        let refine_depth = effective_refine_depth(options.refine_candidates, options.k)
            .min(self.documents.count as usize);
        let adaptive_plan =
            self.compute_adaptive_plan(queries, batch, tokens, selection, options)?;
        let (probe_budget, adaptive) = match adaptive_plan {
            Some(plan) => {
                if plan.cells_per_query == 0 {
                    return Ok(vec![CpuSearchResult::default(); batch]);
                }
                let budget = ProbeBudget {
                    cells_per_query: Some(plan.cells_per_query),
                    max_token_nprobe: plan.max_token_nprobe,
                };
                let dev = DeviceAdaptiveProbes::upload(&self.runtime, plan)?;
                (budget, Some(dev))
            },
            None => (ProbeBudget::uniform(selection.nprobe), None),
        };
        let posting_map = if refine_depth > 0 {
            Some(self.posting_map()?)
        } else {
            None
        };
        let budget =
            WorkspaceBudget::new(self, &[], options, selection, probe_budget, subsets, false)?;
        budget.run(batch.min(options.batch_size), tokens, |plan| {
            let workspace = SearchWorkspace::new(
                self,
                tokens,
                options,
                selection,
                probe_budget,
                plan,
                subsets,
            )?;
            if plan.batch_selection {
                self.search_batches(
                    queries,
                    batch,
                    tokens,
                    selection,
                    adaptive.as_ref(),
                    &workspace,
                    posting_map.as_deref(),
                    subsets,
                )
            } else {
                self.search_tiled(
                    queries,
                    batch,
                    tokens,
                    selection,
                    adaptive.as_ref(),
                    &workspace,
                    posting_map.as_deref(),
                    subsets,
                )
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn compute_adaptive_plan(
        &self,
        queries: QueryInput<'_>,
        batch: usize,
        tokens: usize,
        selection: SelectionOptions,
        options: &CudaSearchOptions,
    ) -> Result<Option<AdaptiveProbePlan>> {
        if !uses_per_token_nprobes(options.probe_weighting, self.doc_mean_norm) {
            return Ok(None);
        }
        let dim = self.metadata.dim;
        let host_nprobes = match queries {
            QueryInput::Host(values) => allocate_batch_nprobes(
                values,
                batch,
                tokens,
                dim,
                &self.pole_u1,
                selection.nprobe,
                self.metadata.num_centroids,
                options.probe_weighting,
            ),
            #[cfg(feature = "native-python")]
            QueryInput::Device(buf, _stream) => {
                let total_tokens = u32::try_from(
                    batch
                        .checked_mul(tokens)
                        .context("CUDA query token count overflow")?,
                )?;
                let r_q = self.runtime.query.pole_stats(
                    &self.runtime.compute_stream,
                    buf,
                    &self.pole_device,
                    total_tokens,
                    u32::try_from(dim)?,
                )?;
                let mut out = Vec::with_capacity(batch * tokens);
                for q in 0..batch {
                    let start = q * tokens;
                    let end = start + tokens;
                    out.extend(allocate_query_nprobes_from_rq(
                        &r_q[start..end],
                        selection.nprobe,
                        self.metadata.num_centroids,
                        options.probe_weighting,
                    ));
                }
                out
            },
        };
        Ok(Some(AdaptiveProbePlan::build(host_nprobes, batch, tokens)))
    }

    #[allow(clippy::too_many_arguments)]
    fn search_batches(
        &self,
        queries: QueryInput<'_>,
        batch: usize,
        tokens: usize,
        selection: SelectionOptions,
        adaptive: Option<&DeviceAdaptiveProbes>,
        workspace: &SearchWorkspace,
        posting_map: Option<&CudaPostingMap>,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let width = tokens * self.metadata.dim;
        let batch_size = workspace.batch;
        let documents = DocumentRange {
            first: 0,
            count: self.documents.count,
        };
        if let Some([filter]) = subsets {
            self.upload_subset(&workspace.token, documents, filter)?;
        }
        let mut output = Vec::with_capacity(batch);
        for first in (0..batch).step_by(batch_size) {
            let num_queries = batch_size.min(batch - first);
            let input = first * width..(first + num_queries) * width;
            let shape = match adaptive {
                Some(a) => RangeShape::with_cells(num_queries, a.plan.cells_per_query)?,
                None => RangeShape::for_queries(
                    input.len(),
                    self.metadata.dim,
                    tokens,
                    selection.nprobe,
                )?,
            };
            let sel_args = adaptive.map(|a| a.batch_selection_args(first, num_queries, tokens));
            let results = self.runtime.with_posting_ranges(
                &self.centroids,
                &self.sizes,
                self.local_sizes.as_ref().unwrap_or(&self.sizes),
                queries,
                input,
                tokens,
                DenseKernel::Tile32x64,
                selection,
                sel_args,
                &shape,
                Some(&workspace.token.ranges),
                |_, queries, selected, ranges| {
                    let cells = shape.cells_per_query as usize;
                    let nq = shape.queries as usize;
                    let lut_per_query = tokens * self.lut_floats_per_token();
                    self.enqueue_query_lut(
                        queries,
                        &workspace.token.lut,
                        0,
                        nq * width,
                        workspace.token.cap_scratch(),
                    )?;
                    let single_tile = tokens <= workspace.token.tile;
                    let use_fused_doc_topk = single_tile
                        && workspace.prefixes.is_none()
                        && workspace.doc_partials.is_some();
                    let refining = posting_map.is_some() && workspace.refine.is_some();
                    for i in 0..nq {
                        if let Some(filters) = subsets.filter(|filters| filters.len() > 1) {
                            self.upload_subset(&workspace.token, documents, &filters[first + i])?;
                        }
                        let view = QueryRanges::new(
                            selected,
                            ranges,
                            i * cells,
                            cells,
                            i * tokens,
                            tokens,
                            selection.nprobe,
                        )?;
                        let scatter_args =
                            adaptive.map(|a| a.batch_scatter_args(first + i, tokens));
                        let q_lut_ptr = workspace.token.lut.cu_deviceptr()
                            + (i * lut_per_query * size_of::<f32>()) as u64;
                        let q_alpha_ptr = workspace.token.cap_alpha_ptr_at(i * tokens);
                        if use_fused_doc_topk {
                            self.scatter_maxima_at(
                                &workspace.token,
                                q_lut_ptr,
                                q_alpha_ptr,
                                &view,
                                scatter_args,
                                documents,
                                subsets.is_some(),
                                false,
                                0,
                                tokens,
                            )?;
                            let q_mask_ptr = workspace.token.ranges.selection.mask.cu_deviceptr()
                                + (i * tokens) as u64;
                            if let Some(refine_ws) = workspace.refine.as_ref().filter(|_| refining)
                            {
                                let slots_ptr = refine_ws.candidate_slots.cu_deviceptr()
                                    + (i * refine_ws.refine_depth as usize * size_of::<u32>())
                                        as u64;
                                self.fused_doc_topk_and_emit(
                                    workspace,
                                    view.mse_at(0),
                                    q_mask_ptr,
                                    documents,
                                    tokens,
                                    slots_ptr,
                                    0,
                                    refine_ws.refine_depth,
                                )?;
                            } else {
                                let out_ptr = workspace.output.cu_deviceptr()
                                    + (i * workspace.k * 2 * size_of::<i64>()) as u64;
                                self.fused_doc_topk_and_emit(
                                    workspace,
                                    view.mse_at(0),
                                    q_mask_ptr,
                                    documents,
                                    tokens,
                                    0,
                                    out_ptr,
                                    u32::try_from(workspace.k)?,
                                )?;
                            }
                        } else {
                            for start in (0..tokens).step_by(workspace.token.tile) {
                                let count = workspace.token.tile.min(tokens - start);
                                self.scatter_maxima_at(
                                    &workspace.token,
                                    q_lut_ptr,
                                    q_alpha_ptr,
                                    &view,
                                    scatter_args,
                                    documents,
                                    subsets.is_some(),
                                    false,
                                    start,
                                    count,
                                )?;
                                workspace.sum_token_tile(
                                    &self.runtime,
                                    view.mse_at(start),
                                    documents,
                                    count,
                                    start == 0,
                                )?;
                            }
                            if let Some(refine_ws) = workspace.refine.as_ref().filter(|_| refining)
                            {
                                if let Some(ranked) =
                                    self.rank_document_range(workspace, documents)?
                                {
                                    let slots_ptr = refine_ws.candidate_slots.cu_deviceptr()
                                        + (i * refine_ws.refine_depth as usize * size_of::<u32>())
                                            as u64;
                                    self.select_refine_slots_ptr(
                                        ranked,
                                        &workspace.deleted,
                                        slots_ptr,
                                        workspace.candidates,
                                        refine_ws.refine_depth,
                                    )?;
                                }
                            } else {
                                self.finish_document_range(workspace, documents, i)?;
                            }
                        }
                    }
                    if let (Some(map), Some(refine_ws)) = (posting_map, workspace.refine.as_ref()) {
                        self.refine_batch(
                            map,
                            refine_ws,
                            workspace.token.ranges.selection.dense.cu_deviceptr(),
                            workspace.token.lut.cu_deviceptr(),
                            workspace.token.cap_alpha_ptr(),
                            workspace.token.ranges.selection.mask.cu_deviceptr(),
                            tokens,
                            nq,
                            &workspace.output,
                        )?;
                    }
                    workspace.read_results(&self.runtime, nq)
                },
            )?;
            output.extend(results.context("CUDA posting selection did not run")?);
        }
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_tiled(
        &self,
        queries: QueryInput<'_>,
        batch: usize,
        tokens: usize,
        selection: SelectionOptions,
        adaptive: Option<&DeviceAdaptiveProbes>,
        workspace: &SearchWorkspace,
        posting_map: Option<&CudaPostingMap>,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let dim = self.metadata.dim;
        let mut output = Vec::with_capacity(batch);
        for i in 0..batch {
            let filter = query_subset(subsets, i);
            let slot = i % workspace.batch;
            for documents in workspace.document_ranges(self.documents.count) {
                if let Some(filter) = filter {
                    self.upload_subset(&workspace.token, documents, filter)?;
                }
                for start in (0..tokens).step_by(workspace.token.tile) {
                    let count = workspace.token.tile.min(tokens - start);
                    let offset = (i * tokens + start) * dim;
                    self.with_scored_tile(
                        &workspace.token,
                        queries,
                        offset..offset + count * dim,
                        selection,
                        adaptive.map(|a| (a, i, start, tokens)),
                        documents,
                        filter.is_some(),
                        false,
                        |_, _, ranges| {
                            workspace.sum_token_tile(
                                &self.runtime,
                                ranges.mse_at(0),
                                documents,
                                count,
                                start == 0,
                            )
                        },
                    )?;
                }
                if let (Some(map), Some(refine_ws)) = (posting_map, workspace.refine.as_ref()) {
                    if let Some(ranked) = self.rank_document_range(workspace, documents)? {
                        let result = workspace
                            .output
                            .slice(slot * workspace.k * 2..(slot + 1) * workspace.k * 2)?;
                        self.refine_query_tiled(
                            map,
                            refine_ws,
                            &workspace.token,
                            queries,
                            i,
                            tokens,
                            ranked,
                            &workspace.deleted,
                            workspace.candidates,
                            result.cu_deviceptr(),
                        )?;
                    }
                } else {
                    self.finish_document_range(workspace, documents, slot)?;
                }
            }
            if slot + 1 == workspace.batch || i + 1 == batch {
                output.extend(workspace.read_results(&self.runtime, slot + 1)?);
            }
        }
        Ok(output)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn with_scored_tile<T>(
        &self,
        workspace: &TokenWorkspace,
        query: QueryInput<'_>,
        span: Range<usize>,
        options: SelectionOptions,
        adaptive_tile: Option<(&DeviceAdaptiveProbes, usize, usize, usize)>,
        documents: DocumentRange,
        filtered: bool,
        needs_clear: bool,
        consume: impl FnOnce(&DeviceBuffer<f32>, &DeviceSelection, &QueryRanges) -> Result<T>,
    ) -> Result<T> {
        let dim = self.metadata.dim;
        let len = span.len();
        let tile_tokens = len / dim;
        let (shape, sel_args, scatter_args) = match adaptive_tile {
            Some((a, q_idx, start_tok, total_tokens)) => {
                let (sel, tile_cells) =
                    a.tile_selection_args(q_idx, start_tok, tile_tokens, total_tokens);
                let sc = a.tile_scatter_args(q_idx, start_tok, total_tokens);
                (RangeShape::with_cells(1, tile_cells)?, Some(sel), Some(sc))
            },
            None => (
                RangeShape::for_queries(len, dim, tile_tokens, options.nprobe)?,
                None,
                None,
            ),
        };
        self.runtime
            .with_posting_ranges(
                &self.centroids,
                &self.sizes,
                self.local_sizes.as_ref().unwrap_or(&self.sizes),
                query,
                span,
                tile_tokens,
                DenseKernel::Tile32x64,
                options,
                sel_args,
                &shape,
                Some(&workspace.ranges),
                |_, queries, selected, postings| {
                    let ranges = QueryRanges::new(
                        selected,
                        postings,
                        0,
                        shape.cells_per_query as usize,
                        0,
                        tile_tokens,
                        options.nprobe,
                    )?;
                    self.enqueue_query_lut(
                        queries,
                        &workspace.lut,
                        0,
                        len,
                        workspace.cap_scratch(),
                    )?;
                    self.scatter_maxima_at(
                        workspace,
                        workspace.lut.cu_deviceptr(),
                        workspace.cap_alpha_ptr(),
                        &ranges,
                        scatter_args,
                        documents,
                        filtered,
                        needs_clear,
                        0,
                        tile_tokens,
                    )?;
                    consume(queries, selected, &ranges)
                },
            )?
            .context("CUDA tile selection did not run")
    }

    pub(super) fn search_selection(
        &self,
        batch: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<SelectionOptions> {
        ensure!(options.batch_size > 0, "Batch size must be positive");
        ensure!(
            options.cuda_workspace_bytes != Some(0),
            "CUDA workspace budget must be positive"
        );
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

    pub(super) fn upload_subset(
        &self,
        workspace: &TokenWorkspace,
        documents: DocumentRange,
        subset: &[i64],
    ) -> Result<()> {
        let mut subset = subset.to_vec();
        subset.sort_unstable();
        subset.dedup();
        clear(&self.runtime, &workspace.allowed, documents.count as usize)?;
        for ids in subset.chunks(workspace.filter_upload.len().max(1)) {
            let ids = upload_prefix(&self.runtime, &workspace.filter_upload, ids)?;
            let mut ids_ptr = ids.cu_deviceptr();
            let mut pointers = [workspace.allowed.cu_deviceptr(), documents.ids(self)];
            let mut first = documents.first;
            let mut docs = documents.count;
            let mut len = u64::try_from(ids.len())?;
            let mut args = [
                arg(&mut pointers[0]),
                arg(&mut pointers[1]),
                arg(&mut first),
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn scatter_maxima_at(
        &self,
        workspace: &TokenWorkspace,
        lut_ptr: u64,
        query_alphas_ptr: u64,
        ranges: &QueryRanges,
        adaptive: Option<AdaptiveScatterArgs>,
        documents: DocumentRange,
        filtered: bool,
        needs_clear: bool,
        start: usize,
        count: usize,
    ) -> Result<()> {
        if needs_clear {
            clear(
                &self.runtime,
                &workspace.maxima,
                count * documents.count as usize,
            )?;
        }
        let cap_cfg = self.metadata.cap_codec;
        let (cap_scales_ptr, selected_ids_ptr, centroid_alphas_ptr, q_alphas_ptr) =
            if cap_cfg.is_some() {
                (
                    self.cap_scales
                        .as_ref()
                        .map_or(0, DeviceBuffer::cu_deviceptr),
                    ranges.ids,
                    self.centroid_alphas
                        .as_ref()
                        .map_or(0, DeviceBuffer::cu_deviceptr),
                    query_alphas_ptr,
                )
            } else {
                (0, 0, 0, 0)
            };
        let mut ptrs = [
            self.residuals.cu_deviceptr(),
            self.pids.cu_deviceptr(),
            lut_ptr,
            ranges.begins,
            ranges.counts,
            ranges.tile_ends,
            ranges.scores,
            ranges.mse,
            documents.ids(self),
            if filtered {
                workspace.allowed.cu_deviceptr()
            } else {
                0
            },
            workspace.maxima.cu_deviceptr(),
            adaptive.map_or(0, |a| a.token_cell_offsets),
            adaptive.map_or(0, |a| a.cell_tokens),
            cap_scales_ptr,
            selected_ids_ptr,
            centroid_alphas_ptr,
            q_alphas_ptr,
        ];
        let packed_width = self.metadata.dim / (8 / usize::from(self.metadata.nbits));
        let mut values = [
            u32::try_from(start)?,
            u32::try_from(count)?,
            ranges.nprobe,
            u32::try_from(packed_width)?,
            documents.first,
            documents.count,
            adaptive.map_or(0, |a| a.cell_offset_base),
            adaptive.map_or(0, |a| a.token_base),
        ];
        let mut floats = match cap_cfg {
            Some(cfg) => [
                cfg.alpha_min,
                cfg.alpha_step(),
                cfg.scale_min,
                cfg.scale_step(),
            ],
            None => [0.0f32; 4],
        };
        let mut args = ptrs
            .iter_mut()
            .map(arg)
            .chain(values.iter_mut().map(arg))
            .chain(floats.iter_mut().map(arg))
            .collect::<Vec<_>>();
        let func =
            self.runtime
                .search
                .scatter_fn(self.metadata.nbits, self.metadata.dim, packed_width);
        // SAFETY: the ranges and LUT were initialized on this stream. Every
        // posting maps to its token's distinct row of atomic document maxima.
        unsafe { launch(&self.runtime, func, workspace.score_grid, LANES, &mut args) }
    }

    #[cfg(feature = "native-python")]
    pub(super) fn combine_maxima(
        &self,
        workspace: &TokenWorkspace,
        incoming: &DeviceBuffer<u32>,
        documents: DocumentRange,
        tokens: usize,
    ) -> Result<()> {
        let len = tokens * documents.count as usize;
        let mut dst = workspace.maxima.cu_deviceptr();
        let mut src = incoming.cu_deviceptr();
        let mut count = u64::try_from(len)?;
        let mut args = [arg(&mut dst), arg(&mut src), arg(&mut count)];
        // SAFETY: both buffers cover len values and the copy preceded this
        // launch on the primary stream.
        unsafe {
            launch(
                &self.runtime,
                &self.runtime.search.combine,
                grid(len)?,
                LANES,
                &mut args,
            )
        }
    }

    #[cfg(feature = "native-python")]
    pub(super) fn scatter_cpu_postings(
        &self,
        workspace: &TokenWorkspace,
        view: &QueryRanges,
        documents: DocumentRange,
        upload: &DeviceBuffer<CpuPosting>,
        candidates: &[CpuPosting],
    ) -> Result<()> {
        if candidates.is_empty() {
            return Ok(());
        }
        let prefix = upload_prefix(&self.runtime, upload, candidates)?;
        let mut src = prefix.cu_deviceptr();
        let mut len = u32::try_from(candidates.len())?;
        let mut ids = documents.ids(self);
        let mut first = documents.first;
        let mut docs = documents.count;
        let mut mse = view.mse;
        let mut maxima = workspace.maxima.cu_deviceptr();
        let mut args = [
            arg(&mut src),
            arg(&mut len),
            arg(&mut ids),
            arg(&mut first),
            arg(&mut docs),
            arg(&mut mse),
            arg(&mut maxima),
        ];
        // SAFETY: the CPU shard supplies tile-relative token indices and
        // both candidate sources update the same initialized maxima.
        unsafe {
            launch(
                &self.runtime,
                &self.runtime.search.scatter_cpu,
                grid(candidates.len())?,
                LANES,
                &mut args,
            )
        }
    }

    pub(super) fn rank_document_range<'a>(
        &self,
        workspace: &'a SearchWorkspace,
        range: DocumentRange,
    ) -> Result<Option<&'a DeviceBuffer<i64>>> {
        let runtime = &self.runtime;
        let mut ptr = workspace.totals.cu_deviceptr();
        let mut documents = range.count;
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
        let mut ranked = workspace
            .ranker
            .rank_prefix(runtime, &workspace.totals, documents)?;
        if let Some(prefixes) = &workspace.prefixes {
            let partition = range.first / workspace.documents;
            let slot = (partition % 2) as usize;
            let mut previous = prefixes[slot ^ 1].cu_deviceptr();
            let mut local = ranked.cu_deviceptr();
            let mut merged = prefixes[slot].cu_deviceptr();
            let mut previous_len = workspace.candidates.min(range.first);
            let mut local_len = workspace.candidates.min(documents);
            let mut keep = workspace.candidates;
            let mut first = range.first;
            let mut args = [
                arg(&mut previous),
                arg(&mut local),
                arg(&mut merged),
                arg(&mut previous_len),
                arg(&mut local_len),
                arg(&mut keep),
                arg(&mut first),
            ];
            // SAFETY: both input prefixes are sorted and the prior prefix
            // contains exactly min(candidates, first) initialized keys.
            unsafe {
                launch(
                    runtime,
                    &runtime.search.merge_prefixes,
                    grid(previous_len as usize + local_len as usize)?,
                    LANES,
                    &mut args,
                )?;
            }
            if range.first + documents < self.documents.count {
                return Ok(None);
            }
            ranked = &prefixes[slot];
        }
        Ok(Some(ranked))
    }

    #[allow(clippy::too_many_arguments)]
    fn fused_doc_topk_and_emit(
        &self,
        workspace: &SearchWorkspace,
        mse: u64,
        token_mask_ptr: u64,
        documents: DocumentRange,
        tokens: usize,
        out_slots_ptr: u64,
        output_ptr: u64,
        limit: u32,
    ) -> Result<()> {
        let partials = workspace
            .doc_partials
            .as_ref()
            .context("Missing fused doc top-k partials buffer")?;
        let keep = workspace.candidates.min(documents.count);
        let (blocks, docs_per_thread) = doc_partials_shape(documents.count, keep);

        let mut deltas_ptr = workspace.token.maxima.cu_deviceptr();
        let mut mse_ptr = mse;
        let mut mask_ptr = token_mask_ptr;
        let mut partials_ptr = partials.cu_deviceptr();
        let mut docs = documents.count;
        let mut token_count = u32::try_from(tokens)?;
        let mut keep_u32 = keep;
        let mut r_u32 = docs_per_thread;
        let mut clear_deltas = 1u32;
        let mut args1 = [
            arg(&mut deltas_ptr),
            arg(&mut mse_ptr),
            arg(&mut mask_ptr),
            arg(&mut partials_ptr),
            arg(&mut docs),
            arg(&mut token_count),
            arg(&mut keep_u32),
            arg(&mut r_u32),
            arg(&mut clear_deltas),
        ];
        // SAFETY: maxima holds tokens * docs entries and partials holds blocks * keep keys.
        unsafe {
            launch(
                &self.runtime,
                &self.runtime.search.doc_sum_block_topk,
                blocks,
                LANES,
                &mut args1,
            )?;
        }

        let mut partials_in = partials.cu_deviceptr();
        let mut num_blocks_u32 = blocks;
        let mut cands_u32 = keep;
        let mut ids_ptr = self.documents.pointer();
        let mut deleted_ptr = workspace.deleted.cu_deviceptr();
        let mut deleted_count = workspace.deleted.len() as u64;
        let mut slots_out = out_slots_ptr;
        let mut final_out = output_ptr;
        let mut limit_u32 = limit;
        let mut args2 = [
            arg(&mut partials_in),
            arg(&mut num_blocks_u32),
            arg(&mut cands_u32),
            arg(&mut ids_ptr),
            arg(&mut deleted_ptr),
            arg(&mut deleted_count),
            arg(&mut slots_out),
            arg(&mut final_out),
            arg(&mut limit_u32),
        ];
        // SAFETY: partials contains total_partials valid keys (padded with i64::MIN);
        // exactly one of out_slots_ptr or output_ptr is non-null and covers limit outputs.
        unsafe {
            launch(
                &self.runtime,
                &self.runtime.search.finalize_doc_topk,
                1,
                LANES,
                &mut args2,
            )
        }
    }

    pub(super) fn finish_document_range(
        &self,
        workspace: &SearchWorkspace,
        range: DocumentRange,
        query: usize,
    ) -> Result<()> {
        let Some(ranked) = self.rank_document_range(workspace, range)? else {
            return Ok(());
        };
        let result = workspace
            .output
            .slice(query * workspace.k * 2..(query + 1) * workspace.k * 2)?;
        // SAFETY: this query owns the output slice, and the rank run and
        // tombstones were initialized on this stream.
        unsafe {
            self.runtime.write_ranked_results(
                ranked,
                self.documents.pointer(),
                Some(&workspace.deleted),
                result.cu_deviceptr(),
                workspace.candidates,
                u32::try_from(workspace.k)?,
            )
        }
    }
}

#[cfg(feature = "native-python")]
#[repr(C)]
#[derive(Clone, Copy, DeviceCopy)]
pub(super) struct CpuPosting {
    pub(super) pid: i64,
    pub(super) score: f32,
    pub(super) token: u32,
}

pub(super) struct SearchWorkspace {
    pub(super) token: TokenWorkspace,
    totals: DeviceBuffer<f32>,
    output: DeviceBuffer<i64>,
    deleted: DeviceBuffer<i64>,
    ranker: ScoreRanker,
    doc_partials: Option<DeviceBuffer<i64>>,
    prefixes: Option<[DeviceBuffer<i64>; 2]>,
    refine: Option<RefineWorkspace>,
    k: usize,
    candidates: u32,
    documents: u32,
    pub(super) batch: usize,
}

impl SearchWorkspace {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        index: &CudaIndex,
        tokens: usize,
        options: &CudaSearchOptions,
        selection: SelectionOptions,
        probe_budget: ProbeBudget,
        plan: SearchPlan,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Self> {
        let stream = &index.runtime.compute_stream;
        let total_docs = index.documents.count as usize;
        let docs = plan.documents as usize;
        let mut deleted = index.deleted.iter().copied().collect::<Vec<_>>();
        deleted.sort_unstable();
        let (k, candidates) = rank_limits(options, index.documents.count, deleted.len());
        let refine_depth = effective_refine_depth(options.refine_candidates, k).min(total_docs);
        let deleted = DeviceBuffer::from_host(stream, &deleted)?;
        let output_len = k
            .checked_mul(plan.batch)
            .and_then(|n| n.checked_mul(2))
            .context("CUDA result size overflow")?;
        let refine = if refine_depth > 0 {
            let (maxima_tokens, refine_batch) = if plan.batch_selection {
                (tokens, plan.batch)
            } else {
                (plan.tokens, 1)
            };
            Some(RefineWorkspace::new(
                stream,
                refine_depth,
                k,
                maxima_tokens,
                refine_batch,
                !plan.batch_selection,
            )?)
        } else {
            None
        };
        let partials_len = if plan.batch_selection && docs == total_docs && plan.tokens >= tokens {
            doc_partials_capacity(plan.documents, candidates.min(plan.documents))
        } else {
            0
        };
        // SAFETY: each scratch allocation is initialized by its first producer
        // and used only on this allocation stream.
        unsafe {
            Ok(Self {
                token: TokenWorkspace::new(
                    index,
                    tokens,
                    options,
                    selection,
                    probe_budget,
                    plan,
                    subsets,
                )?,
                totals: DeviceBuffer::uninitialized_async(stream, docs + 1)?,
                output: DeviceBuffer::uninitialized_async(stream, output_len)?,
                deleted,
                ranker: ScoreRanker::new(stream, plan.documents, candidates.min(plan.documents))?,
                doc_partials: if partials_len > 0 {
                    Some(DeviceBuffer::uninitialized_async(stream, partials_len)?)
                } else {
                    None
                },
                prefixes: if docs < total_docs {
                    Some([
                        DeviceBuffer::uninitialized_async(stream, candidates as usize)?,
                        DeviceBuffer::uninitialized_async(stream, candidates as usize)?,
                    ])
                } else {
                    None
                },
                refine,
                k,
                candidates,
                documents: plan.documents,
                batch: plan.batch,
            })
        }
    }

    pub(super) fn sum_token_tile(
        &self,
        runtime: &CudaRuntime,
        mse: u64,
        documents: DocumentRange,
        count: usize,
        first: bool,
    ) -> Result<()> {
        let mut ptrs = [
            self.token.maxima.cu_deviceptr(),
            mse,
            self.totals.cu_deviceptr(),
        ];
        let mut docs = documents.count;
        let mut token_count = u32::try_from(count)?;
        let mut reset = u32::from(first);
        let mut clear_deltas = 1u32;
        let mut args = ptrs.iter_mut().map(arg).collect::<Vec<_>>();
        args.extend([
            arg(&mut docs),
            arg(&mut token_count),
            arg(&mut reset),
            arg(&mut clear_deltas),
        ]);
        // SAFETY: maxima contains count token rows, and MSE covers those tokens.
        unsafe {
            launch(
                runtime,
                &runtime.search.sum,
                grid(docs as usize + 1)?,
                LANES,
                &mut args,
            )
        }
    }

    pub(super) fn document_ranges(
        &self,
        total: u32,
    ) -> impl Iterator<Item = DocumentRange> + use<> {
        let width = self.documents;
        (0..total)
            .step_by(width as usize)
            .map(move |first| DocumentRange {
                first,
                count: width.min(total - first),
            })
    }

    pub(super) fn read_results(
        &self,
        runtime: &CudaRuntime,
        batch: usize,
    ) -> Result<Vec<CpuSearchResult>> {
        read_ranked_results(runtime, &self.output, batch, self.k)
    }
}

impl CudaRuntime {
    /// Rank keys, PID table and tombstones must be readable on this stream.
    /// The caller reserves 2 * k i64 entries at output for the whole result.
    pub(super) unsafe fn write_ranked_results(
        &self,
        ranked: &DeviceBuffer<i64>,
        ids: u64,
        deleted: Option<&DeviceBuffer<i64>>,
        output: u64,
        mut candidates: u32,
        mut k: u32,
    ) -> Result<()> {
        let mut pointers = [
            ranked.cu_deviceptr(),
            ids,
            deleted.map_or(0, DeviceBuffer::cu_deviceptr),
            output,
        ];
        let mut args = pointers.iter_mut().map(arg).collect::<Vec<_>>();
        let mut deleted = deleted.map_or(0, |ids| ids.len() as u64);
        args.extend([arg(&mut candidates), arg(&mut deleted), arg(&mut k)]);
        unsafe { launch(self, &self.search.write, 1, 1, &mut args) }
    }
}

pub(super) fn read_ranked_results(
    runtime: &CudaRuntime,
    output: &DeviceBuffer<i64>,
    batch: usize,
    k: usize,
) -> Result<Vec<CpuSearchResult>> {
    let len = batch * k * 2;
    let view = output.slice(0..len)?;
    // SAFETY: the result kernels initialized the entire prefix and share
    // its allocation and stream with this read.
    let prefix = unsafe { DeviceBuffer::<i64>::from_storage_copy(view.storage().clone(), len)? };
    let output = prefix.to_host_vec(&runtime.compute_stream)?;
    Ok(output
        .chunks_exact(k * 2)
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

pub(super) struct TokenWorkspace {
    pub(super) maxima: DeviceBuffer<u32>,
    pub(super) lut: DeviceBuffer<f32>,
    pub(super) cap_q_tan: Option<DeviceBuffer<f32>>,
    pub(super) cap_q_alpha: Option<DeviceBuffer<f32>>,
    allowed: DeviceBuffer<u8>,
    filter_upload: DeviceBuffer<i64>,
    pub(super) ranges: SearchRangeScratch,
    pub(super) tile: usize,
    score_grid: u32,
}

impl TokenWorkspace {
    pub(super) fn cap_scratch(&self) -> Option<(&DeviceBuffer<f32>, &DeviceBuffer<f32>)> {
        self.cap_q_tan.as_ref().zip(self.cap_q_alpha.as_ref())
    }

    pub(super) fn cap_alpha_ptr(&self) -> u64 {
        self.cap_q_alpha
            .as_ref()
            .map_or(0, DeviceBuffer::cu_deviceptr)
    }

    pub(super) fn cap_alpha_ptr_at(&self, token_offset: usize) -> u64 {
        self.cap_q_alpha.as_ref().map_or(0, |buf| {
            buf.cu_deviceptr() + (token_offset * size_of::<f32>()) as u64
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        index: &CudaIndex,
        tokens: usize,
        options: &CudaSearchOptions,
        selection: SelectionOptions,
        probe_budget: ProbeBudget,
        plan: SearchPlan,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Self> {
        let docs = plan.documents as usize;
        let tile = plan.tokens;
        let (lut_tokens, range_tokens) = if plan.batch_selection {
            (tokens.saturating_mul(plan.batch), tokens)
        } else {
            (tile, tile)
        };
        let lut_len = lut_tokens
            .checked_mul(index.lut_floats_per_token())
            .context("Query LUT size overflow")?;
        let wave_blocks = index.runtime.sm_count.saturating_mul(6).max(1);
        let score_grid = (options.max_rows_per_query.div_ceil(LANES as usize) as u32)
            .min(wave_blocks)
            .max(1);
        let stream = &index.runtime.compute_stream;
        let filter_len = subsets.map_or(0, |sets| sets.iter().map(Vec::len).max().unwrap_or(0));
        let filter_upload = DeviceBuffer::zeroed(stream, filter_len.min(docs).min(UPLOAD_CHUNK))?;
        let cells_per_query = probe_budget.cells_for(range_tokens, selection.nprobe);
        // SAFETY: maxima is asynchronously zeroed once at workspace creation;
        // primary reduction kernels clear touched entries on read so subsequent
        // queries avoid per-query memsets and synchronous cuMemAlloc_v2 calls.
        unsafe {
            let maxima = DeviceBuffer::uninitialized_async(stream, tile * docs)?;
            clear(&index.runtime, &maxima, tile * docs)?;
            let (cap_q_tan, cap_q_alpha) = if index.metadata.cap_codec.is_some() {
                (
                    Some(DeviceBuffer::uninitialized_async(
                        stream,
                        lut_tokens * index.metadata.dim,
                    )?),
                    Some(DeviceBuffer::uninitialized_async(stream, lut_tokens)?),
                )
            } else {
                (None, None)
            };
            Ok(Self {
                maxima,
                lut: DeviceBuffer::uninitialized_async(stream, lut_len)?,
                cap_q_tan,
                cap_q_alpha,
                allowed: DeviceBuffer::uninitialized_async(
                    stream,
                    if subsets.is_some() { docs } else { 0 },
                )?,
                filter_upload,
                ranges: SearchRangeScratch::new(
                    &index.runtime,
                    index.metadata.dim,
                    index.metadata.num_centroids,
                    range_tokens,
                    if plan.batch_selection { plan.batch } else { 1 },
                    selection,
                    probe_budget.max_token_nprobe,
                    cells_per_query,
                )?,
                tile,
                score_grid,
            })
        }
    }
}

#[derive(Clone, Copy)]
pub(super) struct DocumentRange {
    pub(super) first: u32,
    pub(super) count: u32,
}

impl DocumentRange {
    fn ids(self, index: &CudaIndex) -> u64 {
        let ptr = index.documents.pointer();
        if ptr == 0 {
            0
        } else {
            ptr + u64::from(self.first) * size_of::<i64>() as u64
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct AdaptiveScatterArgs {
    pub(super) token_cell_offsets: u64,
    pub(super) cell_tokens: u64,
    pub(super) cell_offset_base: u32,
    pub(super) token_base: u32,
}

pub(super) struct DeviceAdaptiveProbes {
    pub(super) plan: AdaptiveProbePlan,
    token_nprobes: DeviceBuffer<u32>,
    batch_probe_offsets: DeviceBuffer<u32>,
    local_offsets: DeviceBuffer<u32>,
    cell_tokens: DeviceBuffer<u32>,
}

impl DeviceAdaptiveProbes {
    pub(super) fn upload(runtime: &CudaRuntime, plan: AdaptiveProbePlan) -> Result<Self> {
        let stream = &runtime.compute_stream;
        let token_nprobes = DeviceBuffer::from_host(stream, &plan.token_nprobes)?;
        let batch_probe_offsets = DeviceBuffer::from_host(stream, &plan.batch_probe_offsets)?;
        let local_offsets = DeviceBuffer::from_host(stream, &plan.local_offsets)?;
        let cell_tokens = DeviceBuffer::from_host(stream, &plan.cell_tokens)?;
        Ok(Self {
            plan,
            token_nprobes,
            batch_probe_offsets,
            local_offsets,
            cell_tokens,
        })
    }

    #[cfg(feature = "native-python")]
    pub(super) fn upload_ref(runtime: &CudaRuntime, plan: &AdaptiveProbePlan) -> Result<Self> {
        Self::upload(
            runtime,
            AdaptiveProbePlan {
                token_nprobes: plan.token_nprobes.clone(),
                max_token_nprobe: plan.max_token_nprobe,
                cells_per_query: plan.cells_per_query,
                local_offsets: plan.local_offsets.clone(),
                batch_probe_offsets: plan.batch_probe_offsets.clone(),
                cell_tokens: plan.cell_tokens.clone(),
            },
        )
    }

    pub(super) fn batch_selection_args(
        &self,
        first_query: usize,
        num_queries: usize,
        tokens: usize,
    ) -> AdaptiveSelectionArgs {
        let tok_off = (first_query * tokens * size_of::<u32>()) as u64;
        AdaptiveSelectionArgs {
            token_nprobes: self.token_nprobes.cu_deviceptr() + tok_off,
            probe_offsets: self.batch_probe_offsets.cu_deviceptr() + tok_off,
            probe_offset_base: (first_query * self.plan.cells_per_query) as u32,
            max_token_nprobe: self.plan.max_token_nprobe,
            total_cells: num_queries * self.plan.cells_per_query,
        }
    }

    pub(super) fn tile_selection_args(
        &self,
        query: usize,
        start_token: usize,
        count_tokens: usize,
        tokens: usize,
    ) -> (AdaptiveSelectionArgs, usize) {
        let tok_off = ((query * tokens + start_token) * size_of::<u32>()) as u64;
        let q_off_base = query * (tokens + 1);
        let tile_cell_base = self.plan.local_offsets[q_off_base + start_token];
        let tile_cell_end = self.plan.local_offsets[q_off_base + start_token + count_tokens];
        let tile_cells = (tile_cell_end - tile_cell_base) as usize;
        let args = AdaptiveSelectionArgs {
            token_nprobes: self.token_nprobes.cu_deviceptr() + tok_off,
            probe_offsets: self.batch_probe_offsets.cu_deviceptr() + tok_off,
            probe_offset_base: (query * self.plan.cells_per_query) as u32 + tile_cell_base,
            max_token_nprobe: self.plan.max_token_nprobe,
            total_cells: tile_cells,
        };
        (args, tile_cells)
    }

    pub(super) fn batch_scatter_args(&self, query: usize, tokens: usize) -> AdaptiveScatterArgs {
        AdaptiveScatterArgs {
            token_cell_offsets: self.local_offsets.cu_deviceptr()
                + (query * (tokens + 1) * size_of::<u32>()) as u64,
            cell_tokens: self.cell_tokens.cu_deviceptr()
                + (query * self.plan.cells_per_query * size_of::<u32>()) as u64,
            cell_offset_base: 0,
            token_base: 0,
        }
    }

    pub(super) fn tile_scatter_args(
        &self,
        query: usize,
        start_token: usize,
        tokens: usize,
    ) -> AdaptiveScatterArgs {
        let q_off_base = query * (tokens + 1);
        let tile_cell_base = self.plan.local_offsets[q_off_base + start_token];
        AdaptiveScatterArgs {
            token_cell_offsets: self.local_offsets.cu_deviceptr()
                + ((q_off_base + start_token) * size_of::<u32>()) as u64,
            cell_tokens: self.cell_tokens.cu_deviceptr()
                + ((query * self.plan.cells_per_query + tile_cell_base as usize) * size_of::<u32>())
                    as u64,
            cell_offset_base: tile_cell_base,
            token_base: start_token as u32,
        }
    }
}

pub(super) fn query_subset(subsets: Option<&[Vec<i64>]>, query: usize) -> Option<&[i64]> {
    subsets.map(|sets| sets[if sets.len() == 1 { 0 } else { query }].as_slice())
}

pub(super) struct QueryRanges {
    begins: u64,
    counts: u64,
    tile_ends: u64,
    ids: u64,
    scores: u64,
    mse: u64,
    nprobe: u32,
}

impl QueryRanges {
    pub(super) fn mse_at(&self, token: usize) -> u64 {
        self.mse + (token * size_of::<f32>()) as u64
    }

    pub(super) fn new(
        selected: &DeviceSelection,
        postings: &DevicePostingRanges,
        first_cell: usize,
        cells: usize,
        first_token: usize,
        tokens: usize,
        nprobe: usize,
    ) -> Result<Self> {
        let range = first_cell..first_cell + cells;
        Ok(Self {
            begins: postings.begins.slice(range.clone())?.cu_deviceptr(),
            counts: postings.counts.slice(range.clone())?.cu_deviceptr(),
            tile_ends: postings.tile_ends.slice(range.clone())?.cu_deviceptr(),
            ids: selected.ids.slice(range.clone())?.cu_deviceptr(),
            scores: selected.scores.slice(range)?.cu_deviceptr(),
            mse: selected
                .mse
                .slice(first_token..first_token + tokens)?
                .cu_deviceptr(),
            nprobe: u32::try_from(nprobe)?,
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
