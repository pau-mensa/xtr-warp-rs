//! Search whole posting lists across native CUDA and CPU snapshots.

use super::{
    index::DocumentIds,
    query::QueryInput,
    search::{
        query_subset, CpuPosting, DeviceAdaptiveProbes, DocumentRange, QueryRanges,
        SearchWorkspace, TokenWorkspace,
    },
    selector::DeviceSelection,
    transfer::copy_device_prefix,
    workspace::{ProbeBudget, SearchPlan, WorkspaceBudget, UPLOAD_CHUNK},
    CudaIndex, CudaSearchOptions, SelectionOptions,
};
use crate::backend::cpu::{
    index::CpuIndex,
    search::{finish_ranked, CpuSearchResult},
    CentroidLayout,
};
use crate::storage::{
    compacted::CompactedLayout,
    metadata::IndexMetadata,
    posting_map::{compute_inv_norm_scale, effective_refine_depth},
    posting_publish::read_guard,
    sharding::{shard_boundaries, SearchDevice},
};
use anyhow::{ensure, Context, Result};
use cuda_core::DeviceBuffer;
use std::borrow::Cow;
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

pub(crate) struct ShardedIndex {
    cuda: Vec<CudaIndex>,
    cpu: Option<CpuIndex>,
}

impl ShardedIndex {
    pub(crate) fn load(
        index: &Path,
        placements: &[(SearchDevice, f64)],
        mmap: bool,
    ) -> Result<Self> {
        let _publication = read_guard(index)?;
        let layout = CompactedLayout::open_locked(index)?;
        let ratios = placements
            .iter()
            .map(|(_, ratio)| *ratio)
            .collect::<Vec<_>>();
        let unique: HashSet<_> = placements.iter().map(|&(device, _)| device).collect();
        ensure!(
            unique.len() == placements.len(),
            "Duplicate physical devices in shard map"
        );
        let cells = shard_boundaries(&layout.offsets, &ratios)?;
        let documents = DocumentIds::load(&layout)?;
        let mut cpu = None;
        let mut cuda = Vec::new();
        for ((device, _), cells) in placements.iter().zip(cells) {
            match *device {
                SearchDevice::Cpu if !cells.is_empty() => {
                    cpu = Some(CpuIndex::load_partition(
                        index,
                        &layout,
                        cells,
                        CentroidLayout::Rows,
                        mmap,
                    )?);
                },
                SearchDevice::Cpu => (),
                SearchDevice::Cuda(ordinal) if cuda.is_empty() || !cells.is_empty() => {
                    cuda.push(CudaIndex::load_partition(
                        index, &layout, &documents, cells, ordinal,
                    )?);
                },
                SearchDevice::Cuda(_) => (),
            }
        }
        ensure!(!cuda.is_empty(), "A sharded CUDA index needs a CUDA device");
        Ok(Self { cuda, cpu })
    }

    pub(crate) fn dim(&self) -> usize {
        self.metadata().dim
    }

    pub(crate) fn metadata(&self) -> &IndexMetadata {
        self.cuda[0].metadata()
    }

    pub(crate) fn scoring_ordinal(&self) -> usize {
        self.cuda[0].ordinal()
    }

    pub(crate) fn runtime(&self) -> &super::CudaRuntime {
        &self.cuda[0].runtime
    }

    pub(crate) fn update_tombstones(&mut self, pids: &[i64]) {
        self.cuda[0].update_tombstones(pids);
    }

    pub(crate) fn search(
        &self,
        queries: &[f32],
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        self.search_input(QueryInput::Host(queries), batch, tokens, options, subsets)
    }

    pub(crate) fn search_prepared(
        &self,
        queries: &DeviceBuffer<f32>,
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        self.search_input(
            QueryInput::Device(queries, &self.cuda[0].runtime.compute_stream),
            batch,
            tokens,
            options,
            subsets,
        )
    }

    fn search_input(
        &self,
        queries: QueryInput<'_>,
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let (primary, others) = self
            .cuda
            .split_first()
            .context("Missing primary CUDA shard")?;
        if others.is_empty() && self.cpu.is_none() {
            return primary.search_input(queries, batch, tokens, options, subsets);
        }
        let dim = self.dim();
        let width = tokens.checked_mul(dim).context("Query shape overflow")?;
        ensure!(
            width.checked_mul(batch) == Some(queries.len()),
            "Query shape does not match buffer"
        );
        queries.check()?;
        let selection = primary.search_selection(batch, options, subsets)?;
        if batch == 0
            || tokens == 0
            || selection.nprobe == 0
            || options.k == 0
            || primary.documents.count == 0
        {
            return Ok(vec![CpuSearchResult::default(); batch]);
        }
        let refine_depth = effective_refine_depth(options.refine_candidates, options.k)
            .min(primary.documents.count as usize);
        let adaptive_plan =
            primary.compute_adaptive_plan(queries, batch, tokens, selection, options)?;
        let (probe_budget, primary_adaptive, secondary_adaptive) = match adaptive_plan {
            Some(plan) => {
                if plan.cells_per_query == 0 {
                    return Ok(vec![CpuSearchResult::default(); batch]);
                }
                let budget = ProbeBudget {
                    cells_per_query: Some(plan.cells_per_query),
                    max_token_nprobe: plan.max_token_nprobe,
                };
                let sec = others
                    .iter()
                    .map(|shard| {
                        Ok(Some(DeviceAdaptiveProbes::upload_ref(
                            &shard.runtime,
                            &plan,
                        )?))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let pri = DeviceAdaptiveProbes::upload(&primary.runtime, plan)?;
                (budget, Some(pri), sec)
            },
            None => (
                ProbeBudget::uniform(selection.nprobe),
                None,
                others.iter().map(|_| None).collect(),
            ),
        };
        if refine_depth > 0 {
            let stage1_options = CudaSearchOptions {
                k: refine_depth,
                max_candidates: options.max_candidates.max(refine_depth),
                refine_candidates: None,
                ..*options
            };
            let shortlists = self.search_stage1(
                primary,
                others,
                queries,
                batch,
                tokens,
                &stage1_options,
                selection,
                probe_budget,
                primary_adaptive.as_ref(),
                &secondary_adaptive,
                subsets,
            )?;
            return self.refine_shortlists(primary, others, queries, tokens, options.k, shortlists);
        }
        self.search_stage1(
            primary,
            others,
            queries,
            batch,
            tokens,
            options,
            selection,
            probe_budget,
            primary_adaptive.as_ref(),
            &secondary_adaptive,
            subsets,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn search_stage1(
        &self,
        primary: &CudaIndex,
        others: &[CudaIndex],
        queries: QueryInput<'_>,
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        selection: SelectionOptions,
        probe_budget: ProbeBudget,
        primary_adaptive: Option<&DeviceAdaptiveProbes>,
        secondary_adaptive: &[Option<DeviceAdaptiveProbes>],
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let budget = WorkspaceBudget::new(
            primary,
            others,
            options,
            selection,
            probe_budget,
            subsets,
            self.cpu.is_some(),
        )?;
        budget.run(batch.min(options.batch_size), tokens, |plan| {
            self.search_with_plan(
                primary,
                others,
                queries,
                batch,
                tokens,
                options,
                selection,
                probe_budget,
                primary_adaptive,
                secondary_adaptive,
                plan,
                subsets,
            )
        })
    }

    fn ensure_sharded_posting_maps(&self, primary: &CudaIndex, others: &[CudaIndex]) -> Result<()> {
        if primary.has_posting_map() {
            return Ok(());
        }
        let shared_scale = if primary.metadata.cap_codec.is_some() {
            None
        } else {
            let mut global_sample = primary.sample_inv_norms()?;
            for shard in others {
                global_sample.extend(shard.sample_inv_norms()?);
            }
            if let Some(cpu) = &self.cpu {
                global_sample.extend(cpu.sample_inv_norms()?);
            }
            Some(compute_inv_norm_scale(&global_sample))
        };
        primary.posting_map_with_scale(shared_scale)?;
        for shard in others {
            shard.posting_map_with_scale(shared_scale)?;
        }
        if let Some(cpu) = &self.cpu {
            cpu.posting_map_with_scale(shared_scale)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_shortlists(
        &self,
        primary: &CudaIndex,
        others: &[CudaIndex],
        queries: QueryInput<'_>,
        tokens: usize,
        top_k: usize,
        shortlists: Vec<CpuSearchResult>,
    ) -> Result<Vec<CpuSearchResult>> {
        self.ensure_sharded_posting_maps(primary, others)?;
        let dim = self.dim();
        let width = tokens * dim;
        let mut results = Vec::with_capacity(shortlists.len());
        let slot_of = |pid: i64| -> u32 {
            if pid < 0 {
                return u32::MAX;
            }
            match &primary.document_ids {
                DocumentIds::Dense(count) => u32::try_from(pid)
                    .ok()
                    .filter(|&slot| slot < *count)
                    .unwrap_or(u32::MAX),
                DocumentIds::Sparse(ids) => ids
                    .binary_search(&pid)
                    .ok()
                    .and_then(|pos| u32::try_from(pos).ok())
                    .unwrap_or(u32::MAX),
            }
        };

        let cpu_queries: Option<Cow<'_, [f32]>> = if self.cpu.is_some() {
            Some(match queries {
                QueryInput::Host(values) => Cow::Borrowed(values),
                QueryInput::Device(buf, stream) => Cow::Owned(buf.to_host_vec(stream)?),
            })
        } else {
            None
        };

        for (i, shortlist) in shortlists.into_iter().enumerate() {
            if shortlist.passage_ids.is_empty() {
                results.push(CpuSearchResult::default());
                continue;
            }
            let pids = shortlist.passage_ids;
            let num_cands = pids.len();
            let slots: Vec<u32> = pids.iter().map(|&pid| slot_of(pid)).collect();
            let span = i * width..(i + 1) * width;

            let (primary_maxima, primary_mask) =
                primary.refine_shard_token_maxima(queries, span.clone(), tokens, &slots)?;
            let total_entries = num_cands * tokens;
            if !others.is_empty() {
                // SAFETY: each transfer initializes all `total_entries` floats before combine.
                let incoming = unsafe {
                    DeviceBuffer::<f32>::uninitialized_async(
                        &primary.runtime.compute_stream,
                        total_entries,
                    )?
                };
                for shard in others {
                    let (shard_maxima, _) =
                        shard.refine_shard_token_maxima(queries, span.clone(), tokens, &slots)?;
                    copy_device_prefix(
                        &shard_maxima,
                        &shard.runtime.compute_stream,
                        &incoming,
                        &primary.runtime.compute_stream,
                        total_entries,
                    )?;
                    primary.combine_refine_maxima(&primary_maxima, &incoming, total_entries)?;
                }
            }
            let combined_tm = primary_maxima.to_host_vec(&primary.runtime.compute_stream)?;
            let mask = primary_mask.to_host_vec(&primary.runtime.compute_stream)?;
            // GPU refinement writes token-major `[t * num_cands + cand_idx]`; transpose
            // to candidate-major `[cand_idx * tokens + t]` for CPU shard merging and sum.
            let mut combined = vec![f32::NEG_INFINITY; total_entries];
            for t in 0..tokens {
                for cand_idx in 0..num_cands {
                    combined[cand_idx * tokens + t] = combined_tm[t * num_cands + cand_idx];
                }
            }

            if let (Some(cpu), Some(host_q)) = (&self.cpu, cpu_queries.as_deref()) {
                cpu.refine_token_maxima(&host_q[span], tokens, &pids, &mut combined)?;
            }

            let active_count = mask.iter().filter(|&&m| m != 0).count();
            let scored = pids.iter().enumerate().map(|(cand_idx, &pid)| {
                if active_count == 0 {
                    return (pid, f32::NEG_INFINITY);
                }
                let row = &combined[cand_idx * tokens..(cand_idx + 1) * tokens];
                let mut sum = 0.0f32;
                for (t, &active) in mask.iter().enumerate() {
                    if active != 0 {
                        let m = row[t];
                        if !m.is_finite() {
                            return (pid, f32::NEG_INFINITY);
                        }
                        sum += m;
                    }
                }
                (pid, sum)
            });
            results.push(finish_ranked(scored, top_k, num_cands, &primary.deleted));
        }
        Ok(results)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_with_plan(
        &self,
        primary: &CudaIndex,
        others: &[CudaIndex],
        queries: QueryInput<'_>,
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        selection: SelectionOptions,
        probe_budget: ProbeBudget,
        primary_adaptive: Option<&DeviceAdaptiveProbes>,
        secondary_adaptive: &[Option<DeviceAdaptiveProbes>],
        plan: SearchPlan,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let dim = self.dim();
        let width = tokens * dim;
        let workspace = SearchWorkspace::new(
            primary,
            tokens,
            options,
            selection,
            probe_budget,
            plan,
            subsets,
        )?;
        let tile = workspace.token.tile;
        let secondary = others
            .iter()
            .map(|index| {
                TokenWorkspace::new(
                    index,
                    tokens,
                    options,
                    selection,
                    probe_budget,
                    plan,
                    subsets,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let incoming = if others.is_empty() {
            None
        } else {
            // SAFETY: each transfer initializes the prefix that the combine
            // kernel reads on the allocation stream.
            Some(unsafe {
                DeviceBuffer::uninitialized_async(
                    &primary.runtime.compute_stream,
                    workspace.token.maxima.len(),
                )?
            })
        };
        let cpu_upload = self
            .cpu
            .as_ref()
            .map(|_| {
                DeviceBuffer::zeroed(
                    &primary.runtime.compute_stream,
                    (plan.documents as usize).min(UPLOAD_CHUNK),
                )
            })
            .transpose()?;

        let mut output = Vec::with_capacity(batch);
        let mut cpu_candidates = Vec::new();
        for i in 0..batch {
            let filter = query_subset(subsets, i);
            let cpu_filter = self
                .cpu
                .as_ref()
                .and_then(|_| filter.map(|pids| pids.iter().copied().collect()));
            let slot = i % plan.batch;
            for documents in workspace.document_ranges(primary.documents.count) {
                if let Some(pids) = filter {
                    for (index, scratch) in std::iter::once((primary, &workspace.token))
                        .chain(others.iter().zip(&secondary))
                    {
                        index.upload_subset(scratch, documents, pids)?;
                    }
                }
                for start in (0..tokens).step_by(tile) {
                    let count = tile.min(tokens - start);
                    let offset = i * width + start * dim;
                    let span = offset..offset + count * dim;
                    primary.with_scored_tile(
                        &workspace.token,
                        queries,
                        span.clone(),
                        selection,
                        primary_adaptive.map(|a| (a, i, start, tokens)),
                        documents,
                        filter.is_some(),
                        false,
                        |device_query, selected, ranges| {
                            if let Some(incoming) = &incoming {
                                for ((index, scratch), shard_adaptive) in
                                    others.iter().zip(&secondary).zip(secondary_adaptive)
                                {
                                    index.with_scored_tile(
                                        scratch,
                                        queries,
                                        span.clone(),
                                        selection,
                                        shard_adaptive.as_ref().map(|a| (a, i, start, tokens)),
                                        documents,
                                        filter.is_some(),
                                        true,
                                        |_, _, _| {
                                            copy_device_prefix(
                                                &scratch.maxima,
                                                &index.runtime.compute_stream,
                                                incoming,
                                                &primary.runtime.compute_stream,
                                                count * documents.count as usize,
                                            )?;
                                            primary.combine_maxima(
                                                &workspace.token,
                                                incoming,
                                                documents,
                                                count,
                                            )
                                        },
                                    )?;
                                }
                            }
                            if let Some((cpu, upload)) = self.cpu.as_ref().zip(cpu_upload.as_ref())
                            {
                                score_cpu_tile(
                                    cpu,
                                    primary,
                                    &workspace.token,
                                    documents,
                                    queries,
                                    device_query,
                                    span,
                                    selection,
                                    primary_adaptive.map(|a| (&a.plan, i, start, tokens)),
                                    selected,
                                    ranges,
                                    upload,
                                    &mut cpu_candidates,
                                    cpu_filter.as_ref(),
                                )?;
                            }
                            workspace.sum_token_tile(
                                &primary.runtime,
                                ranges.mse_at(0),
                                documents,
                                count,
                                start == 0,
                            )
                        },
                    )?;
                }
                primary.finish_document_range(&workspace, documents, slot)?;
            }
            if slot + 1 == plan.batch || i + 1 == batch {
                output.extend(workspace.read_results(&primary.runtime, slot + 1)?);
            }
        }
        Ok(output)
    }
}

#[allow(clippy::too_many_arguments)]
fn score_cpu_tile(
    cpu: &CpuIndex,
    index: &CudaIndex,
    workspace: &TokenWorkspace,
    documents: DocumentRange,
    query: QueryInput<'_>,
    device_query: &DeviceBuffer<f32>,
    span: Range<usize>,
    options: SelectionOptions,
    adaptive_tile: Option<(
        &crate::storage::pole::AdaptiveProbePlan,
        usize,
        usize,
        usize,
    )>,
    selected: &DeviceSelection,
    ranges: &QueryRanges,
    upload: &DeviceBuffer<CpuPosting>,
    candidates: &mut Vec<CpuPosting>,
    filter: Option<&HashSet<i64>>,
) -> Result<()> {
    let dim = index.metadata().dim;
    let selected = selected.read(&index.runtime.compute_stream)?;
    let tile_query: Cow<'_, [f32]> = match query {
        QueryInput::Host(values) => Cow::Borrowed(&values[span]),
        QueryInput::Device(_, _) => {
            Cow::Owned(device_query.to_host_vec(&index.runtime.compute_stream)?)
        },
    };
    for (token, embedding) in tile_query.chunks_exact(dim).enumerate() {
        let cells = match adaptive_tile {
            Some((plan, q_idx, start_tok, total_tokens)) => {
                let q_base = q_idx * (total_tokens + 1);
                let tile_base = plan.local_offsets[q_base + start_tok];
                let lo = (plan.local_offsets[q_base + start_tok + token] - tile_base) as usize;
                let hi = (plan.local_offsets[q_base + start_tok + token + 1] - tile_base) as usize;
                lo..hi
            },
            None => token * options.nprobe..(token + 1) * options.nprobe,
        };
        if cells.is_empty() {
            continue;
        }
        cpu.score_selected_token(
            embedding,
            &selected.ids[cells.clone()],
            &selected.scores[cells.clone()],
            &selected.valid[cells],
            filter,
            |pid, score| {
                candidates.push(CpuPosting {
                    pid,
                    score,
                    token: token as u32,
                });
                if candidates.len() == upload.len() {
                    index.scatter_cpu_postings(workspace, ranges, documents, upload, candidates)?;
                    candidates.clear();
                }
                Ok(())
            },
        )?;
    }
    index.scatter_cpu_postings(workspace, ranges, documents, upload, candidates)?;
    candidates.clear();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cuda::{index::DeviceDocumentIds, CudaRuntime};

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn combines_token_maxima_from_separate_streams_before_top_k() -> Result<()> {
        // Both independently loaded shards can run on one physical GPU in
        // this fixture. Each has a local winner, but PID 0 wins overall.
        let make = |token: usize| -> Result<_> {
            let mut runtime = CudaRuntime::new(0)?;
            let centroids = runtime.upload_centroids(&[0.0; 4], 2)?;
            let sizes = runtime.upload_posting_sizes(&[2, 2])?;
            let counts = if token == 0 { [2, 0] } else { [0, 2] };
            let local_sizes = Some(runtime.upload_posting_sizes(&counts)?);
            let mut weights = [0.0; 16];
            weights[8] = 0.6;
            weights[4] = 1.0;
            let ids = [0i32, token as i32 + 1];
            let bytes = ids
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>();
            let packed = if token == 0 {
                [0x10, 0x20]
            } else {
                [0x01, 0x02]
            };
            let stream = &runtime.compute_stream;
            Ok(CudaIndex {
                centroids,
                sizes,
                local_sizes,
                local_cell_sizes: counts.to_vec(),
                pids: DeviceBuffer::from_host(stream, &bytes)?,
                residuals: DeviceBuffer::from_host(stream, &packed)?,
                cap_scales: None,
                cap_w_device: None,
                cap_sign: 1.0,
                centroid_alphas: None,
                weights: DeviceBuffer::from_host(stream, &weights)?,
                deleted: HashSet::new(),
                pole_u1: vec![0.0; 2],
                pole_device: DeviceBuffer::from_host(stream, &[0.0f32; 2])?,
                doc_mean_norm: 0.0,
                document_ids: DocumentIds::Dense(9),
                documents: DeviceDocumentIds {
                    count: 9,
                    sparse: None,
                },
                posting_map: std::sync::Mutex::new(None),
                metadata: IndexMetadata {
                    version: Some(crate::storage::metadata::LIBRARY_VERSION.to_owned()),
                    num_chunks: 0,
                    nbits: 4,
                    num_partitions: 2,
                    num_embeddings: 4,
                    avg_doclen: 1.0,
                    num_passages: 3,
                    next_passage_id: 3,
                    num_centroids: 2,
                    dim: 2,
                    created_at: String::new(),
                    doc_mean_norm: 0.0,
                    angular_kmeans: false,
                    prune_beta: 0.0,
                    cap_codec: None,
                },
                runtime,
            })
        };
        let mut index = ShardedIndex {
            cuda: vec![make(0)?, make(1)?],
            cpu: None,
        };
        let options = CudaSearchOptions {
            selection: SelectionOptions {
                bound: 2,
                nprobe: 2,
                t_prime: 5,
                threshold: 0.0,
            },
            k: 1,
            ..Default::default()
        };
        let query = [1.0, 0.0, 0.0, 1.0];
        let result = index.search(&query, 1, 2, &options, None)?;
        assert_eq!(result[0].passage_ids, [0]);
        assert_eq!(result[0].scores, [1.2]);

        // Stage-2 refinement across two CUDA shards takes element-wise max per
        // query token across shards BEFORE summing over query tokens.
        // PID 0 has token 0 on shard 0 ([0.6, 0.0] -> normalized [1.0, 0.0]) and
        // token 1 on shard 1 ([0.0, 0.6] -> normalized [0.0, 1.0]) => exact MaxSim = 2.0.
        // PID 1 only has token 0 on shard 0 ([1.0, 0.0]) => MaxSim = 1.0 + 0.0 = 1.0.
        // PID 2 only has token 1 on shard 1 ([0.0, 1.0]) => MaxSim = 0.0 + 1.0 = 1.0.
        let refined_opts = CudaSearchOptions {
            k: 3,
            refine_candidates: Some(3),
            ..options
        };
        let refined = index.search(&query, 1, 2, &refined_opts, None)?;
        assert_eq!(refined[0].passage_ids, [0, 1, 2]);
        assert!((refined[0].scores[0] - 2.0).abs() < 1e-4);
        assert!((refined[0].scores[1] - 1.0).abs() < 1e-4);
        assert!((refined[0].scores[2] - 1.0).abs() < 1e-4);

        index.update_tombstones(&[0]);
        let result = index.search(&query, 1, 2, &options, None)?;
        assert_eq!(result[0].passage_ids, [1]);
        assert_eq!(result[0].scores, [1.0]);
        let constrained = CudaSearchOptions {
            cuda_workspace_bytes: Some(343),
            ..options
        };
        let budget = WorkspaceBudget::new(
            &index.cuda[0],
            &index.cuda[1..],
            &constrained,
            constrained.selection,
            ProbeBudget::uniform(constrained.selection.nprobe),
            None,
            false,
        )?;
        assert_eq!(budget.plan(1, 2)?.documents, 1);
        assert_eq!(index.search(&query, 1, 2, &constrained, None)?, result);
        let budgeted = CudaSearchOptions {
            max_candidates: 1,
            ..constrained
        };
        assert!(index.search(&query, 1, 2, &budgeted, None)?[0]
            .passage_ids
            .is_empty());

        let attempts = std::cell::Cell::new(0);
        WorkspaceBudget::new(
            &index.cuda[0],
            &index.cuda[1..],
            &options,
            options.selection,
            ProbeBudget::uniform(options.selection.nprobe),
            None,
            false,
        )?
        .run(1, 2, |plan| {
            attempts.set(attempts.get() + 1);
            if attempts.get() == 1 {
                assert_eq!(plan.documents, 9);
                Err(
                    cuda_core::DriverError(cuda_core::sys::cudaError_enum_CUDA_ERROR_OUT_OF_MEMORY)
                        .into(),
                )
            } else {
                assert!(plan.documents < 9);
                Ok(())
            }
        })?;
        assert_eq!(attempts.get(), 2);
        Ok(())
    }
}
