//! Search whole posting lists across native CUDA and CPU snapshots.

use super::{
    index::DocumentIds,
    query::QueryInput,
    search::{
        query_subset, CpuPosting, DocumentRange, QueryRanges, SearchWorkspace, TokenWorkspace,
    },
    selector::DeviceSelection,
    transfer::copy_device_prefix,
    workspace::{SearchPlan, WorkspaceBudget, UPLOAD_CHUNK},
    CudaIndex, CudaSearchOptions, SelectionOptions,
};
use crate::backend::cpu::{index::CpuIndex, search::CpuSearchResult, CentroidLayout};
use crate::storage::{
    compacted::CompactedLayout,
    metadata::IndexMetadata,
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
        let budget = WorkspaceBudget::new(
            primary,
            others,
            options,
            selection,
            subsets,
            self.cpu.is_some(),
        )?;
        budget.run(batch.min(options.batch_size), tokens, |plan| {
            self.search_with_plan(
                primary, others, queries, batch, tokens, options, selection, plan, subsets,
            )
        })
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
        plan: SearchPlan,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let dim = self.dim();
        let width = tokens * dim;
        let workspace = SearchWorkspace::new(primary, tokens, options, selection, plan, subsets)?;
        let tile = workspace.token.tile;
        let secondary = others
            .iter()
            .map(|index| TokenWorkspace::new(index, tokens, options, selection, plan, subsets))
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
                        documents,
                        filter.is_some(),
                        |device_query, selected, ranges| {
                            if let Some(incoming) = &incoming {
                                for (index, scratch) in others.iter().zip(&secondary) {
                                    index.with_scored_tile(
                                        scratch,
                                        queries,
                                        span.clone(),
                                        selection,
                                        documents,
                                        filter.is_some(),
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
        let cells = token * options.nprobe..(token + 1) * options.nprobe;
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
                pid_width: 4,
                pids: DeviceBuffer::from_host(stream, &bytes)?,
                residuals: DeviceBuffer::from_host(stream, &packed)?,
                weights: DeviceBuffer::from_host(stream, &weights)?,
                deleted: HashSet::new(),
                documents: DeviceDocumentIds {
                    count: 9,
                    sparse: None,
                },
                metadata: IndexMetadata {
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
