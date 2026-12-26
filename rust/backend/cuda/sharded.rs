//! Search whole posting lists across native CUDA and CPU snapshots.

use super::{
    index::DocumentIds,
    query::QueryInput,
    ranges::RangeShape,
    search::{CpuPosting, QueryRanges, SearchWorkspace, TokenWorkspace},
    selector::DeviceSelection,
    transfer::copy_device_prefix,
    CudaIndex, CudaSearchOptions, DenseKernel, SelectionOptions,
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
        let device_batch = options.batch_size.min(batch);
        let workspace =
            SearchWorkspace::new(primary, tokens, options, device_batch, subsets.is_some())?;
        let tile = workspace.token.tile;
        let secondary = others
            .iter()
            .map(|index| TokenWorkspace::new(index, tile, options, subsets.is_some()))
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

        let mut output = Vec::with_capacity(batch);
        let mut cpu_candidates = Vec::new();
        for i in 0..batch {
            let filter = subsets.map(|sets| &sets[if sets.len() == 1 { 0 } else { i }]);
            let cpu_filter = self
                .cpu
                .as_ref()
                .and_then(|_| filter.map(|pids| pids.iter().copied().collect()));
            let _filters = filter
                .map(|pids| {
                    std::iter::once((primary, &workspace.token))
                        .chain(others.iter().zip(&secondary))
                        .map(|(index, scratch)| index.upload_subset(scratch, pids))
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?;

            for start in (0..tokens).step_by(tile) {
                let count = tile.min(tokens - start);
                let offset = i * width + start * dim;
                let span = offset..offset + count * dim;
                with_scored_tile(
                    primary,
                    &workspace.token,
                    queries,
                    span.clone(),
                    selection,
                    filter.is_some(),
                    |selected, ranges| {
                        if let Some(incoming) = &incoming {
                            for (index, scratch) in others.iter().zip(&secondary) {
                                with_scored_tile(
                                    index,
                                    scratch,
                                    queries,
                                    span.clone(),
                                    selection,
                                    filter.is_some(),
                                    |_, _| {
                                        copy_device_prefix(
                                            &scratch.maxima,
                                            &index.runtime.compute_stream,
                                            incoming,
                                            &primary.runtime.compute_stream,
                                            count * primary.documents.count as usize,
                                        )?;
                                        primary.combine_maxima(&workspace.token, incoming, count)
                                    },
                                )?;
                            }
                        }
                        if let Some(cpu) = &self.cpu {
                            let selected = selected.read(&primary.runtime.compute_stream)?;
                            let tile_query: Cow<'_, [f32]> = match queries {
                                QueryInput::Host(values) => Cow::Borrowed(&values[span.clone()]),
                                QueryInput::Device(_, _) => Cow::Owned(
                                    queries
                                        .on_device(&primary.runtime, span.clone())?
                                        .to_host_vec(&primary.runtime.compute_stream)?,
                                ),
                            };
                            for (token, embedding) in tile_query.chunks_exact(dim).enumerate() {
                                let cells =
                                    token * selection.nprobe..(token + 1) * selection.nprobe;
                                cpu.score_selected_token(
                                    embedding,
                                    &selected.ids[cells.clone()],
                                    &selected.scores[cells.clone()],
                                    &selected.valid[cells],
                                    cpu_filter.as_ref(),
                                    |pid, score| {
                                        cpu_candidates.push(CpuPosting {
                                            pid,
                                            score,
                                            token: token as u32,
                                        });
                                        if cpu_candidates.len() == 65_536 {
                                            primary.scatter_cpu_postings(
                                                &workspace.token,
                                                ranges,
                                                &cpu_candidates,
                                            )?;
                                            cpu_candidates.clear();
                                        }
                                        Ok(())
                                    },
                                )?;
                            }
                            primary.scatter_cpu_postings(
                                &workspace.token,
                                ranges,
                                &cpu_candidates,
                            )?;
                            cpu_candidates.clear();
                        }
                        workspace.sum_token_tile(
                            &primary.runtime,
                            ranges.mse_at(0),
                            count,
                            start == 0,
                        )
                    },
                )?;
            }
            let slot = i % device_batch;
            primary.finish_device_query(&workspace, slot)?;
            if slot + 1 == device_batch || i + 1 == batch {
                output.extend(workspace.read_results(&primary.runtime, slot + 1)?);
            }
        }
        Ok(output)
    }
}

fn with_scored_tile<T>(
    index: &CudaIndex,
    workspace: &TokenWorkspace,
    query: QueryInput<'_>,
    span: Range<usize>,
    options: SelectionOptions,
    filtered: bool,
    consume: impl FnOnce(&DeviceSelection, &QueryRanges) -> Result<T>,
) -> Result<T> {
    let dim = index.metadata().dim;
    let len = span.len();
    let tokens = len / dim;
    let shape = RangeShape::for_queries(len, dim, tokens, options.nprobe)?;
    index
        .runtime
        .with_posting_ranges(
            &index.centroids,
            &index.sizes,
            index.local_sizes.as_ref().unwrap_or(&index.sizes),
            query,
            span,
            tokens,
            DenseKernel::Tile32x64,
            options,
            &shape,
            |_, queries, selected, postings| {
                let ranges = QueryRanges::new(
                    selected,
                    postings,
                    0,
                    shape.cells_per_query as usize,
                    0,
                    tokens,
                )?;
                index.enqueue_query_lut(queries, &workspace.lut, 0, len)?;
                index.scatter_maxima(workspace, &ranges, filtered, 0, tokens)?;
                consume(selected, &ranges)
            },
        )?
        .context("CUDA shard selection did not run")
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
                    count: 3,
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
        Ok(())
    }
}
