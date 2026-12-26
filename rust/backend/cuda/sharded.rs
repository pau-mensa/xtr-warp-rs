//! Search whole posting lists across native CUDA and CPU snapshots.

use super::{index::DocumentIds, CudaIndex, CudaSearchOptions, DenseKernel, ScoredPostingQuery};
use crate::backend::cpu::{
    index::CpuIndex,
    search::{finish_ranked, CpuSearchResult},
    CentroidLayout,
};
use crate::storage::{
    compacted::CompactedLayout, metadata::IndexMetadata, posting_publish::read_guard,
    sharding::shard_boundaries, sharding::SearchDevice, tombstones::load_tombstones,
};
use anyhow::{ensure, Context, Result};
use std::collections::{HashMap, HashSet};
use std::path::Path;

pub(crate) struct ShardedIndex {
    cuda: Vec<CudaIndex>,
    cpu: Option<CpuIndex>,
    deleted: HashSet<i64>,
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
        Ok(Self {
            cuda,
            cpu,
            deleted: load_tombstones(index)?,
        })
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

    pub(crate) fn update_tombstones(&mut self, pids: &[i64]) {
        self.deleted.extend(pids);
    }

    pub(crate) fn search(
        &self,
        queries: &[f32],
        batch: usize,
        tokens: usize,
        options: &CudaSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let width = tokens
            .checked_mul(self.dim())
            .context("Query shape overflow")?;
        ensure!(
            width.checked_mul(batch) == Some(queries.len()),
            "Query shape does not match buffer"
        );
        ensure!(options.batch_size > 0, "Batch size must be positive");
        ensure!(
            queries.iter().all(|value| value.is_finite()),
            "Query values must be finite"
        );
        if let Some(subsets) = subsets {
            ensure!(
                subsets.len() == 1 || subsets.len() == batch,
                "Expected one subset or one per query"
            );
        }
        let scorer = &self.cuda[0];
        let count = scorer.metadata().num_centroids;
        let mut selection = options.selection;
        selection.nprobe = selection.nprobe.min(count);
        selection.bound = selection.bound.max(selection.nprobe).min(count);
        ensure!(
            selection.threshold.is_finite(),
            "Centroid threshold must be finite"
        );
        if width == 0
            || selection.nprobe == 0
            || options.k == 0
            || scorer.metadata().num_embeddings == 0
        {
            return Ok(vec![CpuSearchResult::default(); batch]);
        }
        let filters = subsets.map(|sets| {
            sets.iter()
                .map(|set| set.iter().copied().collect::<HashSet<_>>())
                .collect::<Vec<_>>()
        });

        let mut output = Vec::with_capacity(batch);
        let mut maxima = vec![HashMap::new(); tokens];
        let mut documents = HashMap::<i64, f32>::new();
        for (i, query) in queries.chunks_exact(width).enumerate() {
            let filter = filters
                .as_ref()
                .map(|sets| &sets[if sets.len() == 1 { 0 } else { i }]);
            if filter.is_some_and(HashSet::is_empty) {
                output.push(CpuSearchResult::default());
                continue;
            }
            for scores in &mut maxima {
                scores.clear();
            }
            let mut missing = vec![0.0; tokens];
            for index in &self.cuda {
                index.visit_score_blocks(
                    query,
                    tokens,
                    selection,
                    options.max_rows_per_query,
                    true,
                    |scored, _| {
                        missing.copy_from_slice(&scored.missing_similarity);
                        merge_cuda(scored, selection.nprobe, filter, &mut maxima);
                    },
                )?;
            }
            if let Some(cpu) = &self.cpu {
                let selected = scorer.runtime.select_centroids(
                    &scorer.centroids,
                    &scorer.sizes,
                    query,
                    DenseKernel::Tile32x64,
                    selection,
                )?;
                for (i, token) in query.chunks_exact(self.dim()).enumerate() {
                    let cells = i * selection.nprobe..(i + 1) * selection.nprobe;
                    cpu.score_selected_token(
                        token,
                        &selected.ids[cells.clone()],
                        &selected.scores[cells.clone()],
                        &selected.valid[cells],
                        filter,
                        |pid, score| keep_max(&mut maxima[i], pid, score),
                    )?;
                }
            }

            documents.clear();
            for (&mse, maxima) in missing.iter().zip(&maxima) {
                for (&pid, &score) in maxima {
                    *documents.entry(pid).or_default() += (score - mse).max(0.0);
                }
            }
            let baseline = missing.iter().sum::<f32>();
            output.push(finish_ranked(
                documents
                    .iter()
                    .map(|(&pid, &delta)| (pid, baseline + delta)),
                options.k,
                options.max_candidates,
                &self.deleted,
            ));
        }
        Ok(output)
    }
}

fn merge_cuda(
    query: ScoredPostingQuery,
    nprobe: usize,
    filter: Option<&HashSet<i64>>,
    maxima: &mut [HashMap<i64, f32>],
) {
    for (token, maxima) in maxima.iter_mut().enumerate() {
        let start = query.cell_offsets[token * nprobe] as usize;
        let end = query.cell_offsets[(token + 1) * nprobe] as usize;
        for (&pid, &score) in query.pids[start..end].iter().zip(&query.scores[start..end]) {
            if pid >= 0 && score.is_finite() && filter.is_none_or(|ids| ids.contains(&pid)) {
                keep_max(maxima, pid, score);
            }
        }
    }
}

fn keep_max(maxima: &mut HashMap<i64, f32>, pid: i64, score: f32) {
    maxima
        .entry(pid)
        .and_modify(|best| *best = best.max(score))
        .or_insert(score);
}
