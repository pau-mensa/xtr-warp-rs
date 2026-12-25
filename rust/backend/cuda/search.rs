//! Single-GPU search with host document reduction as a reference.

use super::{CudaIndex, ScoredPostingQuery, SelectionOptions};
use crate::backend::cpu::search::{finish_ranked, CpuSearchResult};
use anyhow::{ensure, Context, Result};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

const DENSE_TILE_BYTES: usize = 128 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub struct CudaSearchOptions {
    pub selection: SelectionOptions,
    pub k: usize,
    pub max_candidates: usize,
    pub batch_size: usize,
    /// Maximum candidate rows scored in one window, even for an oversized query.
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

impl CudaIndex {
    /// Search a contiguous [batch, padded tokens, dim] FP32 query buffer.
    /// Selection and packed scoring run on CUDA. Candidate reduction runs
    /// on the host one query at a time until the device reducer is wired in.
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
        ensure!(options.batch_size > 0, "Batch size must be positive");
        ensure!(
            options.max_rows_per_query > 0,
            "Posting row budget must be positive"
        );
        ensure!(
            options.selection.threshold.is_finite(),
            "Centroid threshold must be finite"
        );
        ensure!(
            queries.iter().all(|v| v.is_finite()),
            "Query values must be finite"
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
        if batch == 0
            || tokens == 0
            || options.k == 0
            || selection.nprobe == 0
            || self.metadata.num_embeddings == 0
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
        let filters = subsets.map(|lists| {
            lists
                .iter()
                .map(|list| list.iter().copied().collect::<HashSet<_>>())
                .collect::<Vec<_>>()
        });

        let mut output = Vec::with_capacity(batch);
        let mut reducer = HostReducer::default();
        for input in queries.chunks(width * batch_size) {
            let first = output.len();
            let subset_for = |i| {
                filters
                    .as_ref()
                    .map(|sets| &sets[if sets.len() == 1 { 0 } else { i }])
            };
            let mut input = Cow::Borrowed(input);
            for i in 0..input.len() / width {
                if subset_for(first + i).is_some_and(HashSet::is_empty) {
                    input.to_mut()[i * width..(i + 1) * width].fill(0.0);
                }
            }
            self.visit_score_blocks(
                &input,
                tokens,
                selection,
                options.max_rows_per_query,
                true,
                |query, complete_tokens| {
                    let filter = subset_for(output.len());
                    if let Some(result) = reducer.reduce(
                        query,
                        complete_tokens,
                        selection.nprobe,
                        options,
                        filter,
                        &self.deleted,
                    ) {
                        output.push(result);
                    }
                },
            )?;
        }
        Ok(output)
    }

    /// Apply a deletion to this loaded snapshot after publishing it to disk.
    pub fn update_tombstones(&mut self, pids: &[i64]) {
        self.deleted.extend(pids);
    }
}

#[derive(Default)]
struct HostReducer {
    token_maxima: HashMap<i64, f32>,
    document_deltas: HashMap<i64, f32>,
    baseline: f32,
    complete_tokens: usize,
}

impl HostReducer {
    fn reduce(
        &mut self,
        query: ScoredPostingQuery,
        complete_tokens: usize,
        nprobe: usize,
        options: &CudaSearchOptions,
        subset: Option<&HashSet<i64>>,
        deleted: &HashSet<i64>,
    ) -> Option<CpuSearchResult> {
        let tokens = query.missing_similarity.len();
        // The last token in a window can continue in the next window.
        // Keep only that token's unfinished maxima between callbacks.
        for token in self.complete_tokens..complete_tokens.saturating_add(1).min(tokens) {
            let mse = query.missing_similarity[token];
            let start = query.cell_offsets[token * nprobe] as usize;
            let end = query.cell_offsets[(token + 1) * nprobe] as usize;
            for (&pid, &score) in query.pids[start..end].iter().zip(&query.scores[start..end]) {
                if pid >= 0 && score.is_finite() && subset.is_none_or(|ids| ids.contains(&pid)) {
                    // The CUDA merger uses MSE as a floor for present scores.
                    // Multiple cells for a token contribute one maximum.
                    let delta = (score - mse).max(0.0);
                    self.token_maxima
                        .entry(pid)
                        .and_modify(|best| *best = best.max(delta))
                        .or_insert(delta);
                }
            }
            if token == complete_tokens {
                break;
            }
            self.baseline += mse;
            for (&pid, &delta) in &self.token_maxima {
                *self.document_deltas.entry(pid).or_default() += delta;
            }
            self.token_maxima.clear();
        }
        self.complete_tokens = complete_tokens;
        if complete_tokens < tokens {
            return None;
        }
        let result = finish_ranked(
            self.document_deltas
                .iter()
                .map(|(&pid, &delta)| (pid, self.baseline + delta)),
            options.k,
            options.max_candidates,
            deleted,
        );
        self.baseline = 0.0;
        self.complete_tokens = 0;
        self.document_deltas.clear();
        Some(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_reduction_preserves_cuda_floor_and_subsets() {
        let mut reducer = HostReducer::default();
        let big = 1i64 << 40;
        let reduce = |reducer: &mut HostReducer, subset: Option<&HashSet<i64>>| {
            reducer
                .reduce(
                    ScoredPostingQuery {
                        pids: vec![big, 3, 3, -1, 7, big, 7],
                        scores: vec![0.0, 0.5, 0.75, 4.0, 0.25, 1.0, f32::NAN],
                        cell_offsets: vec![0, 2, 4, 5, 7],
                        missing_similarity: vec![0.25, 0.5],
                    },
                    2,
                    2,
                    &CudaSearchOptions {
                        k: 3,
                        max_candidates: 3,
                        ..CudaSearchOptions::default()
                    },
                    subset,
                    &HashSet::from([3]),
                )
                .unwrap()
        };
        let full = reduce(&mut reducer, None);
        assert_eq!(full.passage_ids, [big, 7]);
        assert_eq!(full.scores, [1.25, 0.75]);
        assert_eq!(
            reduce(&mut reducer, Some(&HashSet::from([7]))).passage_ids,
            [7]
        );
        assert!(reduce(&mut reducer, Some(&HashSet::new()))
            .passage_ids
            .is_empty());
    }
}
