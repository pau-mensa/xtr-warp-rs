//! Native CPU retrieval using direct slices of a loaded compacted index.

use super::{
    dense,
    index::CpuIndex,
    residual::{PackedResidualScorer, QuantizedResidualScorer},
};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct CpuSearchOptions {
    pub k: usize,
    pub nprobe: usize,
    pub bound: usize,
    pub t_prime: Option<usize>,
    pub centroid_score_threshold: f32,
    pub max_candidates: usize,
    pub num_threads: usize,
    pub int8: bool,
}

impl Default for CpuSearchOptions {
    fn default() -> Self {
        Self {
            k: 100,
            nprobe: 4,
            bound: 128,
            t_prime: None,
            centroid_score_threshold: 0.4,
            max_candidates: 256,
            num_threads: 1,
            int8: true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuSearchResult {
    pub passage_ids: Vec<i64>,
    pub scores: Vec<f32>,
}

struct ResolvedOptions {
    nprobe: usize,
    bound: usize,
    t_prime: usize,
}

impl ResolvedOptions {
    fn new(index: &CpuIndex, options: &CpuSearchOptions) -> Self {
        let centroids = index.metadata.num_centroids;
        let nprobe = options.nprobe.min(centroids);
        let bound = if options.bound == 0 {
            128
        } else {
            options.bound
        };
        let bound = bound.max(nprobe).min(centroids);
        let t_prime = options.t_prime.unwrap_or_else(|| {
            if centroids <= 65536 {
                let estimate =
                    ((8.0 * index.metadata.num_embeddings as f64).sqrt() / 1000.0) as usize * 1000;
                estimate.max(1000)
            } else if options.k > 100 {
                100_000
            } else {
                50_000
            }
        });
        Self {
            nprobe,
            bound,
            t_prime,
        }
    }
}

enum TokenScorer {
    F32(PackedResidualScorer),
    Int8(QuantizedResidualScorer),
}

impl TokenScorer {
    fn new(index: &CpuIndex, token: &[f32], int8: bool) -> Result<Self> {
        if int8 {
            Ok(Self::Int8(QuantizedResidualScorer::new(
                token,
                &index.weights,
                index.metadata.nbits,
            )?))
        } else {
            Ok(Self::F32(PackedResidualScorer::new(
                token,
                &index.weights,
                index.metadata.nbits,
            )?))
        }
    }

    fn score(&self, residual: &[u8], centroid_score: f32) -> Result<f32> {
        match self {
            Self::F32(scorer) => scorer.score(residual, centroid_score),
            Self::Int8(scorer) => scorer.score(residual, centroid_score),
        }
    }
}

impl CpuIndex {
    /// Rank a contiguous [batch, padded tokens, dim] FP32 query buffer.
    /// Subsets may be broadcast (one list) or supplied once per query.
    /// Result lengths can be below k when the sorted budget contains deletions.
    pub fn search(
        &self,
        queries: &[f32],
        batch: usize,
        tokens: usize,
        options: &CpuSearchOptions,
        subsets: Option<&[Vec<i64>]>,
    ) -> Result<Vec<CpuSearchResult>> {
        let query_size = tokens
            .checked_mul(self.metadata.dim)
            .context("Query shape overflow")?;
        ensure!(
            query_size.checked_mul(batch) == Some(queries.len()),
            "Query shape does not match buffer"
        );
        ensure!(options.num_threads > 0, "num_threads must be positive");
        ensure!(
            options.centroid_score_threshold.is_finite(),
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
        let resolved = ResolvedOptions::new(self, options);
        if batch == 0
            || tokens == 0
            || options.k == 0
            || resolved.nprobe == 0
            || self.metadata.num_embeddings == 0
        {
            return Ok(vec![CpuSearchResult::default(); batch]);
        }
        let filters = subsets.map(|lists| {
            lists
                .iter()
                .map(|list| list.iter().copied().collect::<HashSet<_>>())
                .collect::<Vec<_>>()
        });
        let rank = |i: usize| {
            let filter = filters
                .as_ref()
                .map(|sets| &sets[if sets.len() == 1 { 0 } else { i }]);
            self.rank_one(
                &queries[i * query_size..(i + 1) * query_size],
                options,
                &resolved,
                filter,
            )
        };
        if options.num_threads == 1 || batch == 1 {
            (0..batch).map(rank).collect()
        } else {
            self.worker_pool(options.num_threads)?
                .install(|| (0..batch).into_par_iter().map(rank).collect())
        }
    }

    fn rank_one(
        &self,
        query: &[f32],
        options: &CpuSearchOptions,
        resolved: &ResolvedOptions,
        filter: Option<&HashSet<i64>>,
    ) -> Result<CpuSearchResult> {
        if filter.is_some_and(HashSet::is_empty) {
            return Ok(CpuSearchResult::default());
        }
        let mut dense_scores = Vec::with_capacity(self.metadata.num_centroids);
        let mut ranks = Vec::with_capacity(self.metadata.num_centroids);
        let mut token_max = HashMap::<i64, f32>::new();
        let mut document_deltas = HashMap::<i64, f32>::new();
        let mut baseline = 0.0f32;
        for token in query.chunks_exact(self.metadata.dim) {
            if !token.iter().any(|&v| v != 0.0) {
                continue;
            }
            dense::dot_products(token, &self.centroids, &mut dense_scores);
            ensure!(
                dense_scores.iter().all(|v| v.is_finite()),
                "Non-finite centroid score"
            );
            if dense_scores
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max)
                < options.centroid_score_threshold
            {
                continue;
            }
            ranks.clear();
            ranks.extend(dense_scores.iter().copied().enumerate());
            let order = |a: &(usize, f32), b: &(usize, f32)| {
                b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0))
            };
            if resolved.bound < ranks.len() {
                ranks.select_nth_unstable_by(resolved.bound, order);
                ranks.truncate(resolved.bound);
            }
            ranks.sort_unstable_by(order);

            let mut count = 0usize;
            let mut mse = ranks.last().unwrap().1;
            for &(cell, score) in &ranks {
                count += self.offsets[cell + 1] - self.offsets[cell];
                if count >= resolved.t_prime {
                    mse = score;
                    break;
                }
            }
            baseline += mse;
            let scorer = TokenScorer::new(self, token, options.int8)?;
            token_max.clear();
            for &(cell, centroid_score) in &ranks[..resolved.nprobe] {
                self.score_cell(cell, centroid_score, &scorer, filter, &mut token_max)?;
            }
            for (&pid, &score) in &token_max {
                // CPU compatibility: a present score below MSE contributes
                // its actual maximum. The delta is signed.
                *document_deltas.entry(pid).or_default() += score - mse;
            }
        }

        let mut ranked: Vec<_> = document_deltas
            .into_iter()
            .map(|(pid, delta)| (pid, baseline + delta))
            .filter(|&(_, score)| score.is_finite())
            .collect();
        let budget = options
            .k
            .max(options.max_candidates)
            .min(options.k.saturating_add(self.deleted.len()))
            .min(ranked.len());
        let order = |a: &(i64, f32), b: &(i64, f32)| {
            b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0))
        };
        if budget < ranked.len() {
            ranked.select_nth_unstable_by(budget, order);
            ranked.truncate(budget);
        }
        ranked.sort_unstable_by(order);
        let (passage_ids, scores) = ranked
            .into_iter()
            .filter(|(pid, _)| !self.deleted.contains(pid))
            .take(options.k)
            .unzip();
        Ok(CpuSearchResult {
            passage_ids,
            scores,
        })
    }

    fn score_cell(
        &self,
        cell: usize,
        centroid_score: f32,
        scorer: &TokenScorer,
        filter: Option<&HashSet<i64>>,
        token_max: &mut HashMap<i64, f32>,
    ) -> Result<()> {
        let start = self.offsets[cell];
        let end = self.offsets[cell + 1];
        // Bound temporary SIMD score storage, even for very long lists.
        const CHUNK_ROWS: usize = 4096;
        for first in (start..end).step_by(CHUNK_ROWS) {
            let last = end.min(first.saturating_add(CHUNK_ROWS));
            let packed = &self.residuals[first * self.packed_dim..last * self.packed_dim];
            let batch_scores = match (scorer, filter) {
                (TokenScorer::Int8(scorer), None) => {
                    Some(scorer.score_rows(packed, centroid_score)?)
                },
                _ => None,
            };
            for (local_row, residual) in packed.chunks_exact(self.packed_dim).enumerate() {
                let pid = self.pids.get(first + local_row);
                if pid < 0 || filter.is_some_and(|filter| !filter.contains(&pid)) {
                    continue;
                }
                let score = match &batch_scores {
                    Some(scores) => scores[local_row],
                    None => scorer.score(residual, centroid_score)?,
                };
                if score.is_finite() {
                    token_max
                        .entry(pid)
                        .and_modify(|value| *value = value.max(score))
                        .or_insert(score);
                }
            }
        }
        Ok(())
    }
}
