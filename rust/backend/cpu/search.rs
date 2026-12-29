//! Native CPU retrieval using direct slices of a loaded compacted index.

use super::{
    dense,
    index::CpuIndex,
    residual::{PackedResidualScorer, QuantizedResidualScorer},
};
use crate::storage::pole::{
    allocate_query_nprobes, uses_per_token_nprobes, validate_stage1_skip_frac, ProbeWeighting,
};
use crate::storage::posting_map::{effective_refine_depth, BLOCK_SHIFT, LANE_MASK};
use anyhow::{ensure, Context, Result};
use rayon::prelude::*;
use std::cmp::Ordering;
use std::collections::HashSet;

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
    /// Optional Stage-2 packed exact refinement shortlist depth.
    /// `None` or `Some(0)` disables refinement; positive values enforce `>= k`.
    pub refine_candidates: Option<usize>,
    /// Per-token Stage-1 probe weighting (`Uniform` or `Rq2`).
    pub probe_weighting: ProbeWeighting,
    /// Optional fraction of lowest-`r_q` query tokens skipped in Stage 1 when
    /// Stage-2 refinement is active (must be in `[0.0, 1.0)`).
    pub stage1_skip_frac: f32,
    /// Use 4-bit nibble-grouped LUTs for sub-4-bit (`nbits=1,2`) scoring.
    pub nibble_lut: bool,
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
            refine_candidates: None,
            probe_weighting: ProbeWeighting::Uniform,
            stage1_skip_frac: 0.0,
            nibble_lut: true,
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CpuSearchResult {
    pub passage_ids: Vec<i64>,
    pub scores: Vec<f32>,
}

pub(crate) fn finish_ranked(
    scores: impl IntoIterator<Item = (i64, f32)>,
    k: usize,
    max_candidates: usize,
    deleted: &HashSet<i64>,
) -> CpuSearchResult {
    let mut ranked: Vec<_> = scores
        .into_iter()
        .filter(|&(_, score)| score.is_finite())
        .collect();
    let budget = k
        .max(max_candidates)
        .min(k.saturating_add(deleted.len()))
        .min(ranked.len());
    let order =
        |a: &(i64, f32), b: &(i64, f32)| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0));
    if budget < ranked.len() {
        ranked.select_nth_unstable_by(budget, order);
        ranked.truncate(budget);
    }
    ranked.sort_unstable_by(order);
    let (passage_ids, scores) = ranked
        .into_iter()
        .filter(|(pid, _)| !deleted.contains(pid))
        .take(k)
        .unzip();
    CpuSearchResult {
        passage_ids,
        scores,
    }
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

/// Keep the best prefix in a bounded buffer. Scores arrive in increasing
/// centroid ID order, so a later tie cannot displace the current cutoff.
fn select_cells(
    scores: &[f32],
    ranks: &mut Vec<(usize, f32)>,
    offsets: &[usize],
    resolved: &ResolvedOptions,
    nprobe: usize,
) -> f32 {
    let order = |a: &(usize, f32), b: &(usize, f32)| {
        b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0))
    };
    let max_prefix = resolved.bound.max(nprobe).min(scores.len());
    let mut prefix = resolved
        .bound
        .min(nprobe.max(128))
        .max(nprobe)
        .min(scores.len());
    loop {
        ranks.clear();
        let mut cutoff = f32::NEG_INFINITY;
        for (cell, &score) in scores.iter().enumerate() {
            if score > cutoff {
                ranks.push((cell, score));
                if ranks.len() == 2 * prefix {
                    let (_, pivot, _) = ranks.select_nth_unstable_by(prefix - 1, order);
                    cutoff = pivot.1;
                    ranks.truncate(prefix);
                }
            }
        }
        if ranks.len() > prefix {
            ranks.select_nth_unstable_by(prefix, order);
            ranks.truncate(prefix);
        }
        ranks.sort_unstable_by(order);
        let mut count = 0;
        let mse_limit = resolved.bound.min(ranks.len());
        for (rank, &(cell, score)) in ranks[..mse_limit].iter().enumerate() {
            count += offsets[cell + 1] - offsets[cell];
            if count >= resolved.t_prime || rank + 1 == resolved.bound {
                return score;
            }
        }
        if prefix >= max_prefix {
            return ranks[mse_limit - 1].1;
        }
        prefix = max_prefix;
    }
}

/// Linear merge of two sorted, deduplicated PID lists. Missing entries
/// retain their original score while matching entries are combined in order.
fn merge_sorted(
    left: &mut Vec<(i64, f32)>,
    right: &mut Vec<(i64, f32)>,
    scratch: &mut Vec<(i64, f32)>,
    combine: impl Fn(f32, f32) -> f32,
) {
    if left.is_empty() {
        std::mem::swap(left, right);
        return;
    }
    if right.is_empty() {
        return;
    }
    scratch.clear();
    scratch.reserve(left.len().saturating_add(right.len()));
    let (mut l, mut r) = (0, 0);
    while l < left.len() && r < right.len() {
        match left[l].0.cmp(&right[r].0) {
            Ordering::Less => {
                scratch.push(left[l]);
                l += 1;
            },
            Ordering::Greater => {
                scratch.push(right[r]);
                r += 1;
            },
            Ordering::Equal => {
                scratch.push((left[l].0, combine(left[l].1, right[r].1)));
                l += 1;
                r += 1;
            },
        }
    }
    scratch.extend_from_slice(&left[l..]);
    scratch.extend_from_slice(&right[r..]);
    std::mem::swap(left, scratch);
}

struct TokenScorer {
    inner: TokenScorerKind,
    q_alpha: f32,
}

enum TokenScorerKind {
    F32(PackedResidualScorer),
    Int8(QuantizedResidualScorer),
}

impl TokenScorer {
    fn new(index: &CpuIndex, token: &[f32], int8: bool, nibble_lut: bool) -> Result<Self> {
        let mut transformed;
        let (query_for_lut, q_alpha) = if let Some(h) = &index.cap_householder {
            transformed = vec![0.0f32; token.len()];
            h.apply_f32(token, &mut transformed);
            let alpha = transformed[0];
            transformed[0] = 0.0;
            (transformed.as_slice(), alpha)
        } else {
            (token, 0.0)
        };
        let scales = index.dim_scales.as_deref();
        let inner = if int8 {
            TokenScorerKind::Int8(QuantizedResidualScorer::with_options(
                query_for_lut,
                &index.weights,
                index.metadata.nbits,
                scales,
                nibble_lut,
            )?)
        } else {
            TokenScorerKind::F32(PackedResidualScorer::with_options(
                query_for_lut,
                &index.weights,
                index.metadata.nbits,
                scales,
                nibble_lut,
            )?)
        };
        Ok(Self { inner, q_alpha })
    }

    fn score(&self, residual: &[u8], centroid_score: f32) -> Result<f32> {
        match &self.inner {
            TokenScorerKind::F32(scorer) => scorer.score(residual, centroid_score),
            TokenScorerKind::Int8(scorer) => scorer.score(residual, centroid_score),
        }
    }
}

impl CpuIndex {
    #[cfg(all(feature = "cuda", feature = "native-python"))]
    pub(crate) fn score_selected_token(
        &self,
        token: &[f32],
        ids: &[i32],
        scores: &[f32],
        valid: &[u8],
        filter: Option<&HashSet<i64>>,
        mut visit: impl FnMut(i64, f32) -> Result<()>,
    ) -> Result<()> {
        let scorer = TokenScorer::new(self, token, false, true)?;
        let mut cell_scores = Vec::new();
        for ((&cell, &score), &valid) in ids.iter().zip(scores).zip(valid) {
            if valid != 0 {
                self.score_cell(
                    usize::try_from(cell)?,
                    score,
                    &scorer,
                    filter,
                    &mut cell_scores,
                )?;
                for &(pid, score) in &cell_scores {
                    visit(pid, score)?;
                }
            }
        }
        Ok(())
    }

    /// Fold this CPU snapshot's per-(candidate, query_token) exact packed maxima
    /// into `out_maxima` (`[candidate_pids.len() * tokens]`), applying the shared
    /// inverse-norm scale before taking per-document maxima. Returns a boolean
    /// mask identifying active (non-zero) query tokens.
    pub(crate) fn refine_token_maxima(
        &self,
        query: &[f32],
        tokens: usize,
        candidate_pids: &[i64],
        out_maxima: &mut [f32],
    ) -> Result<Vec<bool>> {
        let dim = self.metadata.dim;
        ensure!(
            query.len() == tokens * dim,
            "Invalid query length for CPU Stage-2 refinement"
        );
        ensure!(
            out_maxima.len() == candidate_pids.len() * tokens,
            "Invalid output maxima buffer for CPU Stage-2 refinement"
        );
        let map = self.posting_map()?;
        let active: Vec<bool> = query
            .chunks_exact(dim)
            .map(|tok| tok.iter().any(|&v| v != 0.0))
            .collect();
        if candidate_pids.is_empty() || !active.iter().any(|&a| a) {
            return Ok(active);
        }
        let mut dense_scores = Vec::with_capacity(self.centroids.stride());
        let mut q_buf = vec![0.0f32; dim];
        for (t, token_vec) in query.chunks_exact(dim).enumerate() {
            if !active[t] {
                continue;
            }
            self.centroids.score_tile(token_vec, &mut dense_scores);
            let scores = &dense_scores[..self.metadata.num_centroids];
            let (q_lut, q_alpha) = if let Some(h) = &self.cap_householder {
                h.apply_f32(token_vec, &mut q_buf);
                let a = q_buf[0];
                q_buf[0] = 0.0;
                (q_buf.as_slice(), a)
            } else {
                (token_vec, 0.0)
            };
            let scorer = PackedResidualScorer::with_options(
                q_lut,
                &self.weights,
                self.metadata.nbits,
                self.dim_scales.as_deref(),
                true,
            )?;
            self.refine_single_token(
                &map,
                &scorer,
                q_alpha,
                scores,
                t,
                tokens,
                candidate_pids,
                out_maxima,
            )?;
        }
        Ok(active)
    }

    #[allow(clippy::too_many_arguments)]
    fn refine_single_token(
        &self,
        map: &super::posting_map::CpuPostingMap,
        scorer: &PackedResidualScorer,
        q_alpha: f32,
        centroid_scores: &[f32],
        token_idx: usize,
        tokens: usize,
        candidate_pids: &[i64],
        out_maxima: &mut [f32],
    ) -> Result<()> {
        let cap_info = self
            .metadata
            .cap_codec
            .zip(self.cap_scales.as_deref())
            .zip(self.centroid_alphas.as_deref());
        for (cand_idx, &pid) in candidate_pids.iter().enumerate() {
            let Some(slot) = map.doc_slots.slot_of(pid) else {
                continue;
            };
            let start = map.doc_offsets[slot] as usize;
            let end = map.doc_offsets[slot + 1] as usize;
            if start == end {
                continue;
            }
            let out_slot = &mut out_maxima[cand_idx * tokens + token_idx];
            let mut best = *out_slot;
            for pos in start..end {
                let r = map.refs[pos];
                let block = (r >> BLOCK_SHIFT) as usize;
                let lane = (r & LANE_MASK) as usize;
                let [phys_base, cell] = map.block_directory[block];
                let phys_row = phys_base as usize + lane;
                let packed =
                    &self.residuals[phys_row * self.packed_dim..(phys_row + 1) * self.packed_dim];
                let sim = if let Some(((cap_cfg, cap_bytes), c_alphas)) = cap_info {
                    let g_ic = centroid_scores[cell as usize] - q_alpha * c_alphas[cell as usize];
                    let tan_dot = scorer.score(packed, g_ic)?;
                    let alpha_j = cap_cfg.dequantize_alpha(cap_bytes[phys_row * 2]);
                    let s_j = cap_cfg.dequantize_scale(cap_bytes[phys_row * 2 + 1]);
                    q_alpha * alpha_j + s_j * tan_dot
                } else {
                    let raw_dot = scorer.score(packed, centroid_scores[cell as usize])?;
                    map.scale_at(pos) * raw_dot
                };
                if sim > best {
                    best = sim;
                }
            }
            *out_slot = best;
        }
        Ok(())
    }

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
        validate_stage1_skip_frac(options.stage1_skip_frac)?;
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
        let mut ranks = Vec::new();
        let mut cell_scores = Vec::new();
        let mut token_max = Vec::new();
        let mut document_deltas = Vec::new();
        let mut merge_scratch = Vec::new();
        let mut baseline = 0.0f32;
        // Avoid streaming the centroid table for trailing padding in ragged batches.
        let dim = self.metadata.dim;
        let tokens = query
            .chunks_exact(dim)
            .rposition(|row| row.iter().any(|&v| v != 0.0))
            .map_or(0, |last| last + 1);
        let refine_depth = effective_refine_depth(options.refine_candidates, options.k);
        let stage2_active = refine_depth > 0;
        let token_nprobes = if uses_per_token_nprobes(
            options.probe_weighting,
            options.stage1_skip_frac,
            stage2_active,
        ) {
            Some(allocate_query_nprobes(
                &query[..tokens * dim],
                tokens,
                dim,
                &self.pole_u1,
                resolved.nprobe,
                self.metadata.num_centroids,
                options.probe_weighting,
                options.stage1_skip_frac,
                stage2_active,
            ))
        } else {
            None
        };
        let mut token_idx = 0usize;
        for tile in query[..tokens * dim].chunks(dim * dense::QUERY_TILE) {
            self.centroids.score_tile(tile, &mut dense_scores);
            for (token, padded_scores) in tile
                .chunks_exact(self.metadata.dim)
                .zip(dense_scores.chunks_exact(self.centroids.stride()))
            {
                let cur_token = token_idx;
                token_idx += 1;
                let tok_nprobe = token_nprobes
                    .as_ref()
                    .map_or(resolved.nprobe, |p| p[cur_token] as usize);
                if tok_nprobe == 0 {
                    continue;
                }
                let scores = &padded_scores[..self.metadata.num_centroids];
                if !token.iter().any(|&v| v != 0.0) {
                    continue;
                }
                // Reductions over booleans allow SIMD validation and
                // thresholding in a single pass, including inactive tokens.
                let (finite, active) = scores.iter().fold((true, false), |(finite, active), &s| {
                    (
                        finite & s.is_finite(),
                        active | (s >= options.centroid_score_threshold),
                    )
                });
                ensure!(finite, "Non-finite centroid score");
                if !active {
                    continue;
                }
                let mse = select_cells(scores, &mut ranks, &self.offsets, resolved, tok_nprobe);
                baseline += mse;
                let scorer = TokenScorer::new(self, token, options.int8, options.nibble_lut)?;
                token_max.clear();
                for &(cell, centroid_score) in &ranks[..tok_nprobe] {
                    self.score_cell(cell, centroid_score, &scorer, filter, &mut cell_scores)?;
                    merge_sorted(
                        &mut token_max,
                        &mut cell_scores,
                        &mut merge_scratch,
                        f32::max,
                    );
                }
                for (_, score) in &mut token_max {
                    // CPU compatibility: a present score below MSE contributes
                    // its actual maximum. The delta is signed.
                    *score -= mse;
                }
                merge_sorted(
                    &mut document_deltas,
                    &mut token_max,
                    &mut merge_scratch,
                    |a, b| a + b,
                );
            }
        }

        if refine_depth == 0 {
            return Ok(finish_ranked(
                document_deltas
                    .into_iter()
                    .map(|(pid, delta)| (pid, baseline + delta)),
                options.k,
                options.max_candidates,
                &self.deleted,
            ));
        }

        // Stage-1 shortlist: pick up to `refine_depth` live candidates.
        let shortlist = finish_ranked(
            document_deltas
                .into_iter()
                .map(|(pid, delta)| (pid, baseline + delta)),
            refine_depth,
            options.max_candidates.max(refine_depth),
            &self.deleted,
        );
        if shortlist.passage_ids.is_empty() || tokens == 0 {
            return Ok(CpuSearchResult::default());
        }
        let mut token_maxima = vec![f32::NEG_INFINITY; shortlist.passage_ids.len() * tokens];
        let active = self.refine_token_maxima(
            &query[..tokens * dim],
            tokens,
            &shortlist.passage_ids,
            &mut token_maxima,
        )?;
        let active_count = active.iter().filter(|&&a| a).count();
        let refined = shortlist
            .passage_ids
            .iter()
            .enumerate()
            .map(|(cand_idx, &pid)| {
                if active_count == 0 {
                    return (pid, f32::NEG_INFINITY);
                }
                let row = &token_maxima[cand_idx * tokens..(cand_idx + 1) * tokens];
                let mut sum = 0.0f32;
                for (t, &is_active) in active.iter().enumerate() {
                    if is_active {
                        let m = row[t];
                        if !m.is_finite() {
                            return (pid, f32::NEG_INFINITY);
                        }
                        sum += m;
                    }
                }
                (pid, sum)
            });
        Ok(finish_ranked(
            refined,
            options.k,
            refine_depth,
            &self.deleted,
        ))
    }

    fn score_cell(
        &self,
        cell: usize,
        centroid_score: f32,
        scorer: &TokenScorer,
        filter: Option<&HashSet<i64>>,
        cell_scores: &mut Vec<(i64, f32)>,
    ) -> Result<()> {
        let start = self.offsets[cell];
        let end = self.offsets[cell + 1];
        cell_scores.clear();
        let mut sorted = true;
        let cap_info = self
            .metadata
            .cap_codec
            .zip(self.cap_scales.as_deref())
            .zip(self.centroid_alphas.as_deref());
        let base_centroid_score = if let Some(((_, _), c_alphas)) = cap_info {
            centroid_score - scorer.q_alpha * c_alphas[cell]
        } else {
            centroid_score
        };
        // Bound temporary SIMD score storage, even for very long lists.
        const CHUNK_ROWS: usize = 4096;
        for first in (start..end).step_by(CHUNK_ROWS) {
            let last = end.min(first.saturating_add(CHUNK_ROWS));
            let packed = &self.residuals[first * self.packed_dim..last * self.packed_dim];
            let batch_scores = match (&scorer.inner, filter) {
                (TokenScorerKind::Int8(s), None) => {
                    Some(s.score_rows(packed, base_centroid_score)?)
                },
                _ => None,
            };
            for (local_row, residual) in packed.chunks_exact(self.packed_dim).enumerate() {
                let row_idx = first + local_row;
                let pid = self.pids.get(row_idx);
                if pid < 0 || filter.is_some_and(|filter| !filter.contains(&pid)) {
                    continue;
                }
                let raw_score = match &batch_scores {
                    Some(scores) => scores[local_row],
                    None => scorer.score(residual, base_centroid_score)?,
                };
                let score = if let Some(((cap_cfg, cap_bytes), _)) = cap_info {
                    let alpha_j = cap_cfg.dequantize_alpha(cap_bytes[row_idx * 2]);
                    let s_j = cap_cfg.dequantize_scale(cap_bytes[row_idx * 2 + 1]);
                    scorer.q_alpha * alpha_j + s_j * raw_score
                } else {
                    raw_score
                };
                if score.is_finite() {
                    if let Some(last) = cell_scores.last_mut() {
                        if last.0 == pid {
                            last.1 = last.1.max(score);
                            continue;
                        }
                        sorted &= last.0 < pid;
                    }
                    cell_scores.push((pid, score));
                }
            }
        }
        // Incremental compaction may append smaller PIDs after larger ones.
        // Only fully ordered cells can bypass the comparison sort.
        if !sorted {
            cell_scores.sort_unstable_by_key(|&(pid, _)| pid);
            cell_scores.dedup_by(|a, b| {
                if a.0 == b.0 {
                    b.1 = a.1.max(b.1);
                    true
                } else {
                    false
                }
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adaptive_prefix_matches_full_bound_for_ties_and_retries() {
        let scores: Vec<_> = (0..511).map(|id| (id, (id % 17) as f32 * -0.125)).collect();
        let mut offsets = vec![0];
        for id in 0..scores.len() {
            offsets.push(offsets[id] + id % 23);
        }
        let mut expected = scores.clone();
        expected
            .sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
        let values: Vec<_> = scores.iter().map(|&(_, score)| score).collect();
        let mut ranks = Vec::new();
        for (nprobe, bound) in [(1, 1), (4, 200), (128, 128), (129, 300), (4, 511)] {
            for t_prime in [0, 1, 128, 1024, 5500, 100000] {
                let mut count = 0;
                let reference = expected[..bound]
                    .iter()
                    .find(|&&(id, _)| {
                        count += offsets[id + 1] - offsets[id];
                        count >= t_prime
                    })
                    .unwrap_or(&expected[bound - 1])
                    .1;
                let options = ResolvedOptions {
                    nprobe,
                    bound,
                    t_prime,
                };
                assert_eq!(
                    select_cells(&values, &mut ranks, &offsets, &options, nprobe),
                    reference
                );
                assert_eq!(&ranks[..nprobe], &expected[..nprobe]);
            }
        }
    }

    #[test]
    fn merge_preserves_full_width_pids_and_signed_deltas() {
        let mut left = vec![(1, -0.25), (3, 0.5), (1 << 40, -0.5)];
        let mut right = vec![(2, 0.25), (3, -1.0), (1 << 40, 0.25)];
        let mut scratch = vec![];
        merge_sorted(&mut left, &mut right, &mut scratch, |a, b| a + b);
        assert_eq!(left, [(1, -0.25), (2, 0.25), (3, -0.5), (1 << 40, -0.25)]);
    }
}
