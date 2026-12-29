//! Corpus pole persistence and r_q-adaptive per-token probe budgeting.

use crate::storage::npy::{read_floats, write_header, Dtype};
use anyhow::{bail, ensure, Result};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::str::FromStr;

pub const POLE_FILE: &str = "pole_u1.npy";
const MIN_RQ_WEIGHT: f64 = 1e-4;
const POLE_NORM_EPS: f64 = 1e-12;

/// Per-query-token Stage-1 probe allocation strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProbeWeighting {
    #[default]
    Uniform,
    Rq2,
}

impl FromStr for ProbeWeighting {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value {
            "uniform" => Ok(Self::Uniform),
            "rq2" => Ok(Self::Rq2),
            _ => bail!("probe_weighting must be 'uniform' or 'rq2', got {value:?}"),
        }
    }
}

pub fn validate_stage1_skip_frac(skip_frac: f32) -> Result<()> {
    ensure!(
        skip_frac.is_finite() && (0.0..1.0).contains(&skip_frac),
        "stage1_skip_frac must be finite and in [0.0, 1.0)"
    );
    Ok(())
}

/// Compute unit corpus pole `u_1 = mu_D / ||mu_D||_2` and scalar `||mu_D||_2`
/// from an `f64` sum of `count` corpus vectors.
///
/// If the corpus mean norm is zero (exact zero-mean isotropic data), returns
/// a zero vector so `q_i . u_1 == 0` -> `r_{q,i} == 1` (uniform self-gating).
pub fn pole_from_sum(sum: &[f64], count: usize) -> (Vec<f32>, f32) {
    let dim = sum.len();
    if count == 0 || dim == 0 {
        return (vec![0.0; dim], 0.0);
    }
    let inv = 1.0 / count as f64;
    let mut mean = Vec::with_capacity(dim);
    let mut norm2 = 0.0f64;
    for &s in sum {
        let m = s * inv;
        mean.push(m);
        norm2 += m * m;
    }
    let norm = norm2.sqrt();
    if !norm.is_finite() || norm <= POLE_NORM_EPS {
        return (vec![0.0; dim], 0.0);
    }
    let inv_norm = 1.0 / norm;
    let pole = mean.into_iter().map(|m| (m * inv_norm) as f32).collect();
    (pole, norm as f32)
}

/// Estimate `(pole_u1, doc_mean_norm)` from the posting-size-weighted mean of
/// `centroids` in `f64` accumulation. Used for backward compatibility on
/// existing v3.0.0 indexes that lack `pole_u1.npy`.
pub fn estimate_pole_from_centroids(
    centroids: &[f32],
    sizes: &[i64],
    dim: usize,
) -> (Vec<f32>, f32) {
    if dim == 0 || centroids.is_empty() {
        return (vec![0.0; dim], 0.0);
    }
    let num_centroids = centroids.len() / dim;
    let mut sum = vec![0.0f64; dim];
    let mut total_weight = 0.0f64;
    for (c, center) in centroids.chunks_exact(dim).enumerate() {
        let w = sizes.get(c).copied().unwrap_or(0).max(0) as f64;
        if w > 0.0 {
            total_weight += w;
            for (acc, &val) in sum.iter_mut().zip(center) {
                *acc += w * f64::from(val);
            }
        }
    }
    if total_weight == 0.0 && num_centroids > 0 {
        for center in centroids.chunks_exact(dim) {
            total_weight += 1.0;
            for (acc, &val) in sum.iter_mut().zip(center) {
                *acc += f64::from(val);
            }
        }
    }
    if total_weight == 0.0 {
        return (vec![0.0; dim], 0.0);
    }
    let inv = 1.0 / total_weight;
    let mut norm2 = 0.0f64;
    for s in &mut sum {
        *s *= inv;
        norm2 += *s * *s;
    }
    let norm = norm2.sqrt();
    if !norm.is_finite() || norm <= POLE_NORM_EPS {
        return (vec![0.0; dim], 0.0);
    }
    let inv_norm = 1.0 / norm;
    let pole = sum.into_iter().map(|m| (m * inv_norm) as f32).collect();
    (pole, norm as f32)
}

/// Write `pole_u1.npy` (`[f32; D]`) into `dir`.
pub fn write_pole(dir: &Path, pole_u1: &[f32]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(dir.join(POLE_FILE))?);
    write_header(&mut writer, Dtype::F32, &[pole_u1.len()])?;
    for &value in pole_u1 {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Load `pole_u1.npy` if present; otherwise estimate `(pole_u1, doc_mean_norm)`
/// from the size-weighted centroid mean in `< 0.5 ms` with zero rebuild.
pub fn load_or_estimate_pole(
    index_path: &Path,
    centroids: &[f32],
    sizes: &[i64],
    dim: usize,
    metadata_doc_mean_norm: Option<f32>,
) -> Result<(Vec<f32>, f32)> {
    let path = index_path.join(POLE_FILE);
    if path.try_exists()? {
        let pole = read_floats(&path, &[i64::try_from(dim)?])?;
        ensure!(
            pole.iter().all(|v| v.is_finite()),
            "pole_u1.npy contains non-finite values"
        );
        let norm = match metadata_doc_mean_norm {
            Some(norm) if norm.is_finite() && norm >= 0.0 => norm,
            _ => estimate_pole_from_centroids(centroids, sizes, dim).1,
        };
        return Ok((pole, norm));
    }
    Ok(estimate_pole_from_centroids(centroids, sizes, dim))
}

/// Compute `r_{q,i} = sqrt(max(0, 1 - cos(q_i, u_1)^2))` and activity flag for
/// one query token. Normalizing by `||q_i||_2` is a no-op on unit-norm encoder
/// embeddings and keeps synthetic non-unit inputs well-behaved.
#[inline]
pub fn compute_token_rq(token: &[f32], pole_u1: &[f32]) -> (f32, bool) {
    let mut active = false;
    let mut dot = 0.0f32;
    let mut norm2 = 0.0f32;
    for (&q, &u) in token.iter().zip(pole_u1) {
        if q != 0.0 {
            active = true;
        }
        dot += q * u;
        norm2 += q * q;
    }
    if !active || norm2 <= 0.0 {
        return (0.0, active);
    }
    let cos = (dot / norm2.sqrt()).clamp(-1.0, 1.0);
    let r_q = (1.0 - cos * cos).max(0.0).sqrt();
    (r_q, true)
}

/// Allocate per-token Stage-1 probe counts from precomputed `(r_q, active)`.
///
/// - Inactive/masked tokens always receive `0` probes.
/// - When `stage2_active && stage1_skip_frac > 0.0`, the bottom
///   `floor(L_q * stage1_skip_frac)` lowest-`r_q` active tokens are skipped
///   (`p_i = 0`), always keeping at least `min(L_q, 2)` active tokens probed.
/// - Under `ProbeWeighting::Uniform` or ultra-short kept queries (`L_kept <= 2`),
///   each kept token receives `nprobe` uniformly.
/// - Under `ProbeWeighting::Rq2` with `L_kept > 2`, the total probe budget
///   `B = L_kept * nprobe` is allocated proportionally to
///   `w_i = max(r_{q,i}, 1e-4)^2`, capped at `p_max = min(K, max(64, 4 * nprobe))`,
///   with convex water-filling for capped tokens and remainder distributed to
///   the highest-`w_i` tokens (deterministic tie-break by token index).
pub fn allocate_query_nprobes_from_rq(
    r_q: &[f32],
    active: &[bool],
    nprobe: usize,
    num_centroids: usize,
    weighting: ProbeWeighting,
    stage1_skip_frac: f32,
    stage2_active: bool,
) -> Vec<u32> {
    let tokens = active.len();
    let mut out = vec![0u32; tokens];
    let p_avg = nprobe.min(num_centroids);
    if tokens == 0 || p_avg == 0 || num_centroids == 0 {
        return out;
    }

    let mut active_indices: Vec<usize> = active
        .iter()
        .enumerate()
        .filter_map(|(t, &is_active)| is_active.then_some(t))
        .collect();
    let l_q = active_indices.len();
    if l_q == 0 {
        return out;
    }

    // Optional Stage-1 token skipping (only when Stage-2 refinement is active).
    if stage2_active && stage1_skip_frac > 0.0 {
        let min_keep = l_q.min(2);
        let max_skippable = l_q.saturating_sub(min_keep);
        let num_skip = ((l_q as f64 * f64::from(stage1_skip_frac)).floor() as usize)
            .min(max_skippable);
        if num_skip > 0 {
            let mut ranked = active_indices.clone();
            ranked.sort_by(|&a, &b| r_q[a].total_cmp(&r_q[b]).then_with(|| a.cmp(&b)));
            let mut skipped = vec![false; tokens];
            for &t in &ranked[..num_skip] {
                skipped[t] = true;
            }
            active_indices.retain(|&t| !skipped[t]);
        }
    }

    let l_kept = active_indices.len();
    if l_kept == 0 {
        return out;
    }

    if weighting == ProbeWeighting::Uniform || l_kept <= 2 {
        let p = p_avg as u32;
        for &t in &active_indices {
            out[t] = p;
        }
        return out;
    }

    let p_max = num_centroids.min(64usize.max(p_avg.saturating_mul(4)));
    let budget = l_kept.saturating_mul(p_avg);
    let weights: Vec<f64> = active_indices
        .iter()
        .map(|&t| {
            let r = f64::from(r_q[t]).max(MIN_RQ_WEIGHT);
            r * r
        })
        .collect();

    let mut probes = vec![0usize; l_kept];
    let mut locked = vec![false; l_kept];
    let mut rem_budget = budget;
    loop {
        let rem_weight: f64 = weights
            .iter()
            .enumerate()
            .filter(|&(i, _)| !locked[i])
            .map(|(_, &w)| w)
            .sum();
        if rem_weight <= 0.0 || rem_budget == 0 {
            break;
        }
        let mut newly_locked = false;
        for i in 0..l_kept {
            if !locked[i] {
                let share = rem_budget as f64 * (weights[i] / rem_weight);
                if share >= p_max as f64 {
                    probes[i] = p_max;
                    locked[i] = true;
                    rem_budget = rem_budget.saturating_sub(p_max);
                    newly_locked = true;
                }
            }
        }
        if !newly_locked {
            for i in 0..l_kept {
                if !locked[i] {
                    let p = ((rem_budget as f64 * (weights[i] / rem_weight)).floor() as usize)
                        .min(p_max);
                    probes[i] = p;
                }
            }
            break;
        }
    }

    let assigned: usize = probes.iter().sum();
    let mut rem = budget.saturating_sub(assigned);
    if rem > 0 {
        let mut order: Vec<usize> = (0..l_kept).collect();
        order.sort_by(|&a, &b| {
            weights[b]
                .total_cmp(&weights[a])
                .then_with(|| active_indices[a].cmp(&active_indices[b]))
        });
        while rem > 0 {
            let mut progressed = false;
            for &i in &order {
                if probes[i] < p_max {
                    probes[i] += 1;
                    rem -= 1;
                    progressed = true;
                    if rem == 0 {
                        break;
                    }
                }
            }
            if !progressed {
                break;
            }
        }
    }

    for (&t, p) in active_indices.iter().zip(probes) {
        out[t] = p as u32;
    }
    out
}

/// Allocate per-token Stage-1 probe counts for a single query `[tokens, dim]`.
#[allow(clippy::too_many_arguments)]
pub fn allocate_query_nprobes(
    query: &[f32],
    tokens: usize,
    dim: usize,
    pole_u1: &[f32],
    nprobe: usize,
    num_centroids: usize,
    weighting: ProbeWeighting,
    stage1_skip_frac: f32,
    stage2_active: bool,
) -> Vec<u32> {
    let mut r_q = Vec::with_capacity(tokens);
    let mut active = Vec::with_capacity(tokens);
    for token in query.chunks_exact(dim).take(tokens) {
        let (r, is_active) = compute_token_rq(token, pole_u1);
        r_q.push(r);
        active.push(is_active);
    }
    allocate_query_nprobes_from_rq(
        &r_q,
        &active,
        nprobe,
        num_centroids,
        weighting,
        stage1_skip_frac,
        stage2_active,
    )
}

/// Allocate per-token Stage-1 probe counts for a batch `[batch, tokens, dim]`.
#[allow(clippy::too_many_arguments)]
pub fn allocate_batch_nprobes(
    queries: &[f32],
    batch: usize,
    tokens: usize,
    dim: usize,
    pole_u1: &[f32],
    nprobe: usize,
    num_centroids: usize,
    weighting: ProbeWeighting,
    stage1_skip_frac: f32,
    stage2_active: bool,
) -> Vec<u32> {
    let width = tokens * dim;
    if batch == 0 || tokens == 0 {
        return Vec::new();
    }
    if batch < 32 {
        let mut out = Vec::with_capacity(batch * tokens);
        for q in 0..batch {
            let slice = &queries[q * width..(q + 1) * width];
            out.extend(allocate_query_nprobes(
                slice,
                tokens,
                dim,
                pole_u1,
                nprobe,
                num_centroids,
                weighting,
                stage1_skip_frac,
                stage2_active,
            ));
        }
        return out;
    }
    let mut out = vec![0u32; batch * tokens];
    out.par_chunks_exact_mut(tokens)
        .enumerate()
        .for_each(|(q, dst)| {
            let slice = &queries[q * width..(q + 1) * width];
            let probes = allocate_query_nprobes(
                slice,
                tokens,
                dim,
                pole_u1,
                nprobe,
                num_centroids,
                weighting,
                stage1_skip_frac,
                stage2_active,
            );
            dst.copy_from_slice(&probes);
        });
    out
}

/// Compact CSR cell layout for per-token adaptive probe counts across a batch.
///
/// Every query occupies `cells_per_query = max_q sum_t p[q, t] <= tokens * p_avg`
/// cells instead of `tokens * max_p`, keeping CUDA selection/range scratch and
/// scans proportional to the actual probe budget (and shrinking by `skip_frac`).
pub struct AdaptiveProbePlan {
    pub token_nprobes: Vec<u32>,
    pub max_token_nprobe: usize,
    pub cells_per_query: usize,
    /// `[batch * (tokens + 1)]`: per-query prefix sums starting at 0.
    pub local_offsets: Vec<u32>,
    /// `[batch * tokens]`: `q * cells_per_query + local_offsets[q, t]`.
    pub batch_probe_offsets: Vec<u32>,
    /// `[batch * cells_per_query]`: query-local token ID owning each cell.
    pub cell_tokens: Vec<u32>,
}

impl AdaptiveProbePlan {
    pub fn build(token_nprobes: Vec<u32>, batch: usize, tokens: usize) -> Self {
        let mut max_token_nprobe = 0usize;
        let mut cells_per_query = 0usize;
        let mut local_offsets = vec![0u32; batch * (tokens + 1)];
        for q in 0..batch {
            let row = &token_nprobes[q * tokens..(q + 1) * tokens];
            let offs = &mut local_offsets[q * (tokens + 1)..(q + 1) * (tokens + 1)];
            let mut sum = 0u32;
            offs[0] = 0;
            for (t, &p) in row.iter().enumerate() {
                max_token_nprobe = max_token_nprobe.max(p as usize);
                sum += p;
                offs[t + 1] = sum;
            }
            cells_per_query = cells_per_query.max(sum as usize);
        }
        let mut batch_probe_offsets = vec![0u32; batch * tokens];
        let mut cell_tokens = vec![0u32; batch * cells_per_query];
        for q in 0..batch {
            let base = (q * cells_per_query) as u32;
            let row = &token_nprobes[q * tokens..(q + 1) * tokens];
            let offs = &local_offsets[q * (tokens + 1)..(q + 1) * (tokens + 1)];
            let dst_offs = &mut batch_probe_offsets[q * tokens..(q + 1) * tokens];
            let dst_toks = &mut cell_tokens[q * cells_per_query..(q + 1) * cells_per_query];
            for (t, &p) in row.iter().enumerate() {
                let start = offs[t] as usize;
                dst_offs[t] = base + offs[t];
                for slot in &mut dst_toks[start..start + p as usize] {
                    *slot = t as u32;
                }
            }
        }
        Self {
            token_nprobes,
            max_token_nprobe,
            cells_per_query,
            local_offsets,
            batch_probe_offsets,
            cell_tokens,
        }
    }
}

/// Whether per-token adaptive probe counts are needed for this search call.
#[inline]
pub fn uses_per_token_nprobes(
    weighting: ProbeWeighting,
    stage1_skip_frac: f32,
    stage2_active: bool,
) -> bool {
    weighting == ProbeWeighting::Rq2 || (stage2_active && stage1_skip_frac > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pole_computation_handles_anisotropic_and_zero_mean() {
        let (pole, norm) = pole_from_sum(&[8.0, 6.0, 0.0, 0.0], 10);
        assert!((norm - 1.0).abs() < 1e-6);
        assert!((pole[0] - 0.8).abs() < 1e-6);
        assert!((pole[1] - 0.6).abs() < 1e-6);
        assert_eq!(pole[2], 0.0);

        let (zero_pole, zero_norm) = pole_from_sum(&[0.0, 0.0, 0.0, 0.0], 10);
        assert_eq!(zero_norm, 0.0);
        assert_eq!(zero_pole, vec![0.0; 4]);

        let centroids = [1.0, 0.0, 0.0, 1.0];
        let (est, est_norm) = estimate_pole_from_centroids(&centroids, &[3, 1], 2);
        // Weighted mean = [0.75, 0.25], norm = sqrt(0.625)
        let expected_norm = (0.75f64 * 0.75 + 0.25 * 0.25).sqrt() as f32;
        assert!((est_norm - expected_norm).abs() < 1e-6);
        assert!((est[0] - 0.75 / expected_norm).abs() < 1e-6);
        assert!((est[1] - 0.25 / expected_norm).abs() < 1e-6);
    }

    #[test]
    fn rq2_self_gates_to_uniform_on_isotropic_and_preserves_budget() {
        // Exact zero pole => r_q = 1 for all active tokens => exact uniform p_avg.
        let pole = [0.0f32; 4];
        let query = [
            1.0, 0.0, 0.0, 0.0, // active
            0.0, 1.0, 0.0, 0.0, // active
            0.0, 0.0, 0.0, 0.0, // masked padding
            0.0, 0.0, 1.0, 0.0, // active
            0.0, 0.0, 0.0, 1.0, // active
        ];
        let probes = allocate_query_nprobes(&query, 5, 4, &pole, 4, 128, ProbeWeighting::Rq2, 0.0, false);
        assert_eq!(probes, vec![4, 4, 0, 4, 4]);

        // Anisotropic pole along e_0: tokens farther from e_0 receive more probes,
        // total budget stays exact L_q * p_avg.
        let pole = [1.0, 0.0, 0.0, 0.0];
        let query = [
            0.99, 0.14106736, 0.0, 0.0, // close to pole: r_q^2 ~ 0.02
            0.8660254, 0.50, 0.0, 0.0,  // medium: r_q^2 = 0.25
            0.50, 0.8660254, 0.0, 0.0,  // far: r_q^2 = 0.75
            0.00, 1.0, 0.0, 0.0,        // orthogonal: r_q^2 = 1.00
        ];
        let probes =
            allocate_query_nprobes(&query, 4, 4, &pole, 4, 128, ProbeWeighting::Rq2, 0.0, false);
        assert_eq!(probes.iter().sum::<u32>(), 16);
        assert_eq!(probes[0], 0);
        assert!(probes[0] < probes[1]);
        assert!(probes[1] < probes[2]);
        assert!(probes[2] < probes[3]);
    }

    #[test]
    fn rq2_water_filling_respects_p_max_and_total_budget() {
        // 20 tokens: 1 orthogonal token (r_q=1) + 19 near-pole tokens (r_q=0.01)
        // p_avg = 4, K = 100 => p_max = 64, B = 80.
        // Without water-filling, token 0 would want ~80 > 64.
        let mut r_q = vec![0.01f32; 20];
        r_q[0] = 1.0;
        let active = vec![true; 20];
        let probes = allocate_query_nprobes_from_rq(&r_q, &active, 4, 100, ProbeWeighting::Rq2, 0.0, false);
        assert_eq!(probes[0], 64);
        assert_eq!(probes.iter().sum::<u32>(), 80);
        assert!(probes.iter().all(|&p| p <= 64));
    }

    #[test]
    fn short_queries_and_stage1_skipping_behave_as_specified() {
        // L_q <= 2 always gets uniform p_avg and skips 0 tokens.
        for l_q in [1usize, 2] {
            let r_q = vec![0.01f32, 1.0][..l_q].to_vec();
            let active = vec![true; l_q];
            let probes = allocate_query_nprobes_from_rq(&r_q, &active, 4, 64, ProbeWeighting::Rq2, 0.5, true);
            assert_eq!(probes, vec![4u32; l_q]);
        }

        // L_q = 10, skip_frac = 0.30, stage2_active = true => skips 3 lowest r_q tokens.
        let r_q = [0.05, 0.90, 0.10, 0.80, 0.02, 0.70, 0.60, 0.50, 0.40, 0.30];
        let active = [true; 10];
        let skipped = allocate_query_nprobes_from_rq(&r_q, &active, 4, 128, ProbeWeighting::Rq2, 0.30, true);
        // Lowest 3 are indices 4 (0.02), 0 (0.05), 2 (0.10).
        assert_eq!(skipped[4], 0);
        assert_eq!(skipped[0], 0);
        assert_eq!(skipped[2], 0);
        // Kept 7 tokens share budget 7 * 4 = 28.
        assert_eq!(skipped.iter().sum::<u32>(), 28);

        // When stage2_active = false, stage1_skip_frac is ignored.
        let unskipped = allocate_query_nprobes_from_rq(&r_q, &active, 4, 128, ProbeWeighting::Rq2, 0.30, false);
        assert_eq!(unskipped.iter().sum::<u32>(), 40);

        // Extreme skip_frac = 0.95 still keeps at least 2 tokens probed.
        let min_kept = allocate_query_nprobes_from_rq(&r_q, &active, 4, 128, ProbeWeighting::Uniform, 0.95, true);
        assert_eq!(min_kept.iter().filter(|&&p| p > 0).count(), 2);
        assert_eq!(min_kept[1], 4);
        assert_eq!(min_kept[3], 4);
    }
}
