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
const ISOTROPIC_NORM_GATE: f32 = 0.1;

/// Per-query-token Stage-1 probe allocation strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ProbeWeighting {
    Uniform,
    #[default]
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

/// Load required `pole_u1.npy` (`[f32; D]`).
pub fn load_pole(index_path: &Path, dim: usize) -> Result<Vec<f32>> {
    let path = index_path.join(POLE_FILE);
    let pole = read_floats(&path, &[i64::try_from(dim)?])?;
    ensure!(
        pole.iter().all(|v| v.is_finite()),
        "{POLE_FILE} contains non-finite values"
    );
    Ok(pole)
}

/// Compute `r_{q,i} = sqrt(max(0, 1 - cos(q_i, u_1)^2))` for one query token.
/// Returns `-1.0` for inactive (all-zero / masked) tokens so a single `f32`
/// array carries both `r_q` and the activity mask (1 D2H sync on CUDA).
#[inline]
pub fn compute_token_rq(token: &[f32], pole_u1: &[f32]) -> f32 {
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
        return -1.0;
    }
    let cos = (dot / norm2.sqrt()).clamp(-1.0, 1.0);
    (1.0 - cos * cos).max(0.0).sqrt()
}

/// Allocate per-token Stage-1 probe counts from precomputed `r_q` values
/// (negative values denote inactive/masked tokens and always receive `0` probes).
///
/// - Under `ProbeWeighting::Uniform` or ultra-short active queries (`L_q <= 2`),
///   each active token receives `nprobe` uniformly.
/// - Under `ProbeWeighting::Rq2` with `L_q > 2`, the total probe budget
///   `B = L_q * nprobe` is allocated proportionally to
///   `w_i = max(r_{q,i}, 1e-4)^2`, capped at `p_max = min(K, max(64, 4 * nprobe))`,
///   with convex water-filling for capped tokens and remainder distributed to
///   the highest-`w_i` tokens (deterministic tie-break by token index).
pub fn allocate_query_nprobes_from_rq(
    r_q: &[f32],
    nprobe: usize,
    num_centroids: usize,
    weighting: ProbeWeighting,
) -> Vec<u32> {
    let tokens = r_q.len();
    let mut out = vec![0u32; tokens];
    let p_avg = nprobe.min(num_centroids);
    if tokens == 0 || p_avg == 0 || num_centroids == 0 {
        return out;
    }

    let active_indices: Vec<usize> = r_q
        .iter()
        .enumerate()
        .filter_map(|(t, &r)| (r >= 0.0).then_some(t))
        .collect();
    let l_q = active_indices.len();
    if l_q == 0 {
        return out;
    }

    if weighting == ProbeWeighting::Uniform || l_q <= 2 {
        let p = p_avg as u32;
        for &t in &active_indices {
            out[t] = p;
        }
        return out;
    }

    let p_max = num_centroids.min(64usize.max(p_avg.saturating_mul(4)));
    let budget = l_q.saturating_mul(p_avg);
    let weights: Vec<f64> = active_indices
        .iter()
        .map(|&t| {
            let r = f64::from(r_q[t]).max(MIN_RQ_WEIGHT);
            r * r
        })
        .collect();

    let mut probes = vec![0usize; l_q];
    let mut locked = vec![false; l_q];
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
        for i in 0..l_q {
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
            for i in 0..l_q {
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
        let mut order: Vec<usize> = (0..l_q).collect();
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
pub fn allocate_query_nprobes(
    query: &[f32],
    tokens: usize,
    dim: usize,
    pole_u1: &[f32],
    nprobe: usize,
    num_centroids: usize,
    weighting: ProbeWeighting,
) -> Vec<u32> {
    let r_q: Vec<f32> = query
        .chunks_exact(dim)
        .take(tokens)
        .map(|token| compute_token_rq(token, pole_u1))
        .collect();
    allocate_query_nprobes_from_rq(&r_q, nprobe, num_centroids, weighting)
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
            );
            dst.copy_from_slice(&probes);
        });
    out
}

/// Compact CSR cell layout for per-token adaptive probe counts across a batch.
///
/// Every query occupies `cells_per_query = max_q sum_t p[q, t] <= tokens * p_avg`
/// cells instead of `tokens * max_p`, keeping CUDA selection/range scratch and
/// scans proportional to the actual probe budget.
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
/// Short-circuits to uniform on isotropic indexes (`||mu_D|| < 0.1`), avoiding
/// the adaptive overhead and CUDA D2H sync completely.
#[inline]
pub fn uses_per_token_nprobes(weighting: ProbeWeighting, doc_mean_norm: f32) -> bool {
    weighting == ProbeWeighting::Rq2 && doc_mean_norm >= ISOTROPIC_NORM_GATE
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
    }

    #[test]
    fn rq2_self_gates_to_uniform_on_isotropic_and_preserves_budget() {
        let pole = [0.0f32; 4];
        let query = [
            1.0, 0.0, 0.0, 0.0, // active
            0.0, 1.0, 0.0, 0.0, // active
            0.0, 0.0, 0.0, 0.0, // masked padding
            0.0, 0.0, 1.0, 0.0, // active
            0.0, 0.0, 0.0, 1.0, // active
        ];
        let probes = allocate_query_nprobes(&query, 5, 4, &pole, 4, 128, ProbeWeighting::Rq2);
        assert_eq!(probes, vec![4, 4, 0, 4, 4]);
        assert!(!uses_per_token_nprobes(ProbeWeighting::Rq2, 0.05));
        assert!(uses_per_token_nprobes(ProbeWeighting::Rq2, 0.80));
        assert!(!uses_per_token_nprobes(ProbeWeighting::Uniform, 0.98));

        let pole = [1.0, 0.0, 0.0, 0.0];
        let query = [
            0.99, 0.14106736, 0.0, 0.0, // close to pole: r_q^2 ~ 0.02
            0.8660254, 0.50, 0.0, 0.0, // medium: r_q^2 = 0.25
            0.50, 0.8660254, 0.0, 0.0, // far: r_q^2 = 0.75
            0.00, 1.0, 0.0, 0.0, // orthogonal: r_q^2 = 1.00
        ];
        let probes = allocate_query_nprobes(&query, 4, 4, &pole, 4, 128, ProbeWeighting::Rq2);
        assert_eq!(probes.iter().sum::<u32>(), 16);
        assert_eq!(probes[0], 0);
        assert!(probes[0] < probes[1]);
        assert!(probes[1] < probes[2]);
        assert!(probes[2] < probes[3]);
    }

    #[test]
    fn rq2_water_filling_respects_p_max_and_total_budget() {
        let mut r_q = vec![0.01f32; 20];
        r_q[0] = 1.0;
        let probes = allocate_query_nprobes_from_rq(&r_q, 4, 100, ProbeWeighting::Rq2);
        assert_eq!(probes[0], 64);
        assert_eq!(probes.iter().sum::<u32>(), 80);
        assert!(probes.iter().all(|&p| p <= 64));
    }

    #[test]
    fn short_queries_always_get_uniform_probes() {
        for l_q in [1usize, 2] {
            let r_q = vec![0.01f32, 1.0][..l_q].to_vec();
            let probes = allocate_query_nprobes_from_rq(&r_q, 4, 64, ProbeWeighting::Rq2);
            assert_eq!(probes, vec![4u32; l_q]);
        }
    }
}
