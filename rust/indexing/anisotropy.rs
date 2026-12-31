//! Build-time anisotropy-native indexing primitives:
//! - Decoupled Angular Tangent K-Means projection & auto-gating (`||mu_D|| >= 0.75`)
//! - Self-controlling Polar-Core Document Token Pruning (`a988_cap25_med`)

use rayon::prelude::*;

pub const ANGULAR_KMEANS_NORM_GATE: f32 = 0.75;
// Not ideal and ugly to hardcode these two thresholds, but the numbers were
// hill-climbed empirically and this is the best solution we could find.
pub const POLAR_ALPHA_THRESH: f32 = 0.988;
pub const POLAR_MAX_DROP_FRAC: f32 = 0.25;
const NORM_EPS: f32 = 1e-12;
const NORM_EPS_F64: f64 = 1e-12;

#[inline]
pub fn pole_is_nonzero(pole_u1: &[f32]) -> bool {
    let norm2: f32 = pole_u1.iter().map(|&v| v * v).sum();
    norm2.is_finite() && norm2 > NORM_EPS * NORM_EPS
}

/// Auto-gate Decoupled Angular Tangent K-Means when `||mu_D|| >= 0.75`.
#[inline]
pub fn should_use_angular_kmeans(doc_mean_norm: f32, pole_u1: &[f32]) -> bool {
    pole_is_nonzero(pole_u1) && doc_mean_norm >= ANGULAR_KMEANS_NORM_GATE
}

/// Project one vector onto the unit tangent sphere orthogonal to `pole_u1`:
/// `tilde_x = normalize(x - (x . u1) * u1)`.
/// If the tangent norm is zero/near-zero, leaves `normalize(x)` unchanged.
#[inline]
fn project_tangent_one(src: &[f32], pole_u1: &[f32], dst: &mut [f32]) {
    let mut dot = 0.0f32;
    for (&x, &u) in src.iter().zip(pole_u1) {
        dot += x * u;
    }
    let mut tnorm2 = 0.0f32;
    for ((&x, &u), out) in src.iter().zip(pole_u1).zip(dst.iter_mut()) {
        let t = x - dot * u;
        *out = t;
        tnorm2 += t * t;
    }
    let tnorm = tnorm2.sqrt();
    if tnorm > NORM_EPS {
        let inv = 1.0 / tnorm;
        for out in dst.iter_mut() {
            *out *= inv;
        }
    } else {
        let norm2: f32 = src.iter().map(|&x| x * x).sum();
        let norm = norm2.sqrt();
        if norm > NORM_EPS {
            let inv = 1.0 / norm;
            for (&x, out) in src.iter().zip(dst.iter_mut()) {
                *out = x * inv;
            }
        } else {
            dst.copy_from_slice(src);
        }
    }
}

/// Project a flat `[rows, dim]` FP32 matrix onto the unit tangent sphere
/// orthogonal to `pole_u1`.
pub fn project_tangent_rows_f32(values: &[f32], dim: usize, pole_u1: &[f32]) -> Vec<f32> {
    if values.is_empty() || dim == 0 {
        return Vec::new();
    }
    let mut out = vec![0.0f32; values.len()];
    if values.len() / dim >= 256 {
        out.par_chunks_exact_mut(dim)
            .zip(values.par_chunks_exact(dim))
            .for_each(|(dst, src)| project_tangent_one(src, pole_u1, dst));
    } else {
        for (dst, src) in out.chunks_exact_mut(dim).zip(values.chunks_exact(dim)) {
            project_tangent_one(src, pole_u1, dst);
        }
    }
    out
}

/// Self-controlling Polar-Core Document Token Pruning (`a988_cap25_med`).
///
/// Returns `None` when the document is untouched (short doc `<= 4`, fewer than
/// 2 polar-core tokens with `alpha >= 0.988`, `c_max <= 1`, or zero pole).
/// Otherwise returns the sorted indices of kept tokens (`len == L_d - |P| + 1`),
/// replacing the capped polar-core subset `P` with its single real medoid token.
pub fn prune_document_tokens(doc_rows: &[f32], dim: usize, pole_u1: &[f32]) -> Option<Vec<usize>> {
    if dim == 0 || !pole_is_nonzero(pole_u1) {
        return None;
    }
    let doc_len = doc_rows.len() / dim;
    if doc_len <= 4 {
        return None;
    }
    let c_max = (doc_len as f64 * f64::from(POLAR_MAX_DROP_FRAC)).round() as usize;
    if c_max <= 1 {
        return None;
    }

    let mut candidates: Vec<(usize, f32)> = Vec::new();
    for (j, row) in doc_rows.chunks_exact(dim).enumerate() {
        let mut dot = 0.0f32;
        let mut norm2 = 0.0f32;
        for (&v, &u) in row.iter().zip(pole_u1) {
            dot += v * u;
            norm2 += v * v;
        }
        let norm = norm2.sqrt();
        if norm > NORM_EPS {
            let alpha = (dot / norm).clamp(-1.0, 1.0);
            if alpha >= POLAR_ALPHA_THRESH {
                candidates.push((j, alpha));
            }
        }
    }
    if candidates.len() <= 1 {
        return None;
    }
    if candidates.len() > c_max {
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(c_max);
    }

    // Compute normalized mean of the collapsed set P in f64.
    let mut mean = vec![0.0f64; dim];
    for &(j, _) in &candidates {
        let row = &doc_rows[j * dim..(j + 1) * dim];
        let norm = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let inv = if norm > NORM_EPS_F64 { 1.0 / norm } else { 1.0 };
        for (acc, &v) in mean.iter_mut().zip(row) {
            *acc += f64::from(v) * inv;
        }
    }
    let mean_norm = mean.iter().map(|&v| v * v).sum::<f64>().sqrt();
    if mean_norm > NORM_EPS_F64 {
        let inv = 1.0 / mean_norm;
        for v in &mut mean {
            *v *= inv;
        }
    }

    // Pick the real medoid token j* = argmax_{j in P} (v_j . normalize(mean_P)).
    let mut best_j = candidates[0].0;
    let mut best_sim = f64::NEG_INFINITY;
    for &(j, _) in &candidates {
        let row = &doc_rows[j * dim..(j + 1) * dim];
        let norm = row
            .iter()
            .map(|&v| f64::from(v) * f64::from(v))
            .sum::<f64>()
            .sqrt();
        let inv = if norm > NORM_EPS_F64 { 1.0 / norm } else { 1.0 };
        let sim: f64 = row
            .iter()
            .zip(&mean)
            .map(|(&v, &m)| (f64::from(v) * inv) * m)
            .sum();
        if sim > best_sim || (sim == best_sim && j < best_j) {
            best_sim = sim;
            best_j = j;
        }
    }

    let mut dropped = vec![false; doc_len];
    for &(j, _) in &candidates {
        if j != best_j {
            dropped[j] = true;
        }
    }
    let kept: Vec<usize> = (0..doc_len).filter(|&j| !dropped[j]).collect();
    Some(kept)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn angular_kmeans_gate_checks_threshold() {
        let pole = [1.0, 0.0, 0.0, 0.0];
        let zero_pole = [0.0; 4];
        assert!(!should_use_angular_kmeans(0.74, &pole));
        assert!(should_use_angular_kmeans(0.75, &pole));
        assert!(should_use_angular_kmeans(0.76, &pole));
        assert!(!should_use_angular_kmeans(0.98, &zero_pole));
    }

    #[test]
    fn tangent_projection_orthogonalizes_and_guards_parallel_vectors() {
        let pole = [1.0, 0.0, 0.0, 0.0];
        let rows = [
            0.98, 0.19899749, 0.0, 0.0, // tilted from pole -> [0, 1, 0, 0]
            1.0, 0.0, 0.0, 0.0, // parallel to pole -> left unchanged [1, 0, 0, 0]
        ];
        let projected = project_tangent_rows_f32(&rows, 4, &pole);
        assert!(projected[0].abs() < 1e-6);
        assert!((projected[1] - 1.0).abs() < 1e-6);
        assert!((projected[4] - 1.0).abs() < 1e-6);
        assert!(projected[5].abs() < 1e-6);
    }

    #[test]
    fn polar_pruning_enforces_cap_medoid_and_zero_noop_on_wide_models() {
        let pole = [1.0, 0.0, 0.0, 0.0];

        // Short doc (L_d = 4) -> untouched.
        let mut short_doc = vec![0.0f32; 4 * 4];
        for i in 0..4 {
            short_doc[i * 4] = 1.0;
        }
        assert_eq!(prune_document_tokens(&short_doc, 4, &pole), None);

        // Wide-cone / answerai-like doc (all alpha <= 0.95 < 0.988) -> exact no-op.
        let mut wide_doc = vec![0.0f32; 12 * 4];
        for i in 0..12 {
            wide_doc[i * 4] = 0.95;
            wide_doc[i * 4 + 1] = (1.0f32 - 0.95 * 0.95).sqrt();
        }
        assert_eq!(prune_document_tokens(&wide_doc, 4, &pole), None);

        // Tight-cone doc (L_d = 12, 8 tokens >= 0.988): c_max = round(12 * 0.25) = 3,
        // collapses top 3 highest-alpha tokens into 1 real medoid => drops 2 tokens, keeps 10.
        let mut tight_doc = vec![0.0f32; 12 * 4];
        for i in 0..12 {
            let alpha = if i < 8 { 0.989 + i as f32 * 0.001 } else { 0.5 };
            let r = (1.0 - alpha * alpha).max(0.0).sqrt();
            tight_doc[i * 4] = alpha;
            tight_doc[i * 4 + 1] = r;
        }
        let kept = prune_document_tokens(&tight_doc, 4, &pole).unwrap();
        assert_eq!(kept.len(), 10);
        for j in [0, 1, 2, 3, 4, 8, 9, 10, 11] {
            assert!(kept.contains(&j), "missing non-collapsed token {j}");
        }
        assert_eq!(kept.iter().filter(|&&j| (5..=7).contains(&j)).count(), 1);
    }
}
