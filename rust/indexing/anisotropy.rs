//! Build-time anisotropy-native indexing primitives:
//! - Decoupled Angular Tangent K-Means projection & auto-gating (`||mu_D|| >= 0.75`)
//! - Anisotropy-Scaled Intra-Document Epsilon-Cover Token Pruning (`prune_beta`)

use anyhow::{ensure, Result};
use rayon::prelude::*;

pub const ANGULAR_KMEANS_NORM_GATE: f32 = 0.75;
const NORM_EPS: f32 = 1e-12;

/// Configuration for anisotropy-scaled intra-document epsilon-cover pruning.
#[derive(Clone, Copy)]
pub struct TokenPruneConfig<'a> {
    pub pole_u1: &'a [f32],
    pub tau_sim: f32,
}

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

/// Validate `prune_beta`: `0.0` disables token pruning, `(0.0, 1.0)` enables
/// anisotropy-scaled intra-document epsilon-cover pruning.
pub fn validate_prune_beta(beta: f32) -> Result<f32> {
    ensure!(
        beta.is_finite() && (0.0..1.0).contains(&beta),
        "prune_beta must be finite and in [0.0, 1.0), got {beta}"
    );
    Ok(if beta == 0.0 { 0.0 } else { beta })
}

/// Compute the pairwise cosine threshold `tau_sim = 1 - beta * (1 - ||mu_D||^2)`.
///
/// On the unit sphere, `E[1 - v_i . v_j] = 1 - ||mu_D||^2` is the exact corpus
/// mean pairwise cosine distance. A candidate token `v_j` is dropped iff an
/// already-kept token `v_k` in the same document satisfies `v_j . v_k >= tau_sim`,
/// bounding worst-case per-query-token MaxSim perturbation by
/// `sqrt(2 * beta * (1 - ||mu_D||^2))`.
#[inline]
pub fn epsilon_cover_threshold(doc_mean_norm: f32, beta: f32) -> f32 {
    let mu = doc_mean_norm.clamp(0.0, 1.0);
    let pairwise_var = (1.0 - mu * mu).max(0.0);
    (1.0 - beta * pairwise_var).clamp(-1.0, 1.0)
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (x, y) in ac.by_ref().zip(bc.by_ref()) {
        s0 += x[0] * y[0];
        s1 += x[1] * y[1];
        s2 += x[2] * y[2];
        s3 += x[3] * y[3];
    }
    let mut rem = 0.0f32;
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder()) {
        rem += x * y;
    }
    (s0 + s1) + (s2 + s3) + rem
}

/// Project one vector onto the unit tangent sphere orthogonal to `pole_u1`:
/// `tilde_x = normalize(x - (x . u1) * u1)`.
/// If the tangent norm is zero/near-zero, leaves `normalize(x)` unchanged.
#[inline]
fn project_tangent_one(src: &[f32], pole_u1: &[f32], dst: &mut [f32]) {
    let dot = dot_f32(src, pole_u1);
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
        let norm2 = dot_f32(src, src);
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

/// Anisotropy-scaled greedy real-token epsilon-cover for a single document.
///
/// Tokens are scanned in ascending order of `alpha_j = v_j . u_1` (most
/// discriminative / farthest-from-pole content tokens first; polar filler
/// last). A token is dropped iff an already-kept real token in the same
/// document has cosine similarity `>= config.tau_sim`.
///
/// Returns `None` when the document is untouched (`doc_len <= 2`,
/// `tau_sim >= 1.0`, or no token is redundant). Otherwise returns the sorted
/// original indices of kept tokens.
pub fn prune_document_tokens(
    doc_rows: &[f32],
    dim: usize,
    config: TokenPruneConfig<'_>,
) -> Option<Vec<usize>> {
    if dim == 0 || !config.tau_sim.is_finite() || config.tau_sim >= 1.0 {
        return None;
    }
    let doc_len = doc_rows.len() / dim;
    if doc_len <= 2 {
        return None;
    }

    // Unit-normalize all rows once so inner-loop dot products are pure SIMD.
    let mut unit = vec![0.0f32; doc_len * dim];
    for (src, dst) in doc_rows.chunks_exact(dim).zip(unit.chunks_exact_mut(dim)) {
        let norm = dot_f32(src, src).sqrt();
        if norm > NORM_EPS {
            let inv = 1.0 / norm;
            for (&x, out) in src.iter().zip(dst.iter_mut()) {
                *out = x * inv;
            }
        }
    }

    let has_pole = config.pole_u1.len() == dim && pole_is_nonzero(config.pole_u1);
    let mut order: Vec<usize> = (0..doc_len).collect();
    if has_pole {
        let alphas: Vec<f32> = unit
            .chunks_exact(dim)
            .map(|row| dot_f32(row, config.pole_u1))
            .collect();
        order.sort_by(|&a, &b| alphas[a].total_cmp(&alphas[b]).then_with(|| a.cmp(&b)));
    }

    let mut kept_vecs = Vec::with_capacity(doc_len * dim);
    let mut kept_mask = vec![false; doc_len];
    let mut kept_count = 0usize;

    let first = order[0];
    kept_vecs.extend_from_slice(&unit[first * dim..(first + 1) * dim]);
    kept_mask[first] = true;
    kept_count += 1;

    for &j in &order[1..] {
        let vj = &unit[j * dim..(j + 1) * dim];
        let mut covered = false;
        for vk in kept_vecs.chunks_exact(dim) {
            if dot_f32(vj, vk) >= config.tau_sim {
                covered = true;
                break;
            }
        }
        if !covered {
            kept_vecs.extend_from_slice(vj);
            kept_mask[j] = true;
            kept_count += 1;
        }
    }

    if kept_count == doc_len {
        return None;
    }
    let kept: Vec<usize> = (0..doc_len).filter(|&j| kept_mask[j]).collect();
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
    fn prune_beta_validation_and_threshold_scaling() {
        assert_eq!(validate_prune_beta(0.0).unwrap(), 0.0);
        assert_eq!(
            validate_prune_beta(-0.0).unwrap().to_bits(),
            0.0f32.to_bits()
        );
        assert_eq!(validate_prune_beta(0.06).unwrap(), 0.06);
        assert!(validate_prune_beta(-0.01).is_err());
        assert!(validate_prune_beta(1.0).is_err());
        assert!(validate_prune_beta(1.5).is_err());
        assert!(validate_prune_beta(f32::NAN).is_err());
        assert!(validate_prune_beta(f32::INFINITY).is_err());

        // Exact pairwise variance scaling: tau = 1 - beta * (1 - mu^2).
        let t_tight = epsilon_cover_threshold(0.98, 0.06);
        let t_mid = epsilon_cover_threshold(0.70, 0.06);
        let t_iso = epsilon_cover_threshold(0.0, 0.06);
        assert!((t_tight - (1.0 - 0.06 * (1.0 - 0.98 * 0.98))).abs() < 1e-6);
        assert!((t_mid - (1.0 - 0.06 * (1.0 - 0.70 * 0.70))).abs() < 1e-6);
        assert!((t_iso - 0.94).abs() < 1e-6);
        assert!(t_tight > t_mid && t_mid > t_iso);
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
    fn epsilon_cover_preserves_distinct_high_alpha_tokens_and_scales_monotonically() {
        let pole = [1.0, 0.0, 0.0, 0.0];

        // Short doc (L_d = 2) -> untouched.
        let short_doc = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0];
        let cfg = TokenPruneConfig {
            pole_u1: &pole,
            tau_sim: 0.99,
        };
        assert_eq!(prune_document_tokens(&short_doc, 4, cfg), None);

        // Doc with:
        // - 1 distinct content token (low alpha = 0.85, tangent +y)
        // - 1 distinct [CLS]-like high-alpha token (alpha = 0.985, tangent -z)
        // - 4 near-duplicate polar stopwords (alpha = 0.990..0.993, tangent +z)
        let mut doc = Vec::new();
        let mut push_vec = |alpha: f32, ty: f32, tz: f32| {
            let r = (1.0f32 - alpha * alpha).max(0.0).sqrt();
            let tn = (ty * ty + tz * tz).sqrt();
            doc.extend_from_slice(&[alpha, r * ty / tn, r * tz / tn, 0.0]);
        };
        push_vec(0.85, 1.0, 0.0); // idx 0: content token
        push_vec(0.985, 0.0, -1.0); // idx 1: [CLS]-like high-alpha token in opposite tangent dir
        for k in 0..4 {
            push_vec(0.990 + k as f32 * 0.001, 0.0, 1.0); // idx 2..5: duplicate stopwords
        }

        // At mu=0.974, beta=0.06 => tau_sim ~ 0.9969.
        // Cosine between idx 1 and idx 2 is 0.985*0.990 - sqrt(1-0.985^2)*sqrt(1-0.990^2) ~ 0.951 < tau_sim,
        // so idx 1 MUST survive, while idx 2..5 (pairwise cos >= 0.9999) collapse to 1 token!
        let tau = epsilon_cover_threshold(0.974, 0.06);
        let kept = prune_document_tokens(
            &doc,
            4,
            TokenPruneConfig {
                pole_u1: &pole,
                tau_sim: tau,
            },
        )
        .unwrap();
        assert_eq!(kept.len(), 3);
        assert!(kept.contains(&0), "content token must survive");
        assert!(kept.contains(&1), "distinct high-alpha token must survive");
        assert_eq!(kept.iter().filter(|&&j| (2..6).contains(&j)).count(), 1);
        // Ascending-alpha priority keeps idx 2 (lowest alpha among the 4 duplicates).
        assert!(kept.contains(&2));

        // Zero-pole (isotropic) fallback still collapses exact duplicates cleanly.
        let iso_kept = prune_document_tokens(
            &doc,
            4,
            TokenPruneConfig {
                pole_u1: &[0.0; 4],
                tau_sim: tau,
            },
        )
        .unwrap();
        assert_eq!(iso_kept.len(), 3);
    }
}
