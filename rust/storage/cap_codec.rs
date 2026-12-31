//! Spherical-Cap Residual Codec (`CapCodec`) math, Householder pole alignment,
//! and optional per-dimension residual scaling (`residual_dim_scales.npy`).

use crate::storage::{
    metadata::CapCodecConfig,
    npy::{read_floats, write_header, Dtype},
};
use anyhow::{ensure, Result};
use half::f16;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

pub const CAP_SCALES_COMPACTED: &str = "cap_scales.compacted.npy";
pub const DIM_SCALES_FILE: &str = "residual_dim_scales.npy";
pub const CAP_TAN_MIN_NORM: f32 = 1e-6;
pub const DIM_SCALE_MIN_STD: f32 = 1e-5;
const POLE_NORM_EPS: f64 = 1e-12;

pub(crate) fn cap_scales_chunk_file(idx: usize) -> String {
    format!("{idx}.cap_scales.npy")
}

/// Numerically stable symmetric orthogonal Householder reflection mapping the
/// corpus pole `u_1` onto `e_0 = [1, 0, ..., 0]` in `O(D)` time per vector.
///
/// Defined as `H x = sign * (x - 2 (w^T x) w)`, which satisfies:
/// - `H^T = H` and `H^2 = I` (exact inner-product preservation `(Hx)·(Hy) = x·y`)
/// - `H u_1 = e_0` with zero catastrophic cancellation even when `u_1 ≈ ±e_0`
/// - `H = I` (`w = 0, sign = +1`) when `||u_1||_2 <= 1e-12`
#[derive(Clone, Debug)]
pub struct HouseholderTransform {
    pub w: Vec<f32>,
    pub sign: f32,
}

impl HouseholderTransform {
    pub fn from_pole(pole_u1: &[f32]) -> Self {
        let dim = pole_u1.len();
        if dim == 0 {
            return Self {
                w: Vec::new(),
                sign: 1.0,
            };
        }
        let mut norm2 = 0.0f64;
        for &v in pole_u1 {
            norm2 += f64::from(v) * f64::from(v);
        }
        let norm = norm2.sqrt();
        if !norm.is_finite() || norm <= POLE_NORM_EPS {
            return Self {
                w: vec![0.0; dim],
                sign: 1.0,
            };
        }
        let inv = 1.0 / norm;
        let mut v: Vec<f64> = pole_u1.iter().map(|&x| f64::from(x) * inv).collect();
        // Avoid cancellation: reflect toward -e_0 if u1[0] > 0, then negate.
        let sign = if v[0] <= 0.0 {
            v[0] -= 1.0;
            1.0f32
        } else {
            v[0] += 1.0;
            -1.0f32
        };
        let v_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if !v_norm.is_finite() || v_norm <= POLE_NORM_EPS {
            return Self {
                w: vec![0.0; dim],
                sign: 1.0,
            };
        }
        let inv_v = 1.0 / v_norm;
        let w = v.into_iter().map(|x| (x * inv_v) as f32).collect();
        Self { w, sign }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.w.len()
    }

    #[inline]
    pub fn apply_f32(&self, src: &[f32], dst: &mut [f32]) {
        debug_assert_eq!(src.len(), self.w.len());
        debug_assert_eq!(dst.len(), self.w.len());
        let mut dot = 0.0f32;
        for (&x, &wi) in src.iter().zip(&self.w) {
            dot += x * wi;
        }
        let two_dot = 2.0 * dot;
        let s = self.sign;
        for ((&x, &wi), out) in src.iter().zip(&self.w).zip(dst.iter_mut()) {
            *out = s * (x - two_dot * wi);
        }
    }

    #[inline]
    pub fn apply_f16_to_f32(&self, src: &[f16], dst: &mut [f32]) {
        debug_assert_eq!(src.len(), self.w.len());
        debug_assert_eq!(dst.len(), self.w.len());
        let mut dot = 0.0f32;
        for (&x, &wi) in src.iter().zip(&self.w) {
            dot += x.to_f32() * wi;
        }
        let two_dot = 2.0 * dot;
        let s = self.sign;
        for ((&x, &wi), out) in src.iter().zip(&self.w).zip(dst.iter_mut()) {
            *out = s * (x.to_f32() - two_dot * wi);
        }
    }

    pub fn apply_rows_f32(&self, rows: &[f32]) -> Vec<f32> {
        let dim = self.w.len();
        if dim == 0 || rows.is_empty() {
            return Vec::new();
        }
        debug_assert_eq!(rows.len() % dim, 0);
        let mut out = vec![0.0f32; rows.len()];
        for (src, dst) in rows.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            self.apply_f32(src, dst);
        }
        out
    }

    /// Compute `(H C_c)[0]` for every centroid row `C_c` in `centroids` (`K × D`).
    pub fn centroid_alphas(&self, centroids: &[f32]) -> Vec<f32> {
        let dim = self.w.len();
        if dim == 0 || centroids.is_empty() {
            return Vec::new();
        }
        debug_assert_eq!(centroids.len() % dim, 0);
        let w0 = self.w[0];
        let s = self.sign;
        centroids
            .chunks_exact(dim)
            .map(|c| {
                let mut dot = 0.0f32;
                for (&x, &wi) in c.iter().zip(&self.w) {
                    dot += x * wi;
                }
                s * (c[0] - 2.0 * dot * w0)
            })
            .collect()
    }
}

#[inline(always)]
pub fn range_step(min: f32, max: f32) -> f32 {
    let span = max - min;
    if span.is_finite() && span > 1e-7 {
        span / 255.0
    } else {
        0.0
    }
}

#[inline(always)]
pub fn quantize_u8(value: f32, min: f32, step: f32) -> u8 {
    if step <= 0.0 || !value.is_finite() {
        0
    } else {
        ((value - min) / step).round().clamp(0.0, 255.0) as u8
    }
}

#[inline(always)]
pub fn dequantize_u8(code: u8, min: f32, step: f32) -> f32 {
    min + f32::from(code) * step
}

/// Auto-range finite samples using 0.05%–99.95% quantiles when `len > 2048`
/// (exact min/max on smaller samples so tiny corpora do not clip).
pub fn auto_range_quantiles(samples: &[f32], fallback: (f32, f32)) -> (f32, f32) {
    let mut valid: Vec<f32> = samples.iter().copied().filter(|v| v.is_finite()).collect();
    if valid.is_empty() {
        return fallback;
    }
    valid.sort_unstable_by(f32::total_cmp);
    let (lo, hi) = if valid.len() <= 2048 {
        (valid[0], valid[valid.len() - 1])
    } else {
        let trim = valid.len() * 5 / 10_000;
        (valid[trim], valid[valid.len() - 1 - trim])
    };
    if !lo.is_finite() || !hi.is_finite() || hi < lo {
        return fallback;
    }
    (lo, hi)
}

impl CapCodecConfig {
    #[inline(always)]
    pub fn alpha_step(self) -> f32 {
        range_step(self.alpha_min, self.alpha_max)
    }

    #[inline(always)]
    pub fn scale_step(self) -> f32 {
        range_step(self.scale_min, self.scale_max)
    }

    #[inline(always)]
    pub fn quantize_alpha(self, alpha: f32) -> u8 {
        quantize_u8(alpha, self.alpha_min, self.alpha_step())
    }

    #[inline(always)]
    pub fn dequantize_alpha(self, code: u8) -> f32 {
        dequantize_u8(code, self.alpha_min, self.alpha_step())
    }

    #[inline(always)]
    pub fn quantize_scale(self, scale: f32) -> u8 {
        quantize_u8(scale, self.scale_min, self.scale_step())
    }

    #[inline(always)]
    pub fn dequantize_scale(self, code: u8) -> f32 {
        dequantize_u8(code, self.scale_min, self.scale_step())
    }
}

pub fn write_dim_scales(dir: &Path, scales: &[f32]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(dir.join(DIM_SCALES_FILE))?);
    write_header(&mut writer, Dtype::F32, &[scales.len()])?;
    for &value in scales {
        writer.write_all(&value.to_le_bytes())?;
    }
    writer.flush()?;
    Ok(())
}

/// Load optional `residual_dim_scales.npy` (`[f32; dim]`). Returns `None` when
/// absent and `required == false` (preserving v3.0.0 backward compatibility).
pub fn load_dim_scales(index_path: &Path, dim: usize, required: bool) -> Result<Option<Vec<f32>>> {
    let path = index_path.join(DIM_SCALES_FILE);
    if !path.try_exists()? {
        ensure!(
            !required,
            "Metadata expects {DIM_SCALES_FILE}, but file is missing"
        );
        return Ok(None);
    }
    let scales = read_floats(&path, &[i64::try_from(dim)?])?;
    ensure!(
        scales.iter().all(|&v| v.is_finite() && v > 0.0),
        "{DIM_SCALES_FILE} must contain finite positive values"
    );
    Ok(Some(scales))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn householder_is_orthogonal_involution_mapping_pole_to_e0() {
        let cases: Vec<Vec<f32>> = vec![
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![-1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.6, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            vec![0.9999, 0.01, -0.005, 0.002, 0.003, -0.004, 0.001, -0.002],
            vec![-0.4, 0.3, -0.5, 0.2, 0.1, -0.3, 0.5, -0.2],
        ];
        for raw_pole in cases {
            let norm = raw_pole.iter().map(|&v| v * v).sum::<f32>().sqrt();
            let pole: Vec<f32> = raw_pole.iter().map(|&v| v / norm).collect();
            let h = HouseholderTransform::from_pole(&pole);
            let mut mapped = vec![0.0; pole.len()];
            h.apply_f32(&pole, &mut mapped);
            assert!((mapped[0] - 1.0).abs() < 1e-6, "mapped[0]={}", mapped[0]);
            for &coord in &mapped[1..] {
                assert!(coord.abs() < 1e-6, "coord={coord}");
            }

            // Inner products and involution hold for arbitrary signed vectors.
            let x = [0.3f32, -0.7, 0.2, -0.1, 0.5, 0.4, -0.2, 0.1];
            let y = [-0.6f32, 0.1, 0.4, -0.5, 0.2, -0.3, 0.7, -0.4];
            let mut hx = vec![0.0; 8];
            let mut hy = vec![0.0; 8];
            let mut hhx = vec![0.0; 8];
            h.apply_f32(&x, &mut hx);
            h.apply_f32(&y, &mut hy);
            h.apply_f32(&hx, &mut hhx);
            let dot_orig: f32 = x.iter().zip(&y).map(|(a, b)| a * b).sum();
            let dot_h: f32 = hx.iter().zip(&hy).map(|(a, b)| a * b).sum();
            assert!((dot_orig - dot_h).abs() < 1e-5);
            for (a, b) in x.iter().zip(&hhx) {
                assert!((a - b).abs() < 1e-5);
            }
            // centroid_alphas matches (H x)[0] exactly.
            let alphas = h.centroid_alphas(&x);
            assert!((alphas[0] - hx[0]).abs() < 1e-6);
        }

        // Zero pole degenerates cleanly to identity.
        let h_zero = HouseholderTransform::from_pole(&[0.0; 8]);
        let x = [0.25f32, -0.5, 0.75, -1.0, 0.0, 0.5, -0.25, 0.125];
        let mut out = vec![0.0; 8];
        h_zero.apply_f32(&x, &mut out);
        assert_eq!(out, x);
        assert_eq!(h_zero.centroid_alphas(&x), vec![x[0]]);
    }

    #[test]
    fn signed_alpha_quantization_preserves_negative_values() {
        let cfg = CapCodecConfig {
            alpha_min: -0.95,
            alpha_max: 0.95,
            scale_min: 0.5,
            scale_max: 1.5,
        };
        for alpha in [-0.95f32, -0.5, 0.0, 0.5, 0.95] {
            let code = cfg.quantize_alpha(alpha);
            let recon = cfg.dequantize_alpha(code);
            assert!((recon - alpha).abs() <= cfg.alpha_step() * 0.51);
        }
    }
}
