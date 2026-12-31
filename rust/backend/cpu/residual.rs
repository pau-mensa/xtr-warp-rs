//! Scoring directly from the index's packed residual bytes using 4-bit nibble LUTs.
//!
//! Sub-4-bit widths (`nbits=1` and `nbits=2`) are grouped into 16-entry nibble
//! tables so all widths share the exact same 4-bit scoring loop and 16-wide SIMD
//! `pshufb`/`vqtbl1q_s8` kernel.

use super::int8_simd;
use anyhow::{ensure, Result};

/// The stored bit order within each code is reversed relative to bucket IDs.
pub(crate) fn reverse_code(code: usize, nbits: u8) -> usize {
    ((code as u8).reverse_bits() >> (8 - nbits)) as usize
}

/// Decode packed residual bytes into bucket IDs in index dimension order.
pub fn decode_packed_bytes(packed: &[u8], nbits: u8) -> Result<Vec<u8>> {
    ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
    let values_per_byte = 8 / nbits as usize;
    let mut decoded = Vec::with_capacity(
        packed
            .len()
            .checked_mul(values_per_byte)
            .ok_or_else(|| anyhow::anyhow!("Decoded size overflow"))?,
    );
    let mask = (1 << nbits) - 1;
    for &byte in packed {
        for i in (0..values_per_byte).rev() {
            let code = (byte >> (i * nbits as usize)) & mask;
            decoded.push(reverse_code(code as usize, nbits) as u8);
        }
    }
    Ok(decoded)
}

/// Convert a dimension-major bucket LUT to the index's raw code order.
pub(crate) fn reverse_lut_codes(lut: &mut [f32], nbits: u8) {
    let buckets = 1 << nbits;
    for row in lut.chunks_exact_mut(buckets) {
        for code in 0..buckets {
            let reversed = reverse_code(code, nbits);
            if code < reversed {
                row.swap(code, reversed);
            }
        }
    }
}

/// Prepare one query token for exact FP32 residual scoring (always nibble-grouped).
pub struct PackedResidualScorer {
    packed_dim: usize,
    lut: Vec<f32>,
}

impl PackedResidualScorer {
    pub fn new(query: &[f32], bucket_weights: &[f32], nbits: u8) -> Result<Self> {
        let packed_dim = validate_dimensions(query, bucket_weights, nbits)?;
        let mut raw_lut = bucket_scores(query, bucket_weights);
        reverse_lut_codes(&mut raw_lut, nbits);
        let lut = if nbits < 4 {
            build_f32_nibble_lut(&raw_lut, query.len(), nbits)
        } else {
            raw_lut
        };
        Ok(Self { packed_dim, lut })
    }

    pub fn score(&self, packed: &[u8], centroid_score: f32) -> Result<f32> {
        ensure!(
            packed.len() == self.packed_dim,
            "Invalid packed residual row width"
        );
        Ok(centroid_score + score_4bit(packed, &self.lut))
    }

    /// The nibble-major FP32 LUT (`2 * packed_dim * 16`), indexed by raw stored nibbles.
    pub fn lut(&self) -> &[f32] {
        &self.lut
    }
}

fn validate_dimensions(query: &[f32], weights: &[f32], nbits: u8) -> Result<usize> {
    ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
    let values_per_byte = 8 / nbits as usize;
    ensure!(
        !query.is_empty() && query.len() % values_per_byte == 0,
        "Invalid packed embedding dimension"
    );
    ensure!(weights.len() == 1 << nbits, "Invalid bucket weight count");
    Ok(query.len() / values_per_byte)
}

fn bucket_scores(query: &[f32], weights: &[f32]) -> Vec<f32> {
    query
        .iter()
        .flat_map(|&q| weights.iter().map(move |&w| q * w))
        .collect()
}

/// Group an already raw-code-ordered FP32 LUT (`dim * (1 << nbits)`) into
/// 16-entry nibble tables (`2 * packed_dim * 16`) for 1-bit (4 dims/nibble)
/// or 2-bit (2 dims/nibble).
pub(crate) fn build_f32_nibble_lut(raw_lut: &[f32], dim: usize, nbits: u8) -> Vec<f32> {
    match nbits {
        2 => {
            let nibbles = dim / 2;
            let mut out = vec![0.0f32; nibbles * 16];
            for g in 0..nibbles {
                let l0 = &raw_lut[2 * g * 4..(2 * g + 1) * 4];
                let l1 = &raw_lut[(2 * g + 1) * 4..(2 * g + 2) * 4];
                let dst = &mut out[g * 16..(g + 1) * 16];
                for c0 in 0..4 {
                    let v0 = l0[c0];
                    let base = c0 << 2;
                    for c1 in 0..4 {
                        dst[base | c1] = v0 + l1[c1];
                    }
                }
            }
            out
        },
        1 => {
            let nibbles = dim / 4;
            let mut out = vec![0.0f32; nibbles * 16];
            for g in 0..nibbles {
                let l0 = &raw_lut[4 * g * 2..(4 * g + 1) * 2];
                let l1 = &raw_lut[(4 * g + 1) * 2..(4 * g + 2) * 2];
                let l2 = &raw_lut[(4 * g + 2) * 2..(4 * g + 3) * 2];
                let l3 = &raw_lut[(4 * g + 3) * 2..(4 * g + 4) * 2];
                let dst = &mut out[g * 16..(g + 1) * 16];
                for b0 in 0..2 {
                    for b1 in 0..2 {
                        let s01 = l0[b0] + l1[b1];
                        for b2 in 0..2 {
                            let s012 = s01 + l2[b2];
                            let base = (b0 << 3) | (b1 << 2) | (b2 << 1);
                            dst[base] = s012 + l3[0];
                            dst[base | 1] = s012 + l3[1];
                        }
                    }
                }
            }
            out
        },
        _ => raw_lut.to_vec(),
    }
}

/// Prepare per-token int8 quantization for native slice scoring. All widths
/// (`nbits={1,2,4}`) use 16-entry nibble LUTs and share `score_batch_4bit`.
pub struct QuantizedResidualScorer {
    packed_dim: usize,
    lut: Vec<i8>,
    scale: f32,
}

impl QuantizedResidualScorer {
    pub fn new(query: &[f32], weights: &[f32], nbits: u8) -> Result<Self> {
        let packed_dim = validate_dimensions(query, weights, nbits)?;
        ensure!(
            query.len() <= i32::MAX as usize / 127,
            "Int8 accumulator overflow"
        );
        let (lut, scale) = if nbits < 4 {
            let mut raw = bucket_scores(query, weights);
            reverse_lut_codes(&mut raw, nbits);
            let nib = build_f32_nibble_lut(&raw, query.len(), nbits);
            int8_simd::build_int8_nibble_lut(&nib)
        } else {
            let (lut, scales) =
                int8_simd::build_int8_lut(&bucket_scores(query, weights), 1, query.len(), 16, 4);
            (lut, scales[0])
        };
        Ok(Self {
            packed_dim,
            lut,
            scale,
        })
    }

    pub fn score(&self, packed: &[u8], centroid_score: f32) -> Result<f32> {
        ensure!(
            packed.len() == self.packed_dim,
            "Invalid packed residual row width"
        );
        let sum = int8_simd::score_one(packed, &self.lut);
        Ok(centroid_score + sum as f32 * self.scale)
    }

    pub fn score_rows(&self, packed: &[u8], centroid_score: f32) -> Result<Vec<f32>> {
        ensure!(
            packed.len() % self.packed_dim == 0,
            "Invalid packed residual batch width"
        );
        let sums = int8_simd::score_batch_4bit(
            packed,
            packed.len() / self.packed_dim,
            self.packed_dim,
            &self.lut,
        );
        Ok(sums
            .into_iter()
            .map(|sum| centroid_score + sum as f32 * self.scale)
            .collect())
    }
}

pub(crate) fn score_4bit(residual: &[u8], lut: &[f32]) -> f32 {
    let mut score = 0.0;
    for (i, &packed) in residual.iter().enumerate() {
        let offset = i * 32;
        score += lut[offset + (packed >> 4) as usize] + lut[offset + 16 + (packed & 15) as usize];
    }
    score
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantized_native_batches_match_scalar() -> Result<()> {
        for dim in [16, 96, 128, 264] {
            for nbits in [1, 2, 4] {
                let query: Vec<f32> = (0..dim).map(|d| (d as f32 * 0.125).sin()).collect();
                for weight_scale in [0.0, 0.125] {
                    let weights: Vec<f32> = (0..1 << nbits)
                        .map(|b| (b as f32 - 3.0) * weight_scale)
                        .collect();
                    let scorer = QuantizedResidualScorer::new(&query, &weights, nbits)?;
                    let packed: Vec<u8> = (0..scorer.packed_dim * 35)
                        .map(|i| (i * 13 + i / 7) as u8)
                        .collect();
                    let expected: Vec<f32> = packed
                        .chunks_exact(scorer.packed_dim)
                        .map(|row| scorer.score(row, -0.5).unwrap())
                        .collect();
                    assert_eq!(scorer.score_rows(&packed, -0.5)?, expected);
                    assert!(scorer.score_rows(&packed[1..], 0.0).is_err());
                    assert!(scorer.score(&[], 0.0).is_err());
                    assert!(scorer.score_rows(&[], 0.0)?.is_empty());
                }
            }
        }
        Ok(())
    }

    #[test]
    fn packed_scores_match_explicit_bit_decode() -> Result<()> {
        for dim in [128, 96, 16] {
            let query: Vec<f32> = (0..dim).map(|d| (d as f32 * 0.125).sin()).collect();
            for nbits in [1, 2, 4] {
                let weights: Vec<f32> = (0..1 << nbits).map(|b| b as f32 * 0.0625 - 0.5).collect();
                let scorer = PackedResidualScorer::new(&query, &weights, nbits)?;
                let values_per_byte = 8 / nbits as usize;
                for byte in 0..=255u8 {
                    let packed: Vec<u8> = (0..dim / values_per_byte)
                        .map(|i| byte.wrapping_add(i as u8))
                        .collect();
                    let reference: f32 = query
                        .iter()
                        .enumerate()
                        .map(|(d, &q)| {
                            let byte = packed[d / values_per_byte];
                            let bit_start = 8 - (d % values_per_byte + 1) * nbits as usize;
                            let code = (0..nbits as usize)
                                .map(|bit| {
                                    ((byte >> (bit_start + nbits as usize - bit - 1)) & 1) as usize
                                        * (1 << bit)
                                })
                                .sum::<usize>();
                            q * weights[code]
                        })
                        .sum();
                    assert!((scorer.score(&packed, 0.25)? - (reference + 0.25)).abs() < 1e-5);
                }
                assert!(scorer.score(&[], 0.0).is_err());
            }
        }
        assert!(PackedResidualScorer::new(&[1.0; 128], &[0.0; 4], 4).is_err());
        Ok(())
    }
}
