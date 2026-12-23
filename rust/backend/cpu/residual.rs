//! Scalar scoring directly from the index's packed residual bytes.

use super::int8_simd;
use anyhow::{ensure, Result};

/// The stored bit order within each code is reversed relative to bucket IDs.
pub(crate) fn reverse_code(code: usize, nbits: u8) -> usize {
    ((code as u8).reverse_bits() >> (8 - nbits)) as usize
}

/// Decode packed residual bytes into bucket IDs in index dimension order.
pub fn decode_packed_bytes(packed: &[u8], nbits: u8) -> Result<Vec<u8>> {
    ensure!(matches!(nbits, 2 | 4), "nbits must be 2 or 4");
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
/// The caller has validated nbits and the LUT shape.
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

/// Prepare one query token for exact FP32 residual scoring.
pub struct PackedResidualScorer {
    nbits: u8,
    packed_dim: usize,
    lut: Vec<f32>,
}

impl PackedResidualScorer {
    pub fn new(query: &[f32], bucket_weights: &[f32], nbits: u8) -> Result<Self> {
        let packed_dim = validate_dimensions(query, bucket_weights, nbits)?;
        let mut lut = bucket_scores(query, bucket_weights);
        reverse_lut_codes(&mut lut, nbits);
        Ok(Self {
            nbits,
            packed_dim,
            lut,
        })
    }

    pub fn score(&self, packed: &[u8], centroid_score: f32) -> Result<f32> {
        ensure!(
            packed.len() == self.packed_dim,
            "Invalid packed residual row width"
        );
        let residual_score = match self.nbits {
            2 => score_2bit(packed, &self.lut),
            4 => score_4bit(packed, &self.lut),
            _ => unreachable!("Validated quantization width"),
        };
        Ok(centroid_score + residual_score)
    }

    /// The dimension-major FP32 LUT, indexed by raw codes from the packed index.
    pub fn lut(&self) -> &[f32] {
        &self.lut
    }
}

fn validate_dimensions(query: &[f32], weights: &[f32], nbits: u8) -> Result<usize> {
    ensure!(matches!(nbits, 2 | 4), "nbits must be 2 or 4");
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

/// Prepare the legacy per-token int8 quantization for native slice scoring.
/// Four-bit batches use SIMD when available, with identical integer sums on
/// the scalar fallback. The residual sum is restored to FP32 before adding
/// the centroid score.
pub struct QuantizedResidualScorer {
    nbits: u8,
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
        let (lut, scales) = int8_simd::build_int8_lut(
            &bucket_scores(query, weights),
            1,
            query.len(),
            weights.len(),
            nbits,
        );
        Ok(Self {
            nbits,
            packed_dim,
            lut,
            scale: scales[0],
        })
    }

    pub fn score(&self, packed: &[u8], centroid_score: f32) -> Result<f32> {
        ensure!(
            packed.len() == self.packed_dim,
            "Invalid packed residual row width"
        );
        let sum = match self.nbits {
            2 => int8_simd::score_2bit(packed, &self.lut),
            4 => int8_simd::score_one(packed, &self.lut),
            _ => unreachable!("Validated quantization width"),
        };
        Ok(centroid_score + sum as f32 * self.scale)
    }

    pub fn score_rows(&self, packed: &[u8], centroid_score: f32) -> Result<Vec<f32>> {
        ensure!(
            packed.len() % self.packed_dim == 0,
            "Invalid packed residual batch width"
        );
        if self.nbits == 4 {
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
        } else {
            packed
                .chunks_exact(self.packed_dim)
                .map(|row| self.score(row, centroid_score))
                .collect()
        }
    }
}

// Keep the legacy FP32 accumulation order (one sum per packed byte).
pub(crate) fn score_2bit(residual: &[u8], lut: &[f32]) -> f32 {
    let mut score = 0.0;
    for (i, &packed) in residual.iter().enumerate() {
        let offset = i * 16;
        score += lut[offset + (packed >> 6) as usize]
            + lut[offset + 4 + ((packed >> 4) & 3) as usize]
            + lut[offset + 8 + ((packed >> 2) & 3) as usize]
            + lut[offset + 12 + (packed & 3) as usize];
    }
    score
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
    use crate::storage::npy::{Dtype, NpyHeader};
    use std::{fs::File, path::Path};

    #[test]
    fn quantized_native_batches_match_scalar() -> Result<()> {
        for dim in [12, 96, 128, 260] {
            for nbits in [2, 4] {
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
    fn scores_match_captured_legacy_cuda_inputs() -> Result<()> {
        fn read(path: &Path) -> Result<(NpyHeader, Vec<u8>)> {
            let mut file = File::open(path)?;
            let header = NpyHeader::read(&mut file)?;
            let bytes = header.read_rows(&mut file, 0, header.shape[0])?;
            Ok((header, bytes))
        }
        fn floats(path: &Path) -> Result<Vec<f32>> {
            let (header, bytes) = read(path)?;
            assert_eq!(header.dtype, Dtype::F32);
            Ok(bytes
                .chunks_exact(4)
                .map(|row| f32::from_ne_bytes(row.try_into().unwrap()))
                .collect())
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/cuda_migration");
        for dataset in ["quora", "lotte_lifestyle_dev_search"] {
            let fixture = root.join(dataset);
            let query = floats(&fixture.join("query.npy"))?;
            let weights = floats(&fixture.join("weights.npy"))?;
            let centroid_score = floats(&fixture.join("centroid_score.npy"))?[0];
            let expected = floats(&fixture.join("scores.npy"))?;
            let (header, packed) = read(&fixture.join("packed.npy"))?;
            assert_eq!(header.dtype, Dtype::U8);
            assert_eq!(
                header.shape,
                [expected.len() as i64, (query.len() / 2) as i64]
            );
            let scorer = PackedResidualScorer::new(&query, &weights, 4)?;
            for (row, expected) in packed.chunks_exact(query.len() / 2).zip(expected) {
                assert!((scorer.score(row, centroid_score)? - expected).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    fn packed_scores_match_explicit_bit_decode() -> Result<()> {
        for dim in [128, 96, 12] {
            let query: Vec<f32> = (0..dim).map(|d| (d as f32 * 0.125).sin()).collect();
            for nbits in [2, 4] {
                let weights: Vec<f32> = (0..1 << nbits).map(|b| b as f32 * 0.0625 - 0.5).collect();
                let scorer = PackedResidualScorer::new(&query, &weights, nbits)?;
                let values_per_byte = 8 / nbits as usize;
                // Cover every possible stored byte, including asymmetric codes.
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
