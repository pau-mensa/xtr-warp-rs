//! Scalar scoring directly from the index's packed residual bytes.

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
        ensure!(matches!(nbits, 2 | 4), "nbits must be 2 or 4");
        let values_per_byte = 8 / nbits as usize;
        ensure!(
            !query.is_empty() && query.len() % values_per_byte == 0,
            "Invalid packed embedding dimension"
        );
        ensure!(
            bucket_weights.len() == 1 << nbits,
            "Invalid bucket weight count"
        );
        let mut lut: Vec<f32> = query
            .iter()
            .flat_map(|&q| bucket_weights.iter().map(move |&w| q * w))
            .collect();
        reverse_lut_codes(&mut lut, nbits);
        Ok(Self {
            nbits,
            packed_dim: query.len() / values_per_byte,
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
