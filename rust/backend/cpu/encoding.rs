//! Reference encoder for quantized residuals stored in index posting rows.

use super::residual::reverse_code;
use anyhow::{ensure, Context, Result};
use half::f16;

pub fn packed_width(dim: usize, nbits: u8) -> Result<usize> {
    ensure!(matches!(nbits, 2 | 4), "nbits must be 2 or 4");
    // Encoding has historically required eight coordinates per group, even
    // though the reader can decode any whole number of packed bytes.
    ensure!(
        dim > 0 && dim % 8 == 0,
        "Encoder dimension must be a positive multiple of eight"
    );
    Ok(dim / 8 * usize::from(nbits))
}

pub(crate) fn validate_cutoffs(cutoffs: &[f32], nbits: u8) -> Result<()> {
    ensure!(
        matches!(nbits, 2 | 4)
            && cutoffs.len() == (1 << nbits) - 1
            && cutoffs.windows(2).all(|pair| pair[0] <= pair[1]),
        "Invalid or unsorted encoder bucket boundaries"
    );
    Ok(())
}

pub(crate) fn half_residual(embedding: f16, centroid: f16) -> f32 {
    f16::from_f32(embedding.to_f32() - centroid.to_f32()).to_f32()
}

/// A frozen codebook and its FP32 quantization boundaries. Assignments are
/// supplied separately so this can serve as the reference for device kernels.
pub struct ResidualEncoder {
    dim: usize,
    nbits: u8,
    packed_dim: usize,
    centroids: Vec<f16>,
    cutoffs: Vec<f32>,
}

pub struct EncodedResiduals {
    pub packed: Vec<u8>,
    pub norms: Option<Vec<f32>>,
}

impl ResidualEncoder {
    pub fn new(dim: usize, nbits: u8, centroids: Vec<f16>, cutoffs: Vec<f32>) -> Result<Self> {
        let packed_dim = packed_width(dim, nbits)?;
        ensure!(
            !centroids.is_empty() && centroids.len() % dim == 0,
            "Invalid encoder centroid layout"
        );
        validate_cutoffs(&cutoffs, nbits)?;
        Ok(Self {
            dim,
            nbits,
            packed_dim,
            centroids,
            cutoffs,
        })
    }

    pub fn encode(
        &self,
        embeddings: &[f16],
        codes: &[i64],
        collect_norms: bool,
    ) -> Result<EncodedResiduals> {
        ensure!(
            codes.len().checked_mul(self.dim) == Some(embeddings.len()),
            "Embeddings and assignments do not match encoder dimension"
        );
        let packed_len = codes
            .len()
            .checked_mul(self.packed_dim)
            .context("Packed row count overflow")?;
        let mut packed = vec![0; packed_len];
        let mut norms = collect_norms.then(|| Vec::with_capacity(codes.len()));
        let centroids = self.centroids.len() / self.dim;
        for ((embedding, packed), &code) in embeddings
            .chunks_exact(self.dim)
            .zip(packed.chunks_exact_mut(self.packed_dim))
            .zip(codes)
        {
            let code = usize::try_from(code).context("Negative centroid assignment")?;
            ensure!(code < centroids, "Centroid assignment out of range");
            let centroid = &self.centroids[code * self.dim..(code + 1) * self.dim];
            if let Some(norms) = &mut norms {
                norms.push(self.encode_row::<true>(embedding, centroid, packed).sqrt());
            } else {
                self.encode_row::<false>(embedding, centroid, packed);
            }
        }
        Ok(EncodedResiduals { packed, norms })
    }

    fn encode_row<const WITH_NORM: bool>(
        &self,
        embedding: &[f16],
        centroid: &[f16],
        packed: &mut [u8],
    ) -> f32 {
        let values = 8 / usize::from(self.nbits);
        let mut sum = 0.0;
        for ((embs, cents), out) in embedding
            .chunks_exact(values)
            .zip(centroid.chunks_exact(values))
            .zip(packed)
        {
            let mut byte = 0u8;
            for (&emb, &cent) in embs.iter().zip(cents) {
                let residual = half_residual(emb, cent);
                let bucket = if residual.is_nan() {
                    self.cutoffs.len()
                } else {
                    self.cutoffs.partition_point(|&cutoff| cutoff < residual)
                };
                byte = (byte << self.nbits) | reverse_code(bucket, self.nbits) as u8;
                if WITH_NORM {
                    sum += residual * residual;
                }
            }
            *out = byte;
        }
        sum
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::cpu::residual::decode_packed_bytes;
    use serde::Deserialize;

    #[test]
    fn encodes_frozen_reference_rows_with_half_rounding_and_repeated_boundaries() -> Result<()> {
        #[derive(Deserialize)]
        struct Variant {
            nbits: u8,
            cutoffs: Vec<f32>,
            packed: Vec<u8>,
        }
        #[derive(Deserialize)]
        struct Fixture {
            dim: usize,
            centroid_bits: Vec<u16>,
            embedding_bits: Vec<u16>,
            codes: Vec<i64>,
            norms: Vec<f32>,
            variants: Vec<Variant>,
        }

        let fixture: Fixture = serde_json::from_str(include_str!(
            "../../../benchmark/baselines/cuda-migration/residual-encoding/frozen-assigned-rows.json"
        ))?;
        let centroids: Vec<_> = fixture
            .centroid_bits
            .into_iter()
            .map(f16::from_bits)
            .collect();
        let embeddings: Vec<_> = fixture
            .embedding_bits
            .into_iter()
            .map(f16::from_bits)
            .collect();
        for variant in fixture.variants {
            let encoder = ResidualEncoder::new(
                fixture.dim,
                variant.nbits,
                centroids.clone(),
                variant.cutoffs,
            )?;
            let encoded = encoder.encode(&embeddings, &fixture.codes, true)?;
            assert_eq!(encoded.packed, variant.packed);
            for (norm, expected) in encoded.norms.unwrap().iter().zip(&fixture.norms) {
                assert!((norm - expected).abs() <= 2.0 * f32::EPSILON * expected);
            }
            let encoded = encoder.encode(&embeddings, &fixture.codes, false)?;
            assert_eq!(encoded.packed, variant.packed);
            assert!(encoded.norms.is_none());
        }
        Ok(())
    }

    #[test]
    fn round_trips_every_byte_in_both_widths() -> Result<()> {
        let bytes: Vec<_> = (0..=255).collect();
        for nbits in [2, 4] {
            let buckets = decode_packed_bytes(&bytes, nbits)?;
            let embeddings: Vec<_> = buckets
                .into_iter()
                .map(|bucket| f16::from_f32(f32::from(bucket)))
                .collect();
            let cutoffs = (1..1 << nbits).map(|bucket| bucket as f32 - 0.5).collect();
            let encoder = ResidualEncoder::new(8, nbits, vec![f16::ZERO; 8], cutoffs)?;
            let codes = vec![0; embeddings.len() / 8];
            assert_eq!(encoder.encode(&embeddings, &codes, false)?.packed, bytes);
            assert!(encoder.encode(&[], &[], false)?.packed.is_empty());
            assert!(encoder.encode(&embeddings[..8], &[-1], false).is_err());
            assert!(encoder.encode(&embeddings[..8], &[1], false).is_err());
        }
        assert!(packed_width(0, 2).is_err());
        assert!(packed_width(4, 2).is_err());
        assert!(packed_width(4, 4).is_err());
        assert!(packed_width(8, 3).is_err());
        Ok(())
    }
}
