//! Reference encoder for quantized residuals stored in index posting rows.

use super::residual::reverse_code;
use crate::storage::{
    cap_codec::{HouseholderTransform, CAP_TAN_MIN_NORM},
    metadata::CapCodecConfig,
};
use anyhow::{ensure, Context, Result};
use half::f16;
use rayon::prelude::*;

pub fn packed_width(dim: usize, nbits: u8) -> Result<usize> {
    ensure!(matches!(nbits, 1 | 2 | 4), "nbits must be 1, 2, or 4");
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
        matches!(nbits, 1 | 2 | 4)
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
    inv_dim_scales: Option<Vec<f32>>,
}

pub struct EncodedResiduals {
    pub packed: Vec<u8>,
    pub norms: Option<Vec<f32>>,
    /// Per-token `[alpha_u8, s_u8]` pairs (`2 * num_rows` bytes) when `CapCodec` is active.
    pub cap_scales: Option<Vec<u8>>,
}

impl ResidualEncoder {
    pub fn new(dim: usize, nbits: u8, centroids: Vec<f16>, cutoffs: Vec<f32>) -> Result<Self> {
        Self::with_dim_scales(dim, nbits, centroids, cutoffs, None)
    }

    pub fn with_dim_scales(
        dim: usize,
        nbits: u8,
        centroids: Vec<f16>,
        cutoffs: Vec<f32>,
        dim_scales: Option<Vec<f32>>,
    ) -> Result<Self> {
        let packed_dim = packed_width(dim, nbits)?;
        ensure!(
            !centroids.is_empty() && centroids.len() % dim == 0,
            "Invalid encoder centroid layout"
        );
        validate_cutoffs(&cutoffs, nbits)?;
        let inv_dim_scales = match dim_scales {
            Some(scales) => {
                ensure!(
                    scales.len() == dim && scales.iter().all(|&s| s.is_finite() && s > 0.0),
                    "Invalid residual_dim_scales layout"
                );
                Some(scales.into_iter().map(|s| 1.0 / s).collect())
            },
            None => None,
        };
        Ok(Self {
            dim,
            nbits,
            packed_dim,
            centroids,
            cutoffs,
            inv_dim_scales,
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
        Ok(EncodedResiduals {
            packed,
            norms,
            cap_scales: None,
        })
    }

    fn encode_row<const WITH_NORM: bool>(
        &self,
        embedding: &[f16],
        centroid: &[f16],
        packed: &mut [u8],
    ) -> f32 {
        let values = 8 / usize::from(self.nbits);
        let inv_scales = self.inv_dim_scales.as_deref();
        let mut sum = 0.0;
        for (byte_idx, ((embs, cents), out)) in embedding
            .chunks_exact(values)
            .zip(centroid.chunks_exact(values))
            .zip(packed)
            .enumerate()
        {
            let mut byte = 0u8;
            let base_d = byte_idx * values;
            for (local, (&emb, &cent)) in embs.iter().zip(cents).enumerate() {
                let residual = half_residual(emb, cent);
                let scaled = match inv_scales {
                    Some(inv) => residual * inv[base_d + local],
                    None => residual,
                };
                let bucket = if scaled.is_nan() {
                    self.cutoffs.len()
                } else {
                    self.cutoffs.partition_point(|&cutoff| cutoff < scaled)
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

/// Spherical-Cap residual encoder (`CapCodec`): Householder pole alignment,
/// signed `alpha_u8`, `(D-1)`-dim tangent residual quantization, and exact
/// unit-norm tangent rescaling `s_u8`.
pub struct CapResidualEncoder {
    dim: usize,
    nbits: u8,
    packed_dim: usize,
    centroids_tilde: Vec<f32>,
    cutoffs: Vec<f32>,
    weights: Vec<f32>,
    dim_scales: Option<Vec<f32>>,
    inv_dim_scales: Option<Vec<f32>>,
    householder: HouseholderTransform,
    config: CapCodecConfig,
}

impl CapResidualEncoder {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        dim: usize,
        nbits: u8,
        centroids: &[f16],
        cutoffs: Vec<f32>,
        weights: Vec<f32>,
        dim_scales: Option<Vec<f32>>,
        pole_u1: &[f32],
        config: CapCodecConfig,
    ) -> Result<Self> {
        let packed_dim = packed_width(dim, nbits)?;
        ensure!(
            !centroids.is_empty() && centroids.len() % dim == 0,
            "Invalid CapCodec centroid layout"
        );
        ensure!(pole_u1.len() == dim, "Pole dimension mismatch");
        validate_cutoffs(&cutoffs, nbits)?;
        ensure!(weights.len() == 1 << nbits, "Invalid CapCodec weight count");
        let inv_dim_scales = match &dim_scales {
            Some(scales) => {
                ensure!(
                    scales.len() == dim && scales.iter().all(|&s| s.is_finite() && s > 0.0),
                    "Invalid residual_dim_scales layout"
                );
                Some(scales.iter().map(|&s| 1.0 / s).collect())
            },
            None => None,
        };
        let householder = HouseholderTransform::from_pole(pole_u1);
        let mut centroids_tilde = vec![0.0f32; centroids.len()];
        for (src, dst) in centroids
            .chunks_exact(dim)
            .zip(centroids_tilde.chunks_exact_mut(dim))
        {
            householder.apply_f16_to_f32(src, dst);
        }
        Ok(Self {
            dim,
            nbits,
            packed_dim,
            centroids_tilde,
            cutoffs,
            weights,
            dim_scales,
            inv_dim_scales,
            householder,
            config,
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
        let rows = codes.len();
        let packed_len = rows
            .checked_mul(self.packed_dim)
            .context("Packed row count overflow")?;
        let mut packed = vec![0u8; packed_len];
        let mut cap_scales = vec![0u8; rows.checked_mul(2).context("Cap scales size overflow")?];
        let mut norms = collect_norms.then(|| vec![0.0f32; rows]);
        let num_centroids = self.centroids_tilde.len() / self.dim;
        for &code in codes {
            let code = usize::try_from(code).context("Negative centroid assignment")?;
            ensure!(code < num_centroids, "Centroid assignment out of range");
        }
        let dim = self.dim;
        let packed_dim = self.packed_dim;
        let values_per_byte = 8 / usize::from(self.nbits);
        let dim_scales = self.dim_scales.as_deref();
        let inv_dim_scales = self.inv_dim_scales.as_deref();

        let encode_chunk = |chunk_emb: &[f16],
                            chunk_codes: &[i64],
                            chunk_packed: &mut [u8],
                            chunk_cap: &mut [u8],
                            mut chunk_norms: Option<&mut [f32]>| {
            let mut v_tilde = vec![0.0f32; dim];
            for (row_idx, (((embedding, out_packed), out_scale), &code)) in chunk_emb
                .chunks_exact(dim)
                .zip(chunk_packed.chunks_exact_mut(packed_dim))
                .zip(chunk_cap.chunks_exact_mut(2))
                .zip(chunk_codes)
                .enumerate()
            {
                let code = code as usize;
                let c_tilde = &self.centroids_tilde[code * dim..(code + 1) * dim];
                self.householder.apply_f16_to_f32(embedding, &mut v_tilde);

                let alpha = v_tilde[0];
                let alpha_u8 = self.config.quantize_alpha(alpha);
                let alpha_hat = self.config.dequantize_alpha(alpha_u8);
                let r_j = (1.0 - alpha_hat * alpha_hat).max(0.0).sqrt();

                let mut tan_norm_sq = 0.0f32;
                let mut full_res_sq = if collect_norms {
                    let d0 = v_tilde[0] - c_tilde[0];
                    d0 * d0
                } else {
                    0.0
                };

                for (byte_idx, byte_out) in out_packed.iter_mut().enumerate() {
                    let base_d = byte_idx * values_per_byte;
                    let mut byte = 0u8;
                    for local in 0..values_per_byte {
                        let d = base_d + local;
                        if d == 0 {
                            byte <<= self.nbits;
                            continue;
                        }
                        let res = v_tilde[d] - c_tilde[d];
                        if collect_norms {
                            full_res_sq += res * res;
                        }
                        let norm_res = match inv_dim_scales {
                            Some(inv) => res * inv[d],
                            None => res,
                        };
                        let bucket = if norm_res.is_nan() {
                            self.cutoffs.len()
                        } else {
                            self.cutoffs.partition_point(|&cut| cut < norm_res)
                        };
                        byte = (byte << self.nbits) | reverse_code(bucket, self.nbits) as u8;
                        let w = match dim_scales {
                            Some(sc) => sc[d] * self.weights[bucket],
                            None => self.weights[bucket],
                        };
                        let v_hat = c_tilde[d] + w;
                        tan_norm_sq += v_hat * v_hat;
                    }
                    *byte_out = byte;
                }
                let tan_norm = tan_norm_sq.sqrt();
                let s_j = if tan_norm >= CAP_TAN_MIN_NORM && tan_norm.is_finite() {
                    r_j / tan_norm
                } else {
                    0.0
                };
                out_scale[0] = alpha_u8;
                out_scale[1] = self.config.quantize_scale(s_j);
                if let Some(norms_slice) = chunk_norms.as_deref_mut() {
                    norms_slice[row_idx] = full_res_sq.sqrt();
                }
            }
        };

        const PAR_CHUNK: usize = 2048;
        if rows >= PAR_CHUNK {
            if let Some(norms_vec) = norms.as_mut() {
                embeddings
                    .par_chunks(PAR_CHUNK * dim)
                    .zip(codes.par_chunks(PAR_CHUNK))
                    .zip(packed.par_chunks_mut(PAR_CHUNK * packed_dim))
                    .zip(cap_scales.par_chunks_mut(PAR_CHUNK * 2))
                    .zip(norms_vec.par_chunks_mut(PAR_CHUNK))
                    .for_each(|((((e, c), p), s), n)| encode_chunk(e, c, p, s, Some(n)));
            } else {
                embeddings
                    .par_chunks(PAR_CHUNK * dim)
                    .zip(codes.par_chunks(PAR_CHUNK))
                    .zip(packed.par_chunks_mut(PAR_CHUNK * packed_dim))
                    .zip(cap_scales.par_chunks_mut(PAR_CHUNK * 2))
                    .for_each(|(((e, c), p), s)| encode_chunk(e, c, p, s, None));
            }
        } else {
            encode_chunk(
                embeddings,
                codes,
                &mut packed,
                &mut cap_scales,
                norms.as_deref_mut(),
            );
        }
        Ok(EncodedResiduals {
            packed,
            norms,
            cap_scales: Some(cap_scales),
        })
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
            "../../../tests/fixtures/residual-encoding.json"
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
    fn round_trips_every_byte_in_all_widths() -> Result<()> {
        let bytes: Vec<_> = (0..=255).collect();
        for nbits in [1, 2, 4] {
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
        assert!(packed_width(0, 1).is_err());
        assert!(packed_width(4, 1).is_err());
        assert!(packed_width(0, 2).is_err());
        assert!(packed_width(4, 2).is_err());
        assert!(packed_width(4, 4).is_err());
        assert!(packed_width(8, 3).is_err());
        Ok(())
    }
}
