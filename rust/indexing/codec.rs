//! Train residual parameters from a bounded held-out sample of the NPY source.

use super::{decode_half_values, BuildDevice};
use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    codec_stats::{conditional_bucket_means, nearest_rank_75, residual_buckets, BucketParameters},
    encoding::{half_residual, packed_width},
};
use crate::storage::{
    cap_codec::{
        auto_range_quantiles, dequantize_u8, quantize_u8, range_step, uses_cap_codec,
        HouseholderTransform, CAP_TAN_MIN_NORM,
    },
    embedding_source::NpyEmbeddingSource,
    metadata::{CapCodecConfig, IndexMetadata, LIBRARY_VERSION},
    npy::{read_floats, write_header, Dtype, NpyHeader},
    pole::{pole_from_sum, write_pole, POLE_FILE},
};
use anyhow::{ensure, Context, Result};
use half::f16;
use rand::{rngs::StdRng, RngCore, SeedableRng};
use serde::{Deserialize, Serialize};
use std::collections::BinaryHeap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct CodecTrainingOptions {
    pub nbits: u8,
    pub codec_sample_max_tokens: usize,
    pub seed: Option<u64>,
}

impl Default for CodecTrainingOptions {
    fn default() -> Self {
        Self {
            nbits: 4,
            codec_sample_max_tokens: 1_000_000,
            seed: None,
        }
    }
}

pub(super) fn train(
    source: &NpyEmbeddingSource,
    centroids_path: &Path,
    snapshot: &Path,
    options: CodecTrainingOptions,
    device: BuildDevice,
    need_pole: bool,
) -> Result<IndexMetadata> {
    let header = NpyHeader::open(centroids_path)?;
    let [count, width] = header.shape[..] else {
        anyhow::bail!("Expected a centroid matrix");
    };
    ensure!(
        count > 0 && width == source.dim(),
        "Centroid dimension does not match the embedding source"
    );
    fit(
        source,
        read_floats(centroids_path, &[count, width])?,
        false,
        None,
        None,
        snapshot,
        options,
        device,
        need_pole,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fit(
    source: &NpyEmbeddingSource,
    centroids: Vec<f32>,
    angular_kmeans: bool,
    pole_u1: Option<&[f32]>,
    doc_mean_norm: Option<f32>,
    snapshot: &Path,
    options: CodecTrainingOptions,
    device: BuildDevice,
    need_pole: bool,
) -> Result<IndexMetadata> {
    let dim = usize::try_from(source.dim())?;
    packed_width(dim, options.nbits)?;
    let centroids: Vec<_> = centroids.into_iter().map(f16::from_f32).collect();
    ensure!(
        !centroids.is_empty() && centroids.len() % dim == 0,
        "Invalid centroid layout"
    );
    ensure!(
        centroids.iter().all(|value| value.is_finite()),
        "Centroids must be finite in FP16"
    );
    let count = centroids.len() / dim;
    let heldout = heldout_embeddings(source, options.codec_sample_max_tokens, options.seed)?;
    let use_cap = uses_cap_codec(options.nbits);
    let derived_pole;
    let (effective_pole, effective_mean_norm): (Option<&[f32]>, f32) =
        if let (Some(p), Some(mu)) = (pole_u1, doc_mean_norm) {
            (Some(p), mu)
        } else if use_cap || need_pole || doc_mean_norm.is_none() {
            let mut sum = vec![0.0f64; dim];
            let rows = heldout.len() / dim;
            for row in heldout.chunks_exact(dim) {
                for (acc, &v) in sum.iter_mut().zip(row) {
                    *acc += f64::from(v.to_f32());
                }
            }
            let (p, mu) = pole_from_sum(&sum, rows);
            derived_pole = p;
            let p_ref = pole_u1.unwrap_or(derived_pole.as_slice());
            if need_pole && !snapshot.join(POLE_FILE).try_exists()? {
                write_pole(snapshot, p_ref)?;
            }
            (Some(p_ref), doc_mean_norm.unwrap_or(mu))
        } else {
            (pole_u1, doc_mean_norm.unwrap_or(0.0))
        };

    let (buckets, average, threshold, cap_codec) = if use_cap {
        let pole = effective_pole.context("CapCodec requires a corpus pole")?;
        let codes = match device {
            BuildDevice::Cpu { num_threads } => {
                CpuCentroidAssigner::new(dim, &centroids, num_threads)?.assign(&heldout)?
            },
            #[cfg(feature = "cuda")]
            BuildDevice::Cuda { ordinal } => {
                crate::backend::cuda::CudaCentroidAssigner::new(ordinal, dim, &centroids)?
                    .assign(&heldout)?
            },
        };
        let (b, avg, thr, cap_cfg) =
            cap_statistics_with_codes(dim, &centroids, &heldout, &codes, pole, options.nbits)?;
        if !snapshot.join(POLE_FILE).try_exists()? {
            write_pole(snapshot, pole)?;
        }
        (b, avg, thr, Some(cap_cfg))
    } else {
        let (b, avg, thr) = match device {
            BuildDevice::Cpu { num_threads } => {
                cpu_statistics(dim, &centroids, &heldout, options.nbits, num_threads)?
            },
            #[cfg(feature = "cuda")]
            BuildDevice::Cuda { ordinal } => {
                crate::backend::cuda::codec::fit(ordinal, dim, &centroids, &heldout, options.nbits)?
            },
        };
        (b, avg, thr, None)
    };

    let mut file = BufWriter::new(File::create(snapshot.join("centroids.npy"))?);
    write_header(&mut file, Dtype::F16, &[count, dim])?;
    for value in centroids {
        file.write_all(&value.to_bits().to_le_bytes())?;
    }
    file.flush()?;
    write_f32(
        snapshot,
        "bucket_cutoffs.npy",
        &[buckets.cutoffs.len()],
        &buckets.cutoffs,
    )?;
    write_f32(
        snapshot,
        "bucket_weights.npy",
        &[buckets.weights.len()],
        &buckets.weights,
    )?;
    write_f32(snapshot, "avg_residual.npy", &[dim], &average)?;
    write_f32(snapshot, "cluster_threshold.npy", &[], &[threshold])?;
    Ok(IndexMetadata {
        version: Some(LIBRARY_VERSION.to_owned()),
        num_chunks: 0,
        nbits: options.nbits,
        num_partitions: i64::try_from(count)?,
        num_embeddings: 0,
        avg_doclen: 0.0,
        num_passages: 0,
        next_passage_id: 0,
        num_centroids: count,
        dim,
        created_at: String::new(),
        doc_mean_norm: effective_mean_norm,
        angular_kmeans,
        prune_beta: 0.0,
        cap_codec,
    })
}

fn cap_statistics_with_codes(
    dim: usize,
    centroids: &[f16],
    heldout: &[f16],
    codes: &[i64],
    pole_u1: &[f32],
    nbits: u8,
) -> Result<(BucketParameters, Vec<f32>, f32, CapCodecConfig)> {
    ensure!(dim >= 2, "CapCodec requires dim >= 2");
    let rows = codes.len();
    let householder = HouseholderTransform::from_pole(pole_u1);
    let mut centroids_tilde = vec![0.0f32; centroids.len()];
    for (src, dst) in centroids
        .chunks_exact(dim)
        .zip(centroids_tilde.chunks_exact_mut(dim))
    {
        householder.apply_f16_to_f32(src, dst);
    }

    let mut alphas = Vec::with_capacity(rows);
    let mut norms = Vec::with_capacity(rows);
    let mut absolute_sums = vec![0.0f64; dim];
    let mut tan_residuals = Vec::with_capacity(rows * (dim - 1));
    let mut v_tilde = vec![0.0f32; dim];

    for (embedding, &code) in heldout.chunks_exact(dim).zip(codes) {
        let start = usize::try_from(code)? * dim;
        let c_tilde = &centroids_tilde[start..start + dim];
        householder.apply_f16_to_f32(embedding, &mut v_tilde);
        let alpha = v_tilde[0];
        ensure!(alpha.is_finite(), "Held-out CapCodec alpha must be finite");
        alphas.push(alpha);

        let d0 = v_tilde[0] - c_tilde[0];
        let mut squared_norm = d0 * d0;
        absolute_sums[0] += f64::from(d0.abs());
        for d in 1..dim {
            let res = v_tilde[d] - c_tilde[d];
            ensure!(
                res.is_finite(),
                "Held-out CapCodec residuals must be finite"
            );
            tan_residuals.push(res);
            squared_norm += res * res;
            absolute_sums[d] += f64::from(res.abs());
        }
        norms.push(squared_norm.sqrt());
    }

    let inv_n = 1.0 / rows as f64;
    let (alpha_min, alpha_max) = auto_range_quantiles(&alphas, (-1.0, 1.0));
    let alpha_step = range_step(alpha_min, alpha_max);

    let mut fit_buf = tan_residuals.clone();
    let buckets = conditional_bucket_means(&mut fit_buf, nbits)?;
    drop(fit_buf);

    let mut s_values = Vec::with_capacity(rows);
    for ((&alpha, row_tan), &code) in alphas
        .iter()
        .zip(tan_residuals.chunks_exact(dim - 1))
        .zip(codes)
    {
        let start = usize::try_from(code)? * dim;
        let c_tilde = &centroids_tilde[start..start + dim];
        let alpha_hat = dequantize_u8(
            quantize_u8(alpha, alpha_min, alpha_step),
            alpha_min,
            alpha_step,
        );
        let r_j = (1.0 - alpha_hat * alpha_hat).max(0.0).sqrt();
        let mut tan_norm_sq = 0.0f32;
        for (idx, &res) in row_tan.iter().enumerate() {
            let d = idx + 1;
            let bucket = buckets.cutoffs.partition_point(|&c| c < res);
            let v_hat = c_tilde[d] + buckets.weights[bucket];
            tan_norm_sq += v_hat * v_hat;
        }
        let tan_norm = tan_norm_sq.sqrt();
        if tan_norm >= CAP_TAN_MIN_NORM && tan_norm.is_finite() {
            s_values.push(r_j / tan_norm);
        }
    }
    let (scale_min, scale_max) = auto_range_quantiles(&s_values, (0.0, 1.0));
    let average: Vec<_> = absolute_sums
        .into_iter()
        .map(|sum| (sum * inv_n) as f32)
        .collect();
    let threshold = nearest_rank_75(&mut norms)?;
    Ok((
        buckets,
        average,
        threshold,
        CapCodecConfig {
            alpha_min,
            alpha_max,
            scale_min,
            scale_max,
        },
    ))
}

fn cpu_statistics(
    dim: usize,
    centroids: &[f16],
    heldout: &[f16],
    nbits: u8,
    num_threads: usize,
) -> Result<(BucketParameters, Vec<f32>, f32)> {
    let codes = CpuCentroidAssigner::new(dim, centroids, num_threads)?.assign(heldout)?;
    let mut residuals = Vec::with_capacity(heldout.len());
    let mut norms = Vec::with_capacity(codes.len());
    let mut absolute_sums = vec![0.0f64; dim];
    for (embedding, &code) in heldout.chunks_exact(dim).zip(&codes) {
        let start = usize::try_from(code)? * dim;
        let mut squared_norm = 0.0;
        for ((&value, &center), sum) in embedding
            .iter()
            .zip(&centroids[start..start + dim])
            .zip(&mut absolute_sums)
        {
            let residual = half_residual(value, center);
            ensure!(residual.is_finite(), "Held-out residuals must be finite");
            residuals.push(residual);
            squared_norm += residual * residual;
            *sum += f64::from(residual.abs());
        }
        norms.push(squared_norm.sqrt());
    }
    let average: Vec<_> = absolute_sums
        .into_iter()
        .map(|sum| (sum / codes.len() as f64) as f32)
        .collect();
    let buckets = residual_buckets(&mut residuals, nbits)?;
    let threshold = nearest_rank_75(&mut norms)?;
    Ok((buckets, average, threshold))
}

fn heldout_embeddings(
    source: &NpyEmbeddingSource,
    budget: usize,
    seed: Option<u64>,
) -> Result<Vec<f16>> {
    ensure!(budget > 0, "codec_sample_max_tokens must be positive");
    let mut rng = StdRng::seed_from_u64(seed.unwrap_or_else(rand::random));
    let mut selected = BinaryHeap::new();
    let mut tokens = 0usize;
    source.visit_doc_lengths(|pid, len| {
        if len <= budget {
            let priority = rng.next_u64();
            if len > 0 {
                tokens = tokens
                    .checked_add(len)
                    .context("Codec sample size overflow")?;
                selected.push((priority, pid, len));
                while tokens > budget {
                    tokens -= selected.pop().unwrap().2;
                }
            }
        }
        Ok(())
    })?;
    ensure!(
        tokens > 0,
        "No nonempty document fits within codec_sample_max_tokens={budget}"
    );

    let heldout = (0.05 * tokens as f64).round().clamp(1.0, 50_000.0) as usize;
    let mut skip_rows = tokens - heldout;
    let mut selected = selected.into_vec();
    selected.sort_unstable_by_key(|&(_, pid, _)| pid);
    let capacity = heldout
        .checked_mul(usize::try_from(source.dim())?)
        .context("Held-out sample size overflow")?;
    ensure!(
        capacity <= (1 << 24),
        "Sample exceeds the FP32 quantile size limit"
    );
    let mut values = Vec::with_capacity(capacity);
    for (_, pid, len) in selected {
        let skipped = skip_rows.min(len);
        skip_rows -= skipped;
        if skipped == len {
            continue;
        }
        let mut blocks = source
            .chunk_ranges(1, pid)?
            .next()
            .context("Missing held-out document")??;
        let block = blocks.pop().context("Missing held-out rows")?;
        ensure!(
            blocks.is_empty() && block.doclens == [i64::try_from(len)?],
            "Held-out document length changed"
        );
        values.extend(decode_half_values(
            block.dtype(),
            &block.read_rows(skipped, len - skipped)?,
        ));
    }
    ensure!(values.len() == capacity, "Held-out sample length changed");
    Ok(values)
}

pub(super) fn write_f32(root: &Path, name: &str, shape: &[usize], values: &[f32]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(root.join(name))?);
    write_header(&mut writer, Dtype::F32, shape)?;
    for value in values {
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(writer.flush()?)
}

#[cfg(all(test, feature = "cuda"))]
mod cuda_tests {
    use super::*;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn device_codec_quantiles_and_norms_match_the_cpu_reference() -> Result<()> {
        let dim = 8;
        let samples = (0..259 * dim)
            .map(|i| f16::from_f32(((i * 13 + i / 5) % 31) as f32 * 0.125 - 2.0))
            .collect::<Vec<_>>();
        let centroids = (0..69 * dim)
            .map(|i| f16::from_f32(((i * 17 + i / 3) % 23) as f32 * 0.0625 - 1.0))
            .collect::<Vec<_>>();
        for nbits in [1, 2, 4] {
            let (cpu_buckets, cpu_mean, cpu_threshold) =
                cpu_statistics(dim, &centroids, &samples, nbits, 1)?;
            let (cuda_buckets, cuda_mean, cuda_threshold) =
                crate::backend::cuda::codec::fit(0, dim, &centroids, &samples, nbits)?;
            assert_eq!(cuda_buckets.cutoffs, cpu_buckets.cutoffs);
            assert_eq!(cuda_buckets.weights, cpu_buckets.weights);
            assert_eq!(cuda_mean, cpu_mean);
            assert_eq!(cuda_threshold, cpu_threshold);
        }
        Ok(())
    }
}
