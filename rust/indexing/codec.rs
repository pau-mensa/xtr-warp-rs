//! Train residual parameters from a bounded held-out sample of the NPY source.

use super::anisotropy::{project_tangent_rows_f16, ANGULAR_CENTROIDS_FILE};
use super::{decode_half_values, BuildDevice};
use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    codec_stats::{conditional_bucket_means, nearest_rank_75, residual_buckets, BucketParameters},
    encoding::{half_residual, packed_width},
};
use crate::storage::{
    cap_codec::{
        auto_range_quantiles, dequantize_u8, quantize_u8, range_step, write_dim_scales,
        HouseholderTransform, CAP_TAN_MIN_NORM, DIM_SCALE_MIN_STD,
    },
    embedding_source::NpyEmbeddingSource,
    metadata::{CapCodecConfig, CodecMode, IndexMetadata},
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
    #[serde(default)]
    pub codec: CodecMode,
    #[serde(default)]
    pub residual_dim_scales: bool,
}

impl Default for CodecTrainingOptions {
    fn default() -> Self {
        Self {
            nbits: 4,
            codec_sample_max_tokens: 1_000_000,
            seed: None,
            codec: CodecMode::Auto,
            residual_dim_scales: false,
        }
    }
}

pub(super) fn train(
    source: &NpyEmbeddingSource,
    centroids_path: &Path,
    snapshot: &Path,
    options: CodecTrainingOptions,
    device: BuildDevice,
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
        None,
        None,
        snapshot,
        options,
        device,
    )
}

pub(super) fn fit(
    source: &NpyEmbeddingSource,
    centroids: Vec<f32>,
    angular: Option<(&[f32], &[f32])>,
    pole_u1: Option<&[f32]>,
    snapshot: &Path,
    options: CodecTrainingOptions,
    device: BuildDevice,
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
    let use_cap = options.codec.uses_cap(options.nbits);
    let derived_pole;
    let effective_pole: Option<&[f32]> = if let Some(p) = pole_u1 {
        Some(p)
    } else if use_cap {
        let mut sum = vec![0.0f64; dim];
        let rows = heldout.len() / dim;
        for row in heldout.chunks_exact(dim) {
            for (acc, &v) in sum.iter_mut().zip(row) {
                *acc += f64::from(v.to_f32());
            }
        }
        let (p, _) = pole_from_sum(&sum, rows);
        derived_pole = p;
        Some(derived_pole.as_slice())
    } else {
        None
    };
    let angular_f16 = angular.map(|(ang, pole)| {
        let ang_c: Vec<f16> = ang.iter().map(|&v| f16::from_f32(v)).collect();
        let tan_h = project_tangent_rows_f16(&heldout, dim, pole);
        (ang_c, tan_h)
    });
    let (buckets, average, threshold, cap_codec, dim_scales) = if use_cap {
        let pole = effective_pole.context("CapCodec requires a corpus pole")?;
        let codes = assign_heldout(dim, &centroids, &heldout, angular_f16.as_ref(), device)?;
        let (b, avg, thr, cap_cfg, scales) = cap_statistics_with_codes(
            dim,
            &centroids,
            &heldout,
            &codes,
            pole,
            options.nbits,
            options.residual_dim_scales,
        )?;
        if !snapshot.join(POLE_FILE).try_exists()? {
            write_pole(snapshot, pole)?;
        }
        (b, avg, thr, Some(cap_cfg), scales)
    } else if options.residual_dim_scales {
        let codes = assign_heldout(dim, &centroids, &heldout, angular_f16.as_ref(), device)?;
        let (b, avg, thr, scales) =
            cpu_statistics_with_dim_scales(dim, &centroids, &heldout, &codes, options.nbits)?;
        (b, avg, thr, None, Some(scales))
    } else {
        let (b, avg, thr) = match (&angular_f16, device) {
            (Some((ang_c, tan_h)), BuildDevice::Cpu { num_threads }) => {
                let codes = CpuCentroidAssigner::new(dim, ang_c, num_threads)?.assign(tan_h)?;
                cpu_statistics_with_codes(dim, &centroids, &heldout, &codes, options.nbits)?
            },
            (None, BuildDevice::Cpu { num_threads }) => {
                cpu_statistics(dim, &centroids, &heldout, options.nbits, num_threads)?
            },
            #[cfg(feature = "cuda")]
            (Some((ang_c, tan_h)), BuildDevice::Cuda { ordinal }) => {
                let codes = crate::backend::cuda::CudaCentroidAssigner::new(ordinal, dim, ang_c)?
                    .assign(tan_h)?;
                cpu_statistics_with_codes(dim, &centroids, &heldout, &codes, options.nbits)?
            },
            #[cfg(feature = "cuda")]
            (None, BuildDevice::Cuda { ordinal }) => {
                crate::backend::cuda::codec::fit(ordinal, dim, &centroids, &heldout, options.nbits)?
            },
        };
        (b, avg, thr, None, None)
    };

    let mut file = BufWriter::new(File::create(snapshot.join("centroids.npy"))?);
    write_header(&mut file, Dtype::F16, &[count, dim])?;
    for value in centroids {
        file.write_all(&value.to_bits().to_le_bytes())?;
    }
    file.flush()?;
    if let Some((ang_c, _)) = &angular_f16 {
        let mut ang_file = BufWriter::new(File::create(snapshot.join(ANGULAR_CENTROIDS_FILE))?);
        write_header(&mut ang_file, Dtype::F16, &[count, dim])?;
        for value in ang_c {
            ang_file.write_all(&value.to_bits().to_le_bytes())?;
        }
        ang_file.flush()?;
    }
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
    let has_dim_scales = if let Some(scales) = &dim_scales {
        write_dim_scales(snapshot, scales)?;
        true
    } else {
        false
    };
    Ok(IndexMetadata {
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
        doc_mean_norm: None,
        angular_kmeans: angular_f16.is_some(),
        polar_prune: None,
        cap_codec,
        residual_dim_scales: has_dim_scales,
    })
}

fn assign_heldout(
    dim: usize,
    centroids: &[f16],
    heldout: &[f16],
    angular_f16: Option<&(Vec<f16>, Vec<f16>)>,
    device: BuildDevice,
) -> Result<Vec<i64>> {
    match (angular_f16, device) {
        (Some((ang_c, tan_h)), BuildDevice::Cpu { num_threads }) => {
            CpuCentroidAssigner::new(dim, ang_c, num_threads)?.assign(tan_h)
        },
        (None, BuildDevice::Cpu { num_threads }) => {
            CpuCentroidAssigner::new(dim, centroids, num_threads)?.assign(heldout)
        },
        #[cfg(feature = "cuda")]
        (Some((ang_c, tan_h)), BuildDevice::Cuda { ordinal }) => {
            crate::backend::cuda::CudaCentroidAssigner::new(ordinal, dim, ang_c)?.assign(tan_h)
        },
        #[cfg(feature = "cuda")]
        (None, BuildDevice::Cuda { ordinal }) => {
            crate::backend::cuda::CudaCentroidAssigner::new(ordinal, dim, centroids)?
                .assign(heldout)
        },
    }
}

fn cpu_statistics_with_dim_scales(
    dim: usize,
    centroids: &[f16],
    heldout: &[f16],
    codes: &[i64],
    nbits: u8,
) -> Result<(BucketParameters, Vec<f32>, f32, Vec<f32>)> {
    let rows = codes.len();
    let mut residuals = Vec::with_capacity(heldout.len());
    let mut norms = Vec::with_capacity(rows);
    let mut absolute_sums = vec![0.0f64; dim];
    let mut sum_x = vec![0.0f64; dim];
    let mut sum_x2 = vec![0.0f64; dim];
    for (embedding, &code) in heldout.chunks_exact(dim).zip(codes) {
        let start = usize::try_from(code)? * dim;
        let mut squared_norm = 0.0f32;
        for (d, (&value, &center)) in embedding
            .iter()
            .zip(&centroids[start..start + dim])
            .enumerate()
        {
            let residual = half_residual(value, center);
            ensure!(residual.is_finite(), "Held-out residuals must be finite");
            residuals.push(residual);
            squared_norm += residual * residual;
            absolute_sums[d] += f64::from(residual.abs());
            sum_x[d] += f64::from(residual);
            sum_x2[d] += f64::from(residual) * f64::from(residual);
        }
        norms.push(squared_norm.sqrt());
    }
    let inv_n = 1.0 / rows as f64;
    let dim_scales: Vec<f32> = (0..dim)
        .map(|d| {
            let mean = sum_x[d] * inv_n;
            let var = (sum_x2[d] * inv_n - mean * mean).max(0.0);
            (var.sqrt() as f32).max(DIM_SCALE_MIN_STD)
        })
        .collect();
    for row in residuals.chunks_exact_mut(dim) {
        for (val, &scale) in row.iter_mut().zip(&dim_scales) {
            *val /= scale;
        }
    }
    let average: Vec<_> = absolute_sums
        .into_iter()
        .map(|sum| (sum * inv_n) as f32)
        .collect();
    let buckets = conditional_bucket_means(&mut residuals, nbits)?;
    let threshold = nearest_rank_75(&mut norms)?;
    Ok((buckets, average, threshold, dim_scales))
}

#[allow(clippy::type_complexity)]
fn cap_statistics_with_codes(
    dim: usize,
    centroids: &[f16],
    heldout: &[f16],
    codes: &[i64],
    pole_u1: &[f32],
    nbits: u8,
    use_dim_scales: bool,
) -> Result<(
    BucketParameters,
    Vec<f32>,
    f32,
    CapCodecConfig,
    Option<Vec<f32>>,
)> {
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
    let mut sum_x = vec![0.0f64; dim];
    let mut sum_x2 = vec![0.0f64; dim];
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
            ensure!(res.is_finite(), "Held-out CapCodec residuals must be finite");
            tan_residuals.push(res);
            squared_norm += res * res;
            absolute_sums[d] += f64::from(res.abs());
            if use_dim_scales {
                sum_x[d] += f64::from(res);
                sum_x2[d] += f64::from(res) * f64::from(res);
            }
        }
        norms.push(squared_norm.sqrt());
    }

    let inv_n = 1.0 / rows as f64;
    let (alpha_min, alpha_max) = auto_range_quantiles(&alphas, (-1.0, 1.0));
    let alpha_step = range_step(alpha_min, alpha_max);

    let dim_scales = if use_dim_scales {
        let mut scales = vec![1.0f32; dim];
        for d in 1..dim {
            let mean = sum_x[d] * inv_n;
            let var = (sum_x2[d] * inv_n - mean * mean).max(0.0);
            scales[d] = (var.sqrt() as f32).max(DIM_SCALE_MIN_STD);
        }
        for row in tan_residuals.chunks_exact_mut(dim - 1) {
            for (val, &scale) in row.iter_mut().zip(&scales[1..]) {
                *val /= scale;
            }
        }
        Some(scales)
    } else {
        None
    };

    let mut fit_buf = tan_residuals.clone();
    let buckets = conditional_bucket_means(&mut fit_buf, nbits)?;
    drop(fit_buf);

    let mut s_values = Vec::with_capacity(rows);
    let scales_slice = dim_scales.as_deref();
    for ((&alpha, row_tan), &code) in alphas
        .iter()
        .zip(tan_residuals.chunks_exact(dim - 1))
        .zip(codes)
    {
        let start = usize::try_from(code)? * dim;
        let c_tilde = &centroids_tilde[start..start + dim];
        let alpha_hat = dequantize_u8(quantize_u8(alpha, alpha_min, alpha_step), alpha_min, alpha_step);
        let r_j = (1.0 - alpha_hat * alpha_hat).max(0.0).sqrt();
        let mut tan_norm_sq = 0.0f32;
        for (idx, &norm_res) in row_tan.iter().enumerate() {
            let d = idx + 1;
            let bucket = buckets.cutoffs.partition_point(|&c| c < norm_res);
            let w = match scales_slice {
                Some(sc) => sc[d] * buckets.weights[bucket],
                None => buckets.weights[bucket],
            };
            let v_hat = c_tilde[d] + w;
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
        dim_scales,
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
    cpu_statistics_with_codes(dim, centroids, heldout, &codes, nbits)
}

fn cpu_statistics_with_codes(
    dim: usize,
    centroids: &[f16],
    heldout: &[f16],
    codes: &[i64],
    nbits: u8,
) -> Result<(BucketParameters, Vec<f32>, f32)> {
    let mut residuals = Vec::with_capacity(heldout.len());
    let mut norms = Vec::with_capacity(codes.len());
    let mut absolute_sums = vec![0.0f64; dim];
    for (embedding, &code) in heldout.chunks_exact(dim).zip(codes) {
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

    // The sample is ordered by PID before taking its held-out suffix, as
    // in the legacy trainer. Read only the rows actually used by training.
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
