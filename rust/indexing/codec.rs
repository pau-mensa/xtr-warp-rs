//! Train residual parameters from a bounded held-out sample of the NPY source.

use super::anisotropy::{project_tangent_rows_f16, ANGULAR_CENTROIDS_FILE};
use super::{decode_half_values, BuildDevice};
use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    codec_stats::{nearest_rank_75, residual_buckets, BucketParameters},
    encoding::{half_residual, packed_width},
};
use crate::storage::{
    embedding_source::NpyEmbeddingSource,
    metadata::IndexMetadata,
    npy::{read_floats, write_header, Dtype, NpyHeader},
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
        snapshot,
        options,
        device,
    )
}

pub(super) fn fit(
    source: &NpyEmbeddingSource,
    centroids: Vec<f32>,
    angular: Option<(&[f32], &[f32])>,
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
    let angular_f16 = angular.map(|(ang, pole)| {
        let ang_c: Vec<f16> = ang.iter().map(|&v| f16::from_f32(v)).collect();
        let tan_h = project_tangent_rows_f16(&heldout, dim, pole);
        (ang_c, tan_h)
    });
    let (buckets, average, threshold) = match (&angular_f16, device) {
        (Some((ang_c, tan_h)), BuildDevice::Cpu { num_threads }) => {
            let codes = CpuCentroidAssigner::new(dim, ang_c, num_threads)?.assign(tan_h)?;
            cpu_statistics_with_codes(dim, &centroids, &heldout, &codes, options.nbits)?
        },
        (None, BuildDevice::Cpu { num_threads }) => {
            cpu_statistics(dim, &centroids, &heldout, options.nbits, num_threads)?
        },
        #[cfg(feature = "cuda")]
        (Some((ang_c, tan_h)), BuildDevice::Cuda { ordinal }) => {
            let codes =
                crate::backend::cuda::CudaCentroidAssigner::new(ordinal, dim, ang_c)?.assign(tan_h)?;
            cpu_statistics_with_codes(dim, &centroids, &heldout, &codes, options.nbits)?
        },
        #[cfg(feature = "cuda")]
        (None, BuildDevice::Cuda { ordinal }) => {
            crate::backend::cuda::codec::fit(ordinal, dim, &centroids, &heldout, options.nbits)?
        },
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
    })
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
        for nbits in [2, 4] {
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
