//! Bounded sampling and device-specific centroid training for index creation.

use super::anisotropy::{project_tangent_rows_f32, should_use_angular_kmeans};
use super::BuildDevice;
use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    kmeans::{cluster, LloydOptions},
};
use crate::storage::{
    embedding_source::NpyEmbeddingSource, metadata::AngularKMeansMode, npy::decode_f32,
    pole::pole_from_sum,
};
use anyhow::{ensure, Context, Result};
use half::f16;
use rand::{rngs::StdRng, seq::index, Rng, SeedableRng};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub struct KMeansOptions {
    pub num_partitions: Option<usize>,
    pub n_samples_kmeans: Option<usize>,
    pub kmeans_niters: usize,
    pub max_points_per_centroid: usize,
    pub kmeans_sample_max_bytes: usize,
    pub kmeans_data_chunk_size: usize,
    pub kmeans_centroid_chunk_size: usize,
    #[serde(default)]
    pub cuda_kmeans: bool,
    #[serde(default)]
    pub angular_kmeans: AngularKMeansMode,
}

impl Default for KMeansOptions {
    fn default() -> Self {
        Self {
            num_partitions: None,
            n_samples_kmeans: None,
            kmeans_niters: 4,
            max_points_per_centroid: 256,
            kmeans_sample_max_bytes: 2 * 1024 * 1024 * 1024,
            kmeans_data_chunk_size: 32_768,
            kmeans_centroid_chunk_size: 8_192,
            cuda_kmeans: false,
            angular_kmeans: AngularKMeansMode::Auto,
        }
    }
}

pub(super) struct KMeansResult {
    pub centroids: Vec<f32>,
    pub angular_centroids: Option<Vec<f32>>,
    pub pole_u1: Vec<f32>,
}

pub(super) fn train(
    source: &NpyEmbeddingSource,
    options: KMeansOptions,
    device: BuildDevice,
    seed: Option<u64>,
) -> Result<KMeansResult> {
    ensure!(options.kmeans_niters > 0, "kmeans_niters must be positive");
    ensure!(
        options.max_points_per_centroid > 0,
        "max_points_per_centroid must be positive"
    );
    ensure!(
        options.kmeans_data_chunk_size > 0 && options.kmeans_centroid_chunk_size > 0,
        "K-means tile sizes must be positive"
    );
    ensure!(
        options.num_partitions != Some(0),
        "num_partitions must be positive"
    );
    if options.cuda_kmeans {
        #[cfg(not(feature = "cuda"))]
        anyhow::bail!("CUDA k-means requires a CUDA build");
        #[cfg(feature = "cuda")]
        ensure!(
            matches!(device, BuildDevice::Cuda { .. }),
            "CUDA k-means requires a CUDA device"
        );
    }
    let dim = usize::try_from(source.dim())?;
    let docs = source.num_docs();
    let default_sample = 1 + (16.0 * (120.0 * docs as f64).sqrt()) as usize;
    let requested = options.n_samples_kmeans.unwrap_or(default_sample).min(docs);
    ensure!(requested > 0, "K-means requires a nonempty document sample");
    let max_tokens = options.kmeans_sample_max_bytes
        / dim.checked_mul(4).context("Embedding dimension overflow")?;
    ensure!(
        max_tokens > 0,
        "kmeans_sample_max_bytes is smaller than one FP32 embedding"
    );
    let seed = seed.unwrap_or_else(rand::random);
    let sampled = index::sample(&mut StdRng::seed_from_u64(seed), docs, requested).into_vec();

    let mut sorted: Vec<_> = sampled
        .iter()
        .copied()
        .enumerate()
        .map(|(order, pid)| (pid, order))
        .collect();
    sorted.sort_unstable();
    let mut lengths = vec![0; requested];
    let mut selected = sorted.iter().peekable();
    let mut total_tokens = 0usize;
    source.visit_doc_lengths(|pid, len| {
        total_tokens = total_tokens
            .checked_add(len)
            .context("Corpus token count overflow")?;
        if selected.peek().is_some_and(|entry| entry.0 == pid) {
            let &(_, order) = selected.next().unwrap();
            lengths[order] = len;
        }
        Ok(())
    })?;

    let mut sample_tokens = 0usize;
    let mut sampled_docs = Vec::new();
    for (pid, len) in sampled.into_iter().zip(lengths) {
        ensure!(
            len <= max_tokens,
            "Document {pid} alone exceeds kmeans_sample_max_bytes"
        );
        if len > max_tokens - sample_tokens {
            break;
        }
        sample_tokens += len;
        if len > 0 {
            sampled_docs.push((pid, len));
        }
    }
    ensure!(
        sample_tokens > 0,
        "K-means requires nonempty sampled embeddings"
    );
    sampled_docs.sort_unstable();

    let suggested = 2f64.powf((16.0 * (total_tokens as f64).sqrt()).log2().floor()) as usize;
    let count = options
        .num_partitions
        .unwrap_or(suggested)
        .min(sample_tokens);
    let training_rows = sample_tokens.min(count.saturating_mul(options.max_points_per_centroid));
    let mut rng = StdRng::seed_from_u64(seed);
    let positions: Box<dyn Iterator<Item = (usize, usize)>> = if training_rows == sample_tokens {
        Box::new((0..sample_tokens).map(|row| (row, row)))
    } else {
        let mut rows: Vec<_> = index::sample(&mut rng, sample_tokens, training_rows)
            .iter()
            .enumerate()
            .map(|(destination, row)| (row, destination))
            .collect();
        rows.sort_unstable();
        Box::new(rows.into_iter())
    };
    let mut positions = positions.peekable();
    let mut data = vec![
        0.0;
        training_rows
            .checked_mul(dim)
            .context("K-means sample size overflow")?
    ];
    let mut doc_start = 0usize;
    for (pid, len) in sampled_docs {
        let doc_end = doc_start + len;
        if positions.peek().is_some_and(|&(row, _)| row < doc_end) {
            let mut blocks = source
                .chunk_ranges(1, pid)?
                .next()
                .context("Missing K-means sample document")??;
            let block = blocks.pop().context("Missing K-means sample rows")?;
            ensure!(
                blocks.is_empty() && block.doclens == [i64::try_from(len)?],
                "K-means sample document length changed"
            );
            while let Some(&(first, _)) = positions.peek().filter(|&&(row, _)| row < doc_end) {
                let read = options.kmeans_data_chunk_size.min(doc_end - first);
                let values = decode_f32(block.dtype(), &block.read_rows(first - doc_start, read)?);
                while let Some(&(row, _)) = positions.peek().filter(|&&(row, _)| row < first + read)
                {
                    let (_, destination) = positions.next().unwrap();
                    let source = (row - first) * dim;
                    data[destination * dim..(destination + 1) * dim]
                        .copy_from_slice(&values[source..source + dim]);
                }
            }
        }
        doc_start = doc_end;
    }
    ensure!(positions.next().is_none(), "K-means sample is incomplete");

    let threads = match device {
        BuildDevice::Cpu { num_threads } => num_threads,
        #[cfg(feature = "cuda")]
        BuildDevice::Cuda { .. } => 1,
    };
    // Compute corpus pole & mean norm on the k-means training sample in f64.
    let mut sum = vec![0.0f64; dim];
    for row in data.chunks_exact(dim) {
        for (acc, &val) in sum.iter_mut().zip(row) {
            *acc += f64::from(val);
        }
    }
    let (pole_u1, doc_mean_norm) = pole_from_sum(&sum, training_rows);
    let lloyd = LloydOptions {
        count,
        iterations: options.kmeans_niters,
        data_tile: options.kmeans_data_chunk_size,
        centroid_tile: options.kmeans_centroid_chunk_size,
        threads,
    };
    if !should_use_angular_kmeans(options.angular_kmeans, doc_mean_norm, &pole_u1) {
        let centroids = cluster_on_device(device, &mut data, dim, &lloyd, &mut rng)?;
        return Ok(KMeansResult {
            centroids,
            angular_centroids: None,
            pole_u1,
        });
    }

    // Decoupled Angular Tangent K-Means:
    // 1) Project training sample onto the unit tangent sphere orthogonal to u_1.
    let mut tangent = project_tangent_rows_f32(&data, dim, &pole_u1);
    // 2) Cluster tangent vectors to obtain tangent cluster centers C_ang.
    let angular_centroids = cluster_on_device(device, &mut tangent, dim, &lloyd, &mut rng)?;
    // 3) Assign every training vector's tangent projection to its nearest C_ang[k].
    let tangent_f16: Vec<f16> = tangent.iter().map(|&v| f16::from_f32(v)).collect();
    let ang_f16: Vec<f16> = angular_centroids.iter().map(|&v| f16::from_f32(v)).collect();
    let codes = match device {
        BuildDevice::Cpu { num_threads } => {
            CpuCentroidAssigner::new(dim, &ang_f16, num_threads)?.assign(&tangent_f16)?
        },
        #[cfg(feature = "cuda")]
        BuildDevice::Cuda { ordinal } => {
            crate::backend::cuda::CudaCentroidAssigner::new(ordinal, dim, &ang_f16)?
                .assign(&tangent_f16)?
        },
    };
    // 4) Recompute cluster centroids in the original unmodified space:
    //    C[k] = normalize(sum_{j : c_j == k} x_j).
    let mut orig_sums = vec![0.0f64; count * dim];
    let mut counts = vec![0usize; count];
    for (row, &code) in data.chunks_exact(dim).zip(&codes) {
        let k = usize::try_from(code)?;
        counts[k] += 1;
        for (acc, &val) in orig_sums[k * dim..(k + 1) * dim].iter_mut().zip(row) {
            *acc += f64::from(val);
        }
    }
    let mut centroids = vec![0.0f32; count * dim];
    for k in 0..count {
        let dst = &mut centroids[k * dim..(k + 1) * dim];
        if counts[k] == 0 {
            let pick = rng.random_range(0..training_rows);
            let src = &data[pick * dim..(pick + 1) * dim];
            let norm = src.iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
            let inv = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
            for (out, &v) in dst.iter_mut().zip(src) {
                *out = (f64::from(v) * inv) as f32;
            }
        } else {
            let s = &orig_sums[k * dim..(k + 1) * dim];
            let norm = s.iter().map(|&v| v * v).sum::<f64>().sqrt();
            let inv = if norm > 1e-12 { 1.0 / norm } else { 1.0 };
            for (out, &v) in dst.iter_mut().zip(s) {
                *out = (v * inv) as f32;
            }
        }
    }
    Ok(KMeansResult {
        centroids,
        angular_centroids: Some(angular_centroids),
        pole_u1,
    })
}

pub(super) fn cluster_on_device(
    device: BuildDevice,
    data: &mut [f32],
    dim: usize,
    options: &LloydOptions,
    rng: &mut impl Rng,
) -> Result<Vec<f32>> {
    match device {
        BuildDevice::Cpu { .. } => cluster(data, dim, options, rng),
        #[cfg(feature = "cuda")]
        BuildDevice::Cuda { ordinal } => {
            crate::backend::cuda::kmeans::cluster(ordinal, data, dim, options, rng)
        },
    }
}
