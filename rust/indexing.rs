//! Native indexing from a saved residual codec.

pub(crate) mod anisotropy;
mod codec;
pub(crate) mod incremental;
mod kmeans;
pub(crate) mod maintenance;
pub use codec::CodecTrainingOptions;
pub use incremental::{
    add_from_npy, add_with_centroid_growth, update_from_npy, CentroidGrowthOptions,
};
pub use kmeans::KMeansOptions;
pub use maintenance::{append_centroids, compact};

use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    encoding::{packed_width, CapResidualEncoder, EncodedResiduals, ResidualEncoder},
};
use crate::storage::{
    cap_codec::{cap_scales_chunk_file, load_dim_scales, DIM_SCALES_FILE},
    chunk::{chunk_files, discard_chunk_markers, ChunkMetadata},
    compacted::CompactedLayout,
    compaction::{prepare_postings, CompactionOptions, DEFAULT_PARTITION_BYTES},
    embedding_source::{EmbeddingRange, NpyEmbeddingSource, SourceFileStamp},
    metadata::{IndexMetadata, PolarPruneConfig},
    npy::{decode_f32, read_floats, read_integer_vector, write_header, Dtype},
    pole::{estimate_pole_from_centroids, pole_from_sum, write_pole, POLE_FILE},
    posting_publish::{new_stage, read_guard, stage_file, IndexWriter, MaintenanceFiles},
    sync_dir, sync_file,
};
use anisotropy::{
    project_tangent_rows_f16, prune_document_tokens, validate_polar_prune_config,
    ANGULAR_CENTROIDS_FILE,
};
use anyhow::{ensure, Context, Result};
use chrono::Utc;
use half::f16;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

#[derive(Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
pub enum BuildDevice {
    Cpu {
        num_threads: usize,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        ordinal: usize,
    },
}

pub struct FrozenBuildOptions {
    pub device: BuildDevice,
    pub indexing_chunk_size: usize,
    pub compression_batch_size: usize,
    pub partition_bytes: usize,
    pub polar_prune: Option<PolarPruneConfig>,
}

impl Default for FrozenBuildOptions {
    fn default() -> Self {
        Self {
            device: BuildDevice::Cpu { num_threads: 1 },
            indexing_chunk_size: 256,
            compression_batch_size: 32_768,
            partition_bytes: DEFAULT_PARTITION_BYTES,
            polar_prune: None,
        }
    }
}

enum CpuSubEncoder {
    Standard(ResidualEncoder),
    Cap(CapResidualEncoder),
}

enum Encoder {
    Cpu {
        assigner: CpuCentroidAssigner,
        encoder: CpuSubEncoder,
        angular_pole: Option<Vec<f32>>,
        dim: usize,
    },
    #[cfg(feature = "cuda")]
    Cuda {
        assigner: Option<crate::backend::cuda::CudaCentroidAssigner>,
        encoder: Option<crate::backend::cuda::CudaResidualEncoder>,
        cpu_fallback: Option<CpuSubEncoder>,
        angular_pole: Option<Vec<f32>>,
        dim: usize,
    },
}

impl Encoder {
    fn new(codec: &IndexMetadata, stage: &Path, device: BuildDevice) -> Result<Self> {
        let dim = i64::try_from(codec.dim)?;
        let count = i64::try_from(codec.num_centroids)?;
        let centroids: Vec<_> = read_floats(&stage.join("centroids.npy"), &[count, dim])?
            .into_iter()
            .map(f16::from_f32)
            .collect();
        let cutoffs = read_floats(&stage.join("bucket_cutoffs.npy"), &[(1 << codec.nbits) - 1])?;
        let dim_scales = load_dim_scales(stage, codec.dim, codec.residual_dim_scales)?;
        let ang_path = stage.join(ANGULAR_CENTROIDS_FILE);
        let pole_path = stage.join(POLE_FILE);
        let pole = if pole_path.try_exists()? {
            Some(read_floats(&pole_path, &[dim])?)
        } else {
            None
        };
        let angular = if ang_path.try_exists()? {
            if let Some(pole) = pole.clone() {
                let ang_centroids: Vec<_> = read_floats(&ang_path, &[count, dim])?
                    .into_iter()
                    .map(f16::from_f32)
                    .collect();
                Some((ang_centroids, pole))
            } else {
                None
            }
        } else {
            None
        };
        let build_cpu_sub = |centroids: Vec<f16>| -> Result<CpuSubEncoder> {
            if let Some(cap_cfg) = codec.cap_codec {
                let weights = read_floats(&stage.join("bucket_weights.npy"), &[1 << codec.nbits])?;
                let cap_pole = pole
                    .as_deref()
                    .context("CapCodec requires pole_u1.npy in the index directory")?;
                Ok(CpuSubEncoder::Cap(CapResidualEncoder::new(
                    codec.dim,
                    codec.nbits,
                    &centroids,
                    cutoffs.clone(),
                    weights,
                    dim_scales.clone(),
                    cap_pole,
                    cap_cfg,
                )?))
            } else {
                Ok(CpuSubEncoder::Standard(ResidualEncoder::with_dim_scales(
                    codec.dim,
                    codec.nbits,
                    centroids,
                    cutoffs.clone(),
                    dim_scales.clone(),
                )?))
            }
        };
        match (device, angular) {
            (BuildDevice::Cpu { num_threads }, Some((ang_centroids, pole))) => Ok(Self::Cpu {
                assigner: CpuCentroidAssigner::new(codec.dim, &ang_centroids, num_threads)?,
                encoder: build_cpu_sub(centroids)?,
                angular_pole: Some(pole),
                dim: codec.dim,
            }),
            (BuildDevice::Cpu { num_threads }, None) => Ok(Self::Cpu {
                assigner: CpuCentroidAssigner::new(codec.dim, &centroids, num_threads)?,
                encoder: build_cpu_sub(centroids)?,
                angular_pole: None,
                dim: codec.dim,
            }),
            #[cfg(feature = "cuda")]
            (BuildDevice::Cuda { ordinal }, angular_opt) => {
                let uses_cpu_sub = codec.cap_codec.is_some() || dim_scales.is_some();
                match (uses_cpu_sub, angular_opt) {
                    (true, Some((ang_centroids, pole))) => Ok(Self::Cuda {
                        assigner: Some(crate::backend::cuda::CudaCentroidAssigner::new(
                            ordinal,
                            codec.dim,
                            &ang_centroids,
                        )?),
                        encoder: None,
                        cpu_fallback: Some(build_cpu_sub(centroids)?),
                        angular_pole: Some(pole),
                        dim: codec.dim,
                    }),
                    (true, None) => Ok(Self::Cuda {
                        assigner: Some(crate::backend::cuda::CudaCentroidAssigner::new(
                            ordinal,
                            codec.dim,
                            &centroids,
                        )?),
                        encoder: None,
                        cpu_fallback: Some(build_cpu_sub(centroids)?),
                        angular_pole: None,
                        dim: codec.dim,
                    }),
                    (false, Some((ang_centroids, pole))) => Ok(Self::Cuda {
                        assigner: Some(crate::backend::cuda::CudaCentroidAssigner::new(
                            ordinal,
                            codec.dim,
                            &ang_centroids,
                        )?),
                        encoder: Some(crate::backend::cuda::CudaResidualEncoder::new(
                            ordinal,
                            codec.dim,
                            codec.nbits,
                            &centroids,
                            &cutoffs,
                        )?),
                        cpu_fallback: None,
                        angular_pole: Some(pole),
                        dim: codec.dim,
                    }),
                    (false, None) => Ok(Self::Cuda {
                        assigner: None,
                        encoder: Some(crate::backend::cuda::CudaResidualEncoder::new(
                            ordinal,
                            codec.dim,
                            codec.nbits,
                            &centroids,
                            &cutoffs,
                        )?),
                        cpu_fallback: None,
                        angular_pole: None,
                        dim: codec.dim,
                    }),
                }
            },
        }
    }

    fn encode(
        &mut self,
        values: &[f16],
        collect_norms: bool,
    ) -> Result<(Vec<i64>, EncodedResiduals)> {
        let (codes, residuals) = match self {
            Self::Cpu {
                assigner,
                encoder,
                angular_pole,
                dim,
            } => {
                let codes = if let Some(pole) = angular_pole.as_deref() {
                    let tangent = project_tangent_rows_f16(values, *dim, pole);
                    assigner.assign(&tangent)?
                } else {
                    assigner.assign(values)?
                };
                let encoded = match encoder {
                    CpuSubEncoder::Standard(enc) => enc.encode(values, &codes, collect_norms)?,
                    CpuSubEncoder::Cap(enc) => enc.encode(values, &codes, collect_norms)?,
                };
                (codes, encoded)
            },
            #[cfg(feature = "cuda")]
            Self::Cuda {
                assigner,
                encoder,
                cpu_fallback,
                angular_pole,
                dim,
            } => {
                if let Some(sub) = cpu_fallback.as_ref() {
                    let assigner = assigner.as_mut().context("Missing CUDA centroid assigner")?;
                    let codes = if let Some(pole) = angular_pole.as_deref() {
                        let tangent = project_tangent_rows_f16(values, *dim, pole);
                        assigner.assign(&tangent)?
                    } else {
                        assigner.assign(values)?
                    };
                    let encoded = match sub {
                        CpuSubEncoder::Standard(enc) => {
                            enc.encode(values, &codes, collect_norms)?
                        },
                        CpuSubEncoder::Cap(enc) => enc.encode(values, &codes, collect_norms)?,
                    };
                    (codes, encoded)
                } else {
                    let encoder = encoder.as_mut().context("Missing CUDA residual encoder")?;
                    if let (Some(assigner), Some(pole)) =
                        (assigner.as_mut(), angular_pole.as_deref())
                    {
                        let tangent = project_tangent_rows_f16(values, *dim, pole);
                        let codes = assigner.assign(&tangent)?;
                        let encoded = encoder.encode(values, &codes, collect_norms)?;
                        (codes, encoded)
                    } else {
                        encoder.assign_and_encode(values, collect_norms)?
                    }
                }
            },
        };
        Ok((codes, residuals))
    }
}

const CHECKPOINT: &str = ".native-build";
const PLAN: &str = "plan.json";
const CODEC_FILES: [&str; 5] = [
    "centroids.npy",
    "bucket_weights.npy",
    "bucket_cutoffs.npy",
    "avg_residual.npy",
    "cluster_threshold.npy",
];

#[derive(Clone, Deserialize, Serialize, PartialEq, Eq)]
struct BuildInputs {
    source: Vec<SourceFileStamp>,
    dim: i64,
    #[serde(alias = "codec_index")]
    codec_source: PathBuf,
    #[serde(default)]
    training: Option<CodecTrainingOptions>,
    #[serde(default)]
    clustering: Option<KMeansOptions>,
    #[serde(default)]
    centroid_source: Option<SourceFileStamp>,
    device: BuildDevice,
    indexing_chunk_size: usize,
    compression_batch_size: usize,
    #[serde(default)]
    polar_prune: Option<PolarPruneConfig>,
}

#[derive(Deserialize, Serialize)]
struct BuildPlan {
    version: u8,
    inputs: BuildInputs,
    codec: IndexMetadata,
    created_at: String,
}

impl BuildInputs {
    fn new(
        source: &NpyEmbeddingSource,
        codec_source: PathBuf,
        options: &FrozenBuildOptions,
        training: Option<CodecTrainingOptions>,
        clustering: Option<KMeansOptions>,
    ) -> Result<Self> {
        Ok(Self {
            source: source.file_stamps()?,
            dim: source.dim(),
            centroid_source: if training.is_some() && clustering.is_none() {
                Some(SourceFileStamp::read(&codec_source)?)
            } else {
                None
            },
            codec_source,
            training,
            clustering,
            // The thread budget changes execution time, independent of assignments.
            device: match options.device {
                BuildDevice::Cpu { .. } => BuildDevice::Cpu { num_threads: 1 },
                #[cfg(feature = "cuda")]
                device => device,
            },
            indexing_chunk_size: options.indexing_chunk_size,
            compression_batch_size: options.compression_batch_size,
            polar_prune: options.polar_prune,
        })
    }
}

/// Encode an NPY embedding source into a new index using the frozen codec
/// from an existing index. All published files retain the legacy layout.
pub fn build_from_codec(
    embeddings_path: &Path,
    codec_index: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
) -> Result<IndexMetadata> {
    build(
        embeddings_path,
        codec_index,
        index_path,
        options,
        None,
        None,
        false,
    )
}

/// Continue from the verified prefix of an interrupted frozen-codec build.
pub fn resume_build_from_codec(
    embeddings_path: &Path,
    codec_index: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
) -> Result<IndexMetadata> {
    build(
        embeddings_path,
        codec_index,
        index_path,
        options,
        None,
        None,
        true,
    )
}

/// Train a residual codec from a supplied centroid matrix and encode an index.
/// Resume reuses the saved parameters and verifies the centroid source.
pub fn build_from_centroids(
    embeddings_path: &Path,
    centroids_path: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
    training: CodecTrainingOptions,
    resume: bool,
) -> Result<IndexMetadata> {
    build(
        embeddings_path,
        centroids_path,
        index_path,
        options,
        Some(training),
        None,
        resume,
    )
}

/// Train centroids and a residual codec, then build directly from NPY embeddings.
pub fn build_index(
    embeddings_path: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
    training: CodecTrainingOptions,
    clustering: KMeansOptions,
    resume: bool,
) -> Result<IndexMetadata> {
    build(
        embeddings_path,
        embeddings_path,
        index_path,
        options,
        Some(training),
        Some(clustering),
        resume,
    )
}

fn build(
    embeddings_path: &Path,
    codec_source: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
    training: Option<CodecTrainingOptions>,
    clustering: Option<KMeansOptions>,
    resume: bool,
) -> Result<IndexMetadata> {
    ensure!(
        options.indexing_chunk_size > 0,
        "indexing_chunk_size must be positive"
    );
    ensure!(
        options.compression_batch_size > 0,
        "compression_batch_size must be positive"
    );
    ensure!(
        options.partition_bytes > 0,
        "Partition byte budget must be positive"
    );
    if let Some(prune) = options.polar_prune {
        validate_polar_prune_config(prune)?;
    }
    match options.device {
        BuildDevice::Cpu { num_threads } => {
            ensure!(num_threads > 0, "Assignment thread count must be positive")
        },
        #[cfg(feature = "cuda")]
        BuildDevice::Cuda { .. } => (),
    }
    let source = NpyEmbeddingSource::open(embeddings_path)?;
    ensure!(source.num_docs() > 0, "No embeddings provided");
    fs::create_dir_all(index_path)?;
    let codec_source = fs::canonicalize(codec_source)?;
    ensure!(
        codec_source != fs::canonicalize(index_path)?,
        "Output and codec index must differ"
    );

    let inputs = BuildInputs::new(&source, codec_source, options, training, clustering)?;
    let checkpoint = index_path.join(CHECKPOINT);
    // Acquire the source read lock before the output lock. The staged copy
    // remains immutable for the duration of this build and later resumes.
    let snapshot = if checkpoint.try_exists()? {
        None
    } else {
        Some(prepare_checkpoint(
            index_path,
            &inputs,
            &source,
            options.device,
        )?)
    };
    let writer = IndexWriter::lock(index_path)?;
    if checkpoint.try_exists()? {
        ensure!(resume, "An interrupted build exists. Resume to continue it");
        ensure!(
            fs::symlink_metadata(&checkpoint)?.is_dir(),
            "Invalid native build checkpoint"
        );
    } else {
        ensure_empty_directory(index_path)?;
        let snapshot =
            snapshot.context("Native build checkpoint changed while acquiring the writer lock")?;
        fs::rename(snapshot.path(), &checkpoint)?;
        sync_dir(index_path)?;
    }

    let plan: BuildPlan =
        serde_json::from_reader(BufReader::new(File::open(checkpoint.join(PLAN))?))
            .context("Reading native build checkpoint")?;
    ensure!(
        plan.version == 1,
        "Unsupported native build checkpoint version"
    );
    ensure!(
        plan.inputs.source == inputs.source,
        "Embedding source changed since the checkpoint"
    );
    ensure!(
        plan.inputs == inputs,
        "Build configuration changed since the checkpoint"
    );
    if index_path.join("metadata.json").try_exists()? {
        // A crash after publication may leave only the checkpoint cleanup.
        let metadata = CompactedLayout::open_locked(index_path)?.metadata;
        ensure!(
            metadata.created_at == plan.created_at && metadata.num_passages == source.num_docs(),
            "Published index does not match the checkpoint"
        );
        let _ = fs::remove_dir_all(&checkpoint);
        return Ok(metadata);
    }
    ensure_empty_directory(index_path)?;
    let codec = plan.codec;
    let packed_dim = i64::try_from(packed_width(codec.dim, codec.nbits)?)?;
    let docs = source.num_docs();
    let chunk_size = options.indexing_chunk_size;
    let num_chunks = docs.div_ceil(chunk_size);
    let mut doc_offset = 0usize;
    let mut row_offset = 0usize;
    let mut unpruned_row_offset = 0usize;
    let mut completed = 0usize;
    let mut total_embedding_sum: Option<Vec<f64>> = Some(vec![0.0; codec.dim]);
    for chunk in 0..num_chunks {
        let expected_docs = chunk_size.min(docs - doc_offset);
        let Some(stats) = ChunkMetadata::verified(
            &checkpoint,
            chunk,
            expected_docs,
            (doc_offset, row_offset),
            packed_dim,
            None,
            codec.cap_codec.is_some(),
        )?
        else {
            break;
        };
        let chunk_unpruned = stats.unpruned_embeddings.unwrap_or(stats.num_embeddings);
        if chunk_unpruned > 0 {
            if let (Some(total), Some(chunk_sum)) =
                (total_embedding_sum.as_mut(), stats.embedding_sum.as_deref())
            {
                if chunk_sum.len() == codec.dim {
                    for (acc, &val) in total.iter_mut().zip(chunk_sum) {
                        *acc += val;
                    }
                } else {
                    total_embedding_sum = None;
                }
            } else {
                total_embedding_sum = None;
            }
        }
        doc_offset += stats.num_passages;
        row_offset = row_offset
            .checked_add(stats.num_embeddings)
            .context("Embedding offset overflow")?;
        unpruned_row_offset = unpruned_row_offset
            .checked_add(chunk_unpruned)
            .context("Unpruned embedding offset overflow")?;
        completed += 1;
    }
    discard_chunk_markers(&checkpoint, completed..num_chunks)?;
    let checkpoint_pole = if options.polar_prune.is_some()
        && checkpoint.join(POLE_FILE).try_exists()?
    {
        Some(read_floats(&checkpoint.join(POLE_FILE), &[i64::try_from(codec.dim)?])?)
    } else {
        None
    };
    if completed < num_chunks {
        let mut encoder = Encoder::new(&codec, &checkpoint, options.device)?;
        for (chunk, blocks) in
            (completed..num_chunks).zip(source.chunk_ranges(chunk_size, doc_offset)?)
        {
            let prune = options
                .polar_prune
                .zip(checkpoint_pole.as_deref())
                .map(|(cfg, pole)| (pole, cfg));
            let stats = write_chunk(
                &checkpoint,
                chunk,
                blocks?,
                &mut encoder,
                &codec,
                options.compression_batch_size,
                ChunkOutput {
                    doc_offset,
                    row_offset,
                    passage_ids: None,
                    norms: None,
                    polar_prune: prune,
                },
            )?;
            let chunk_unpruned = stats.unpruned_embeddings.unwrap_or(stats.num_embeddings);
            if chunk_unpruned > 0 {
                if let (Some(total), Some(chunk_sum)) =
                    (total_embedding_sum.as_mut(), stats.embedding_sum.as_deref())
                {
                    if chunk_sum.len() == codec.dim {
                        for (acc, &val) in total.iter_mut().zip(chunk_sum) {
                            *acc += val;
                        }
                    } else {
                        total_embedding_sum = None;
                    }
                } else {
                    total_embedding_sum = None;
                }
            }
            doc_offset = doc_offset
                .checked_add(stats.num_passages)
                .context("Document offset overflow")?;
            row_offset = row_offset
                .checked_add(stats.num_embeddings)
                .context("Embedding offset overflow")?;
            unpruned_row_offset = unpruned_row_offset
                .checked_add(chunk_unpruned)
                .context("Unpruned embedding offset overflow")?;
        }
    }
    ensure!(
        doc_offset == docs && source.file_stamps()? == plan.inputs.source,
        "Embedding source changed during the build"
    );

    let stage = new_stage(index_path)?;
    let stage_path = stage.path().to_path_buf();
    for name in CODEC_FILES {
        stage_file(&checkpoint.join(name), &stage_path.join(name))?;
    }
    let has_angular = checkpoint.join(ANGULAR_CENTROIDS_FILE).try_exists()?;
    if has_angular {
        stage_file(
            &checkpoint.join(ANGULAR_CENTROIDS_FILE),
            &stage_path.join(ANGULAR_CENTROIDS_FILE),
        )?;
    }
    let has_dim_scales = checkpoint.join(DIM_SCALES_FILE).try_exists()?;
    if has_dim_scales {
        stage_file(
            &checkpoint.join(DIM_SCALES_FILE),
            &stage_path.join(DIM_SCALES_FILE),
        )?;
    }
    let has_cap = codec.cap_codec.is_some();
    for chunk in 0..num_chunks {
        for name in chunk_files(chunk) {
            stage_file(&checkpoint.join(&name), &stage_path.join(name))?;
        }
        if has_cap {
            let cap_name = cap_scales_chunk_file(chunk);
            stage_file(&checkpoint.join(&cap_name), &stage_path.join(&cap_name))?;
        }
    }
    let prepared = prepare_postings(
        &stage_path,
        stage,
        &CompactionOptions {
            num_chunks,
            num_centroids: codec.num_centroids,
            dim: codec.dim,
            nbits: usize::from(codec.nbits),
            partition_bytes: options.partition_bytes,
            cap_codec: has_cap,
        },
        &HashSet::new(),
        || (),
    )?;
    let stats = prepared.stats();
    ensure!(
        stats.num_active_passages == doc_offset
            && usize::try_from(stats.total_embeddings)? == row_offset,
        "Posting counts do not match encoded chunks"
    );
    let (computed_pole, doc_mean_norm) = if let Some(sum) =
        total_embedding_sum.filter(|_| unpruned_row_offset > 0)
    {
        pole_from_sum(&sum, unpruned_row_offset)
    } else {
        let centroids = read_floats(
            &stage_path.join("centroids.npy"),
            &[i64::try_from(codec.num_centroids)?, i64::try_from(codec.dim)?],
        )?;
        let sizes = read_integer_vector(&stage_path.join("sizes.compacted.npy"))?;
        estimate_pole_from_centroids(&centroids, &sizes, codec.dim)
    };
    // CapCodec encodes tokens using the exact Householder reflection from
    // checkpoint/pole_u1.npy, so preserve that exact pole vector on disk.
    if has_cap && checkpoint.join(POLE_FILE).try_exists()? {
        stage_file(&checkpoint.join(POLE_FILE), &stage_path.join(POLE_FILE))?;
    } else {
        write_pole(&stage_path, &computed_pole)?;
    }

    let metadata = IndexMetadata {
        num_chunks,
        nbits: codec.nbits,
        num_partitions: i64::try_from(codec.num_centroids)?,
        num_embeddings: stats.total_embeddings,
        avg_doclen: row_offset as f64 / doc_offset as f64,
        num_passages: doc_offset,
        next_passage_id: i64::try_from(doc_offset)?,
        num_centroids: codec.num_centroids,
        dim: codec.dim,
        created_at: plan.created_at,
        doc_mean_norm: Some(doc_mean_norm),
        angular_kmeans: has_angular,
        polar_prune: options.polar_prune,
        cap_codec: codec.cap_codec,
        residual_dim_scales: has_dim_scales,
    };
    prepared.publish(
        &writer,
        Some(&metadata),
        MaintenanceFiles {
            incremental_start: Some(0),
            publish_codec: true,
            pole: true,
            angular_centroids: has_angular,
            cap_scales: has_cap,
            dim_scales: has_dim_scales,
            ..MaintenanceFiles::default()
        },
    )?;
    let _ = fs::remove_dir_all(&checkpoint);
    Ok(metadata)
}

fn prepare_checkpoint(
    index_path: &Path,
    inputs: &BuildInputs,
    source: &NpyEmbeddingSource,
    device: BuildDevice,
) -> Result<TempDir> {
    let snapshot = new_stage(index_path)?;
    let codec = if let Some(training) = inputs.training {
        if let Some(options) = inputs.clustering {
            let trained = kmeans::train(source, options, device, training.seed)?;
            write_pole(snapshot.path(), &trained.pole_u1)?;
            let angular = trained
                .angular_centroids
                .as_deref()
                .map(|ang| (ang, trained.pole_u1.as_slice()));
            codec::fit(
                source,
                trained.centroids,
                angular,
                Some(&trained.pole_u1),
                snapshot.path(),
                training,
                device,
            )?
        } else {
            let metadata = codec::train(
                source,
                &inputs.codec_source,
                snapshot.path(),
                training,
                device,
            )?;
            ensure!(
                inputs.centroid_source.as_ref()
                    == Some(&SourceFileStamp::read(&inputs.codec_source)?),
                "Centroid source changed during training"
            );
            if inputs.polar_prune.is_some() {
                let centroids = read_floats(
                    &snapshot.path().join("centroids.npy"),
                    &[
                        i64::try_from(metadata.num_centroids)?,
                        i64::try_from(metadata.dim)?,
                    ],
                )?;
                let (pole_u1, _) =
                    estimate_pole_from_centroids(&centroids, &[], metadata.dim);
                write_pole(snapshot.path(), &pole_u1)?;
            }
            metadata
        }
    } else {
        let _publication = read_guard(&inputs.codec_source)?;
        let metadata = IndexMetadata::load(&inputs.codec_source)?;
        packed_width(metadata.dim, metadata.nbits)?;
        ensure!(
            i64::try_from(metadata.dim)? == inputs.dim,
            "Embedding dimension does not match the saved codec"
        );
        for name in CODEC_FILES {
            fs::copy(inputs.codec_source.join(name), snapshot.path().join(name))
                .with_context(|| format!("Copying saved codec {name}"))?;
        }
        for optional in [POLE_FILE, ANGULAR_CENTROIDS_FILE, DIM_SCALES_FILE] {
            let src = inputs.codec_source.join(optional);
            if src.try_exists()? {
                fs::copy(&src, snapshot.path().join(optional))
                    .with_context(|| format!("Copying saved codec {optional}"))?;
            }
        }
        metadata
    };
    for name in CODEC_FILES {
        sync_file(&snapshot.path().join(name))?;
    }
    for optional in [POLE_FILE, ANGULAR_CENTROIDS_FILE, DIM_SCALES_FILE] {
        let path = snapshot.path().join(optional);
        if path.try_exists()? {
            sync_file(&path)?;
        }
    }
    let file = File::create(snapshot.path().join(PLAN))?;
    serde_json::to_writer(
        &file,
        &BuildPlan {
            version: 1,
            inputs: inputs.clone(),
            codec,
            created_at: Utc::now().to_rfc3339(),
        },
    )?;
    file.sync_all()?;
    sync_dir(snapshot.path())?;
    Ok(snapshot)
}

fn ensure_empty_directory(index_path: &Path) -> Result<()> {
    for item in fs::read_dir(index_path)? {
        let item = item?;
        let name = item.file_name();
        let name = name.to_string_lossy();
        ensure!(
            name == ".compaction.lock"
                || name == "build_state.json"
                || ((name.starts_with(".compaction-") || name == CHECKPOINT)
                    && item.file_type()?.is_dir()),
            "Output index directory already contains {}",
            item.path().display()
        );
    }
    Ok(())
}

struct ChunkOutput<'a> {
    doc_offset: usize,
    row_offset: usize,
    passage_ids: Option<&'a [i64]>,
    norms: Option<&'a mut dyn Write>,
    polar_prune: Option<(&'a [f32], PolarPruneConfig)>,
}

#[cfg(test)]
impl ChunkOutput<'_> {
    fn sequential(doc_offset: usize, row_offset: usize) -> Self {
        Self {
            doc_offset,
            row_offset,
            passage_ids: None,
            norms: None,
            polar_prune: None,
        }
    }
}

fn write_chunk(
    stage: &Path,
    chunk: usize,
    blocks: Vec<EmbeddingRange>,
    encoder: &mut Encoder,
    codec: &IndexMetadata,
    compression_batch_size: usize,
    mut output: ChunkOutput<'_>,
) -> Result<ChunkMetadata> {
    let packed_dim = packed_width(codec.dim, codec.nbits)?;
    let dim = i64::try_from(codec.dim)?;
    let mut documents = 0usize;
    let mut unpruned_rows = 0usize;
    for block in &blocks {
        ensure!(
            block.shape[1] == dim,
            "Embedding dimension does not match the saved codec"
        );
        documents = documents
            .checked_add(block.doclens.len())
            .context("Document count overflow")?;
        unpruned_rows = unpruned_rows
            .checked_add(usize::try_from(block.shape[0])?)
            .context("Embedding count overflow")?;
    }
    let paths = chunk_files(chunk).map(|name| stage.join(name));
    let mut pids = BufWriter::new(File::create(&paths[3])?);
    write_header(&mut pids, Dtype::I64, &[documents])?;
    let end = output
        .doc_offset
        .checked_add(documents)
        .context("Document offset overflow")?;
    if let Some(ids) = output.passage_ids {
        for &pid in ids
            .get(output.doc_offset..end)
            .context("Missing passage IDs")?
        {
            pids.write_all(&pid.to_le_bytes())?;
        }
    } else {
        for pid in output.doc_offset..end {
            pids.write_all(&i64::try_from(pid)?.to_le_bytes())?;
        }
    }
    pids.flush()?;

    let has_cap = codec.cap_codec.is_some();
    let cap_path = has_cap.then(|| stage.join(cap_scales_chunk_file(chunk)));
    let mut embedding_sum = vec![0.0f64; codec.dim];
    let (rows, unpruned_opt) = if let Some((pole_u1, prune_cfg)) = output.polar_prune {
        // Polar-Core Document Token Pruning: prune per document within this chunk
        // before writing final headers and encoding residuals.
        let mut pruned_doclens = Vec::with_capacity(documents);
        let mut kept_values: Vec<f16> = Vec::new();
        for block in blocks {
            let dtype = block.dtype();
            let mut block_row = 0usize;
            for &len_i64 in &block.doclens {
                let len = usize::try_from(len_i64)?;
                if len == 0 {
                    pruned_doclens.push(0i64);
                    continue;
                }
                let raw = block.read_rows(block_row, len)?;
                block_row += len;
                accumulate_f64_sum(dtype, &raw, codec.dim, &mut embedding_sum);
                let doc_f32 = decode_f32(dtype, &raw);
                if let Some(kept) = prune_document_tokens(&doc_f32, codec.dim, pole_u1, prune_cfg) {
                    pruned_doclens.push(i64::try_from(kept.len())?);
                    for j in kept {
                        let slice = &doc_f32[j * codec.dim..(j + 1) * codec.dim];
                        kept_values.extend(slice.iter().map(|&v| f16::from_f32(v)));
                    }
                } else {
                    pruned_doclens.push(len_i64);
                    kept_values.extend(doc_f32.into_iter().map(f16::from_f32));
                }
            }
        }
        let kept_rows = kept_values.len() / codec.dim;
        let mut codes = BufWriter::new(File::create(&paths[0])?);
        let mut residuals = BufWriter::new(File::create(&paths[1])?);
        let mut doclens = BufWriter::new(File::create(&paths[2])?);
        let mut cap_writer = match &cap_path {
            Some(path) => {
                let mut w = BufWriter::new(File::create(path)?);
                write_header(&mut w, Dtype::U8, &[kept_rows, 2])?;
                Some(w)
            },
            None => None,
        };
        write_header(&mut codes, Dtype::I64, &[kept_rows])?;
        write_header(&mut residuals, Dtype::U8, &[kept_rows, packed_dim])?;
        write_header(&mut doclens, Dtype::I64, &[documents])?;
        for &len in &pruned_doclens {
            doclens.write_all(&len.to_le_bytes())?;
        }
        let batch_elems = compression_batch_size
            .checked_mul(codec.dim)
            .context("Compression batch size overflow")?;
        for batch in kept_values.chunks(batch_elems) {
            let (batch_codes, encoded) = encoder.encode(batch, output.norms.is_some())?;
            for code in batch_codes {
                codes.write_all(&code.to_le_bytes())?;
            }
            residuals.write_all(&encoded.packed)?;
            if let Some(writer) = cap_writer.as_mut() {
                let scales = encoded
                    .cap_scales
                    .as_deref()
                    .context("CapCodec encoder did not produce cap_scales")?;
                writer.write_all(scales)?;
            }
            if let (Some(sink), Some(norms)) = (output.norms.as_mut(), encoded.norms) {
                for norm in norms {
                    sink.write_all(&norm.to_le_bytes())?;
                }
            }
        }
        for file in [&mut codes, &mut residuals, &mut doclens] {
            file.flush()?;
        }
        if let Some(mut writer) = cap_writer {
            writer.flush()?;
        }
        (kept_rows, Some(unpruned_rows))
    } else {
        let mut codes = BufWriter::new(File::create(&paths[0])?);
        let mut residuals = BufWriter::new(File::create(&paths[1])?);
        let mut doclens = BufWriter::new(File::create(&paths[2])?);
        let mut cap_writer = match &cap_path {
            Some(path) => {
                let mut w = BufWriter::new(File::create(path)?);
                write_header(&mut w, Dtype::U8, &[unpruned_rows, 2])?;
                Some(w)
            },
            None => None,
        };
        write_header(&mut codes, Dtype::I64, &[unpruned_rows])?;
        write_header(&mut residuals, Dtype::U8, &[unpruned_rows, packed_dim])?;
        write_header(&mut doclens, Dtype::I64, &[documents])?;
        for block in blocks {
            for &len in &block.doclens {
                doclens.write_all(&len.to_le_bytes())?;
            }
            let dtype = block.dtype();
            for bytes in block.batches(compression_batch_size)? {
                let bytes = bytes?;
                accumulate_f64_sum(dtype, &bytes, codec.dim, &mut embedding_sum);
                let values = decode_half_values(dtype, &bytes);
                let (batch_codes, encoded) = encoder.encode(&values, output.norms.is_some())?;
                for code in batch_codes {
                    codes.write_all(&code.to_le_bytes())?;
                }
                residuals.write_all(&encoded.packed)?;
                if let Some(writer) = cap_writer.as_mut() {
                    let scales = encoded
                        .cap_scales
                        .as_deref()
                        .context("CapCodec encoder did not produce cap_scales")?;
                    writer.write_all(scales)?;
                }
                if let (Some(sink), Some(norms)) = (output.norms.as_mut(), encoded.norms) {
                    for norm in norms {
                        sink.write_all(&norm.to_le_bytes())?;
                    }
                }
            }
        }
        for file in [&mut codes, &mut residuals, &mut doclens] {
            file.flush()?;
        }
        if let Some(mut writer) = cap_writer {
            writer.flush()?;
        }
        (unpruned_rows, None)
    };
    let metadata = ChunkMetadata {
        passage_offset: output.doc_offset,
        num_passages: documents,
        num_embeddings: rows,
        embedding_offset: output.row_offset,
        embedding_sum: (unpruned_rows > 0).then_some(embedding_sum),
        unpruned_embeddings: unpruned_opt,
    };
    metadata.commit(stage, &paths, cap_path.as_deref())?;
    Ok(metadata)
}

fn accumulate_f64_sum(dtype: Dtype, bytes: &[u8], dim: usize, sum: &mut [f64]) {
    if dim == 0 {
        return;
    }
    match dtype {
        Dtype::U8 => {
            for row in bytes.chunks_exact(dim) {
                for (acc, &v) in sum.iter_mut().zip(row) {
                    *acc += f64::from(v);
                }
            }
        },
        Dtype::I32 => {
            for row in bytes.chunks_exact(dim * 4) {
                for (acc, chunk) in sum.iter_mut().zip(row.chunks_exact(4)) {
                    *acc += f64::from(i32::from_ne_bytes(chunk.try_into().unwrap()));
                }
            }
        },
        Dtype::I64 => {
            for row in bytes.chunks_exact(dim * 8) {
                for (acc, chunk) in sum.iter_mut().zip(row.chunks_exact(8)) {
                    *acc += i64::from_ne_bytes(chunk.try_into().unwrap()) as f64;
                }
            }
        },
        Dtype::F16 => {
            for row in bytes.chunks_exact(dim * 2) {
                for (acc, chunk) in sum.iter_mut().zip(row.chunks_exact(2)) {
                    *acc += f64::from(f16::from_bits(u16::from_ne_bytes(chunk.try_into().unwrap())).to_f32());
                }
            }
        },
        Dtype::F32 => {
            for row in bytes.chunks_exact(dim * 4) {
                for (acc, chunk) in sum.iter_mut().zip(row.chunks_exact(4)) {
                    *acc += f64::from(f32::from_ne_bytes(chunk.try_into().unwrap()));
                }
            }
        },
        Dtype::F64 => {
            for row in bytes.chunks_exact(dim * 8) {
                for (acc, chunk) in sum.iter_mut().zip(row.chunks_exact(8)) {
                    *acc += f64::from_ne_bytes(chunk.try_into().unwrap());
                }
            }
        },
    }
}

fn decode_half_values(dtype: Dtype, bytes: &[u8]) -> Vec<f16> {
    match dtype {
        Dtype::U8 => bytes.iter().map(|&v| f16::from_f32(f32::from(v))).collect(),
        Dtype::I32 => bytes
            .chunks_exact(4)
            .map(|v| f16::from_f32(i32::from_ne_bytes(v.try_into().unwrap()) as f32))
            .collect(),
        Dtype::I64 => bytes
            .chunks_exact(8)
            .map(|v| f16::from_f32(i64::from_ne_bytes(v.try_into().unwrap()) as f32))
            .collect(),
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|v| f16::from_bits(u16::from_ne_bytes(v.try_into().unwrap())))
            .collect(),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|v| f16::from_f32(f32::from_ne_bytes(v.try_into().unwrap())))
            .collect(),
        Dtype::F64 => bytes
            .chunks_exact(8)
            .map(|v| f16::from_f64(f64::from_ne_bytes(v.try_into().unwrap())))
            .collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::OpenOptions;

    fn array(root: &Path, name: &str, dtype: Dtype, shape: &[usize], bytes: &[u8]) -> Result<()> {
        let mut file = File::create(root.join(name))?;
        write_header(&mut file, dtype, shape)?;
        file.write_all(bytes)?;
        Ok(())
    }

    fn fixture(root: &Path) -> Result<(PathBuf, PathBuf)> {
        let codec = root.join("codec");
        fs::create_dir(&codec)?;
        let metadata = IndexMetadata {
            num_chunks: 0,
            nbits: 2,
            num_partitions: 2,
            num_embeddings: 0,
            avg_doclen: 0.0,
            num_passages: 0,
            next_passage_id: 0,
            num_centroids: 2,
            dim: 8,
            created_at: String::new(),
            doc_mean_norm: None,
            angular_kmeans: false,
            polar_prune: None,
            cap_codec: None,
            residual_dim_scales: false,
        };
        metadata.save(&codec)?;
        let mut centers = [0f32; 16];
        centers[0] = 1.0;
        centers[9] = 1.0;
        array(
            &codec,
            "centroids.npy",
            Dtype::F32,
            &[2, 8],
            &centers.map(f32::to_le_bytes).concat(),
        )?;
        array(&codec, "bucket_weights.npy", Dtype::F32, &[4], &[0; 16])?;
        array(&codec, "bucket_cutoffs.npy", Dtype::F32, &[3], &[0; 12])?;
        array(&codec, "avg_residual.npy", Dtype::F32, &[8], &[0; 32])?;
        array(&codec, "cluster_threshold.npy", Dtype::F32, &[], &[0; 4])?;

        let mut embeddings = [0u8; 56];
        for row in 0..7 {
            embeddings[row * 8 + row % 2] = 1;
        }
        array(root, "docs.npy", Dtype::U8, &[7, 8], &embeddings)?;
        let doclens = [2i32, 1, 1, 2, 1];
        array(
            root,
            "docs.doclens.npy",
            Dtype::I32,
            &[5],
            &doclens.map(i32::to_le_bytes).concat(),
        )?;
        Ok((root.join("docs.npy"), codec.canonicalize()?))
    }

    #[test]
    fn resumes_after_a_damaged_payload_and_preserves_the_prefix() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let (embeddings, codec_index) = fixture(root)?;
        let output = root.join("resumed");
        fs::create_dir(&output)?;
        let options = FrozenBuildOptions {
            indexing_chunk_size: 2,
            compression_batch_size: 1,
            ..FrozenBuildOptions::default()
        };
        let source = NpyEmbeddingSource::open(&embeddings)?;
        let inputs = BuildInputs::new(&source, codec_index.clone(), &options, None, None)?;
        let stage = prepare_checkpoint(&output, &inputs, &source, options.device)?;
        let checkpoint = output.join(CHECKPOINT);
        fs::rename(stage.path(), &checkpoint)?;
        let codec = IndexMetadata::load(&codec_index)?;
        let mut encoder = Encoder::new(&codec, &checkpoint, options.device)?;
        let mut offsets = (0, 0);
        for (chunk, data) in source.chunk_ranges(2, 0)?.enumerate() {
            let metadata = write_chunk(
                &checkpoint,
                chunk,
                data?,
                &mut encoder,
                &codec,
                1,
                ChunkOutput::sequential(offsets.0, offsets.1),
            )?;
            offsets.0 += metadata.num_passages;
            offsets.1 += metadata.num_embeddings;
        }
        OpenOptions::new()
            .write(true)
            .open(checkpoint.join("1.residuals.npy"))?
            .set_len(6)?;
        let prefix_file = checkpoint.join("0.codes.npy");
        let timestamp = std::time::UNIX_EPOCH + std::time::Duration::from_secs(31);
        OpenOptions::new()
            .write(true)
            .open(&prefix_file)?
            .set_modified(timestamp)?;
        let original = fs::read(&prefix_file)?;

        let incompatible = FrozenBuildOptions {
            compression_batch_size: 2,
            ..options
        };
        let changed = resume_build_from_codec(&embeddings, &codec_index, &output, &incompatible);
        assert!(format!("{:#}", changed.unwrap_err()).contains("configuration changed"));
        let doclens = embeddings.with_extension("doclens.npy");
        let doclens_file = OpenOptions::new().write(true).open(doclens)?;
        let original_mtime = doclens_file.metadata()?.modified()?;
        doclens_file.set_modified(timestamp)?;
        let changed = resume_build_from_codec(&embeddings, &codec_index, &output, &options);
        assert!(format!("{:#}", changed.unwrap_err()).contains("Embedding source changed"));
        doclens_file.set_modified(original_mtime)?;

        let resumed = resume_build_from_codec(&embeddings, &codec_index, &output, &options)?;
        let clean = root.join("clean");
        build_from_codec(&embeddings, &codec_index, &clean, &options)?;
        assert_eq!(resumed.num_embeddings, 7);
        assert_eq!(resumed.num_passages, 5);
        assert_eq!(fs::read(output.join("0.codes.npy"))?, original);
        #[cfg(unix)]
        assert_eq!(
            fs::metadata(output.join("0.codes.npy"))?.modified()?,
            timestamp
        );
        assert_eq!(read_integer_vector(&output.join("2.passage_ids.npy"))?, [4]);
        for name in ["codes", "sizes", "offsets", "residuals"] {
            let name = format!("{name}.compacted.npy");
            assert_eq!(fs::read(output.join(&name))?, fs::read(clean.join(name))?);
        }
        assert!(!checkpoint.exists());
        Ok(())
    }
}
