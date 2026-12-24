use anyhow::{ensure, Context, Result};
use half::f16;
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::Path;
use tch::{Device, Kind, Tensor};

use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    encoding::{packed_width, ResidualEncoder},
};
use crate::storage::chunk::{chunk_files, ChunkMetadata};
use crate::storage::npy::read_integer_vector;
use crate::storage::sync_dir;
use crate::utils::maybe_progress;

/// Data from a single chunk, used for coalescing during add.
pub struct ChunkData {
    pub codes: Tensor,
    pub residuals: Tensor,
    pub doclens: Vec<i64>,
    pub pids: Vec<i64>,
}

/// Read the lightweight chunk files (codes, residuals, doclens, passage IDs).
pub fn read_chunk_data(index_path: &Path, chunk_idx: usize) -> Result<ChunkData> {
    let codes = Tensor::read_npy(index_path.join(format!("{}.codes.npy", chunk_idx)))?
        .to_device(tch::Device::Cpu);
    let residuals = Tensor::read_npy(index_path.join(format!("{}.residuals.npy", chunk_idx)))?
        .to_device(tch::Device::Cpu);
    let doclens: Vec<i64> =
        Tensor::read_npy(index_path.join(format!("doclens.{}.npy", chunk_idx)))?
            .to_device(tch::Device::Cpu)
            .to_kind(Kind::Int64)
            .try_into()?;
    let pids: Vec<i64> =
        Tensor::read_npy(index_path.join(format!("{}.passage_ids.npy", chunk_idx)))?
            .to_device(tch::Device::Cpu)
            .to_kind(Kind::Int64)
            .try_into()?;
    Ok(ChunkData {
        codes,
        residuals,
        doclens,
        pids,
    })
}

use crate::index::source::EmbeddingSource;
use crate::utils::residual_codec::ResidualCodec;
use crate::utils::types::IndexPlan;

pub const CHUNK_SIZE: usize = 256;
pub const EMB_BATCH_SIZE: i64 = 1 << 15;
pub const CODE_BATCH_SIZE: i64 = 1 << 20;

const BIT_WEIGHTS: [i64; 8] = [128, 64, 32, 16, 8, 4, 2, 1];

pub struct EncodeResult {
    pub chunk_stats: Vec<ChunkStats>,
    pub total_embeddings: i64,
    pub global_centroid_counts: Tensor,
    /// Per-embedding L2 residual norms (only populated when `collect_norms` is true).
    pub residual_norms: Option<Vec<f32>>,
}

pub struct ChunkStats {
    pub embedding_offset: usize,
    pub num_embeddings: usize,
}

pub fn encode_chunks(
    plan: &IndexPlan,
    source: &mut dyn EmbeddingSource,
    centroids: &Tensor,
    codec: &ResidualCodec,
    index_path: &Path,
    device: Device,
    embedding_dim: u32,
    passage_ids: Option<&[i64]>,
    start_chunk_idx: usize,
    chunk_size: usize,
    compression_batch_size: i64,
    resume: bool,
    show_progress: bool,
) -> Result<EncodeResult> {
    encode_chunks_inner(
        plan,
        source,
        centroids,
        codec,
        index_path,
        device,
        embedding_dim,
        passage_ids,
        start_chunk_idx,
        chunk_size,
        compression_batch_size,
        resume,
        false,
        show_progress,
    )
}

/// Like `encode_chunks` but also returns per-embedding residual norms.
pub fn encode_chunks_with_norms(
    plan: &IndexPlan,
    source: &mut dyn EmbeddingSource,
    centroids: &Tensor,
    codec: &ResidualCodec,
    index_path: &Path,
    device: Device,
    embedding_dim: u32,
    passage_ids: Option<&[i64]>,
    start_chunk_idx: usize,
    chunk_size: usize,
    compression_batch_size: i64,
    resume: bool,
    show_progress: bool,
) -> Result<EncodeResult> {
    encode_chunks_inner(
        plan,
        source,
        centroids,
        codec,
        index_path,
        device,
        embedding_dim,
        passage_ids,
        start_chunk_idx,
        chunk_size,
        compression_batch_size,
        resume,
        true,
        show_progress,
    )
}

fn encode_chunks_inner(
    plan: &IndexPlan,
    source: &mut dyn EmbeddingSource,
    centroids: &Tensor,
    codec: &ResidualCodec,
    index_path: &Path,
    device: Device,
    embedding_dim: u32,
    passage_ids: Option<&[i64]>,
    start_chunk_idx: usize,
    chunk_size: usize,
    compression_batch_size: i64,
    resume: bool,
    collect_norms: bool,
    show_progress: bool,
) -> Result<EncodeResult> {
    if let Some(pids) = passage_ids {
        anyhow::ensure!(
            pids.len() == source.num_docs(),
            "passage_ids length ({}) must match source num_docs ({})",
            pids.len(),
            source.num_docs()
        );
    }

    let num_centroids = centroids.size()[0] as usize;
    ensure!(chunk_size > 0, "indexing_chunk_size must be positive");
    ensure!(compression_batch_size > 0, "compression_batch_size must be positive");
    let mut global_counts = Tensor::zeros(&[num_centroids as i64], (Kind::Int64, Device::Cpu));
    let mut all_norms: Vec<f32> = Vec::new();

    let end_chunk = start_chunk_idx.checked_add(plan.num_chunks).context("Chunk index overflow")?;
    let dim = usize::try_from(embedding_dim)?;
    let packed_dim = i64::try_from(packed_width(dim, plan.nbits)?)?;
    let bucket_cutoffs = codec.bucket_cutoffs.as_ref().context("Encoding requires bucket cutoffs")?.contiguous();
    let assignment = CentroidAssignment::new(&codec.centroids, device)?;
    let native_requested = std::env::var("XTR_WARP_NATIVE_ENCODER").as_deref() == Ok("1");
    let native_encoder = if native_requested && device == Device::Cpu {
        Some(ResidualEncoder::new(
            dim,
            plan.nbits,
            codec.centroids.f_reshape([-1])?.try_into()?,
            (&bucket_cutoffs).try_into()?,
        )?)
    } else {
        None
    };
    #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
    let cuda_encoder = match device {
        Device::Cuda(ordinal) if native_requested => {
            use crate::backend::cuda::{
                legacy_encoding::NativeCudaResidualEncoder, legacy_runtime::NativeDeviceRuntime,
            };
            let own_runtime;
            let runtime = match &assignment {
                CentroidAssignment::Cuda(assigner) => assigner.runtime(),
                _ => {
                    own_runtime = NativeDeviceRuntime::new(ordinal)?;
                    &own_runtime
                }
            };
            Some(NativeCudaResidualEncoder::new(runtime, plan.nbits, &codec.centroids, &bucket_cutoffs)?)
        }
        _ => None,
    };
    let CompletedPrefix {
        mut chunk_stats,
        mut passage_offset,
        mut current_emb_offset,
    } = if resume {
        restore_completed_prefix(
            index_path,
            start_chunk_idx..end_chunk,
            source.num_docs(),
            chunk_size,
            packed_dim,
            passage_ids,
        )?
    } else {
        CompletedPrefix::default()
    };
    let completed_chunks = chunk_stats.len();
    let mut total_embeddings = i64::try_from(current_emb_offset)?;
    // Remove suffix markers before any payload is rewritten. A second
    // interruption can only leave markers for the new contiguous prefix.
    discard_chunk_markers(index_path, start_chunk_idx + completed_chunks..end_chunk)?;

    let bar = maybe_progress(show_progress, plan.num_chunks as u64, "Encoding chunks");
    bar.set_position(completed_chunks as u64);

    let chunk_iter = source.chunk_iter_from(chunk_size, passage_offset)?;
    for (local_chk_idx, chunk) in chunk_iter.enumerate() {
        let chk_idx = start_chunk_idx + completed_chunks + local_chk_idx;
        let chunk = chunk?;
        let chk_doclens = chunk.doclens;
        let chk_embs_vec = chunk.embeddings;
        // Keep the complete source chunk on CPU. Only one bounded token batch
        // and one distance/residual working set live on the accelerator.
        let chk_embs_tensor = Tensor::cat(&chk_embs_vec, 0).to_kind(Kind::Half);
        total_embeddings += chk_embs_tensor.size()[0];

        let mut chk_codes_list: Vec<Tensor> = Vec::new();
        let mut chk_res_list: Vec<Tensor> = Vec::new();

        for emb_batch_cpu in chk_embs_tensor.split(compression_batch_size, 0) {
            let emb_batch = emb_batch_cpu.to_device(device);
            let code_batch = assignment.assign(&emb_batch)?;
            #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
            if let Some(encoder) = &cuda_encoder {
                let (packed, norms) = encoder.encode(&emb_batch, &code_batch, collect_norms)?;
                chk_codes_list.push(code_batch.to_device(Device::Cpu));
                chk_res_list.push(packed.to_device(Device::Cpu));
                if let Some(norms) = norms {
                    let norms: Vec<f32> = norms.to_device(Device::Cpu).try_into()?;
                    all_norms.extend(norms);
                }
                continue;
            }

            let codes_cpu = code_batch.to_device(Device::Cpu);
            if let Some(encoder) = &native_encoder {
                let embeddings: Vec<f16> = emb_batch_cpu.f_reshape([-1])?.try_into()?;
                let codes: Vec<i64> = (&codes_cpu).try_into()?;
                let encoded = encoder.encode(&embeddings, &codes, collect_norms)?;
                let packed = Tensor::from_slice(&encoded.packed)
                    .reshape([codes_cpu.size()[0], packed_dim]);
                chk_res_list.push(packed);
                chk_codes_list.push(codes_cpu);
                if let Some(norms) = encoded.norms {
                    all_norms.extend(norms);
                }
                continue;
            }
            chk_codes_list.push(codes_cpu);

            let mut recon_centroids_batches: Vec<Tensor> = Vec::new();
            for sub_code_batch in code_batch.split(CODE_BATCH_SIZE, 0) {
                recon_centroids_batches.push(codec.centroids.index_select(0, &sub_code_batch));
            }
            let recon_centroids = Tensor::cat(&recon_centroids_batches, 0);

            let mut res_batch = &emb_batch - &recon_centroids;

            if collect_norms {
                let norms = res_batch
                    .to_kind(Kind::Float)
                    .norm_scalaropt_dim(2, &[1], false)
                    .to_device(Device::Cpu);
                let norms_vec: Vec<f32> = norms.try_into()?;
                all_norms.extend(norms_vec);
            }

            res_batch = Tensor::bucketize(&res_batch, &bucket_cutoffs, true, false);

            let mut res_shape = res_batch.size();
            res_shape.push(plan.nbits as i64);
            res_batch = res_batch.unsqueeze(-1).expand(&res_shape, false);
            res_batch = res_batch.bitwise_right_shift(&codec.arange_bits);
            let ones = Tensor::ones_like(&res_batch).to_device(device);
            res_batch = res_batch.bitwise_and_tensor(&ones);

            let res_flat = res_batch.flatten(0, -1);

            let res_packed = packbits(&res_flat);

            let shape = [res_batch.size()[0], packed_dim];
            chk_res_list.push(res_packed.reshape(&shape).to_device(Device::Cpu));
        }

        let chk_codes = Tensor::cat(&chk_codes_list, 0);
        let chk_residuals = Tensor::cat(&chk_res_list, 0);
        let chunk_num_embeddings = chk_codes.size()[0] as usize;

        let chunk_counts = chk_codes.bincount::<Tensor>(None, num_centroids as i64);
        global_counts = &global_counts + &chunk_counts;

        let paths = chunk_files(chk_idx).map(|name| index_path.join(name));
        chk_codes.to_device(Device::Cpu).write_npy(&paths[0])?;
        chk_residuals.to_device(Device::Cpu).write_npy(&paths[1])?;
        Tensor::from_slice(&chk_doclens).write_npy(&paths[2])?;

        // Write explicit passage IDs for this chunk.
        let chunk_pids: Vec<i64> = if let Some(pids) = passage_ids {
            pids[passage_offset..passage_offset + chk_doclens.len()].to_vec()
        } else {
            (passage_offset as i64..(passage_offset + chk_doclens.len()) as i64).collect()
        };
        Tensor::from_slice(&chunk_pids).write_npy(&paths[3])?;

        let metadata = ChunkMetadata {
            passage_offset,
            num_passages: chk_doclens.len(),
            num_embeddings: chunk_num_embeddings,
            embedding_offset: current_emb_offset,
        };
        // Flush the payloads before writing the marker, then make the
        // directory entries durable together.
        for path in &paths[..4] {
            OpenOptions::new().write(true).open(path)?.sync_all()?;
        }
        let metadata_tmp = paths[4].with_extension("json.tmp");
        {
            let mut writer = BufWriter::new(File::create(&metadata_tmp)?);
            serde_json::to_writer(&mut writer, &metadata)?;
            writer.flush()?;
            writer.get_ref().sync_all()?;
        }
        fs::rename(metadata_tmp, &paths[4])?;
        sync_dir(index_path)?;

        chunk_stats.push(ChunkStats {
            embedding_offset: current_emb_offset,
            num_embeddings: chunk_num_embeddings,
        });
        current_emb_offset += chunk_num_embeddings;
        passage_offset += chk_doclens.len();

        bar.inc(1);
        if show_progress
            && ((completed_chunks + local_chk_idx + 1) % 10 == 0
                || completed_chunks + local_chk_idx + 1 == plan.num_chunks)
        {
            eprintln!(
                "Encoded chunk {}/{} ({} token embeddings total)",
                completed_chunks + local_chk_idx + 1,
                plan.num_chunks,
                total_embeddings
            );
        }
    }

    bar.finish_and_clear();

    Ok(EncodeResult {
        chunk_stats,
        total_embeddings,
        global_centroid_counts: global_counts,
        residual_norms: if collect_norms { Some(all_norms) } else { None },
    })
}

#[derive(Default)]
struct CompletedPrefix {
    chunk_stats: Vec<ChunkStats>,
    passage_offset: usize,
    current_emb_offset: usize,
}

fn restore_completed_prefix(
    index_path: &Path,
    chunks: std::ops::Range<usize>,
    num_docs: usize,
    chunk_size: usize,
    packed_dim: i64,
    passage_ids: Option<&[i64]>,
) -> Result<CompletedPrefix> {
    let mut prefix = CompletedPrefix::default();
    for chunk in chunks {
        let paths = chunk_files(chunk).map(|name| index_path.join(name));
        let Ok(metadata) = ChunkMetadata::load(&paths[4]) else {
            break;
        };
        let expected_docs = chunk_size.min(num_docs - prefix.passage_offset);
        ensure!(
            metadata.passage_offset == prefix.passage_offset
                && metadata.embedding_offset == prefix.current_emb_offset
                && metadata.num_passages == expected_docs
                && expected_docs > 0,
            "chunk {chunk} is not a contiguous resume checkpoint"
        );
        if metadata.validate_payloads(&paths[..4], packed_dim).is_err() {
            break;
        }
        let end = prefix.passage_offset + expected_docs;
        let pids = read_integer_vector(&paths[3])?;
        let matches_pids = if let Some(passage_ids) = passage_ids {
            pids == passage_ids[prefix.passage_offset..end]
        } else {
            pids.iter().copied().eq(i64::try_from(prefix.passage_offset)?..i64::try_from(end)?)
        };
        if !matches_pids {
            break;
        }
        prefix.chunk_stats.push(ChunkStats {
            embedding_offset: metadata.embedding_offset,
            num_embeddings: metadata.num_embeddings,
        });
        prefix.passage_offset = end;
        prefix.current_emb_offset = prefix.current_emb_offset.checked_add(metadata.num_embeddings)
            .context("Embedding offset overflow")?;
    }
    Ok(prefix)
}

pub(super) fn discard_chunk_markers(index_path: &Path, chunks: std::ops::Range<usize>) -> Result<()> {
    let mut removed = false;
    for chunk in chunks.rev() {
        let path = index_path.join(format!("{chunk}.metadata.json"));
        match fs::remove_file(path) {
            Ok(()) => removed = true,
            Err(err) if err.kind() == ErrorKind::NotFound => (),
            Err(err) => return Err(err.into()),
        }
    }
    if removed {
        sync_dir(index_path)?;
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum AssignmentBackend {
    #[default]
    Torch,
    NativeCpu,
    NativeCuda,
}

impl AssignmentBackend {
    pub(super) fn select(device: Device) -> Self {
        if std::env::var("XTR_WARP_NATIVE_ASSIGNMENT").as_deref() != Ok("1") {
            return Self::Torch;
        }
        match device {
            Device::Cpu => Self::NativeCpu,
            #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
            Device::Cuda(_) => Self::NativeCuda,
            _ => Self::Torch,
        }
    }
}

pub(super) enum CentroidAssignment<'a> {
    Torch(&'a Tensor),
    Cpu(CpuCentroidAssigner),
    #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
    Cuda(crate::backend::cuda::legacy_assignment::NativeCudaCentroidAssigner),
}

impl<'a> CentroidAssignment<'a> {
    pub(super) fn new(centroids: &'a Tensor, device: Device) -> Result<Self> {
        match AssignmentBackend::select(device) {
            AssignmentBackend::Torch => Ok(Self::Torch(centroids)),
            AssignmentBackend::NativeCpu => {
                let shape = centroids.size();
                ensure!(shape.len() == 2, "Invalid assignment centroid layout");
                let dim = usize::try_from(shape[1])?;
                let values: Vec<f16> = centroids.f_reshape([-1])?.try_into()?;
                let max_threads = std::thread::available_parallelism().map_or(1, |count| count.get());
                let threads = usize::try_from(tch::get_num_threads().max(1))?.min(max_threads);
                Ok(Self::Cpu(CpuCentroidAssigner::new(dim, &values, threads)?))
            }
            AssignmentBackend::NativeCuda => {
                #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
                if let Device::Cuda(ordinal) = device {
                    return Ok(Self::Cuda(
                        crate::backend::cuda::legacy_assignment::NativeCudaCentroidAssigner::new(
                            ordinal, centroids,
                        )?,
                    ));
                }
                anyhow::bail!("Native assignment requires a CUDA device and adapter");
            }
        }
    }

    pub(super) fn assign(&self, embeddings: &Tensor) -> Result<Tensor> {
        match self {
            Self::Torch(centroids) => Ok(compress_into_codes(embeddings, centroids)),
            Self::Cpu(assignment) => {
                let values: Vec<f16> = embeddings.f_reshape([-1])?.try_into()?;
                let codes = assignment.assign(&values)?;
                Ok(Tensor::from_slice(&codes))
            }
            #[cfg(all(feature = "cuda", xtr_has_cuda_shim))]
            Self::Cuda(assignment) => assignment.assign(embeddings),
        }
    }
}

pub fn compress_into_codes(embs: &Tensor, centroids: &Tensor) -> Tensor {
    let embs = embs.to_kind(Kind::Half);
    let centroids = centroids.to_kind(Kind::Half);
    let mut codes = Vec::new();
    let batch_sz = (1 << 29) / centroids.size()[0] as i64;
    for mut emb_batch in embs.split(batch_sz, 0) {
        codes.push(centroids.matmul(&emb_batch.t_()).argmax(0, false));
    }
    Tensor::cat(&codes, 0)
}

pub fn packbits(res: &Tensor) -> Tensor {
    let bits_mat = res.reshape(&[-1, 8]);
    let weights = Tensor::from_slice(&BIT_WEIGHTS)
        .to_device(res.device())
        .to_kind(Kind::Float);
    let packed = bits_mat
        .to_kind(Kind::Float)
        .matmul(&weights)
        .to_kind(Kind::Uint8);
    packed
}
