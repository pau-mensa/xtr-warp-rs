//! Torch-independent indexing from a saved residual codec.

use crate::backend::cpu::{
    assignment::CpuCentroidAssigner,
    encoding::{packed_width, ResidualEncoder},
};
use crate::storage::{
    chunk::{chunk_files, ChunkMetadata},
    compaction::{prepare_postings, CompactionOptions, DEFAULT_PARTITION_BYTES},
    embedding_source::{EmbeddingRows, NpyEmbeddingSource},
    metadata::IndexMetadata,
    npy::{read_floats, write_header, Dtype},
    posting_publish::{new_stage, read_guard, IndexWriter, MaintenanceFiles},
};
use anyhow::{ensure, Context, Result};
use chrono::Utc;
use half::f16;
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Clone, Copy)]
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
}

impl Default for FrozenBuildOptions {
    fn default() -> Self {
        Self {
            device: BuildDevice::Cpu { num_threads: 1 },
            indexing_chunk_size: 256,
            compression_batch_size: 32_768,
            partition_bytes: DEFAULT_PARTITION_BYTES,
        }
    }
}

enum Encoder {
    Cpu(CpuCentroidAssigner, ResidualEncoder),
    #[cfg(feature = "cuda")]
    Cuda(
        crate::backend::cuda::CudaCentroidAssigner,
        crate::backend::cuda::CudaResidualEncoder,
    ),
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
        match device {
            BuildDevice::Cpu { num_threads } => Ok(Self::Cpu(
                CpuCentroidAssigner::new(codec.dim, &centroids, num_threads)?,
                ResidualEncoder::new(codec.dim, codec.nbits, centroids, cutoffs)?,
            )),
            #[cfg(feature = "cuda")]
            BuildDevice::Cuda { ordinal } => Ok(Self::Cuda(
                crate::backend::cuda::CudaCentroidAssigner::new(ordinal, codec.dim, &centroids)?,
                crate::backend::cuda::CudaResidualEncoder::new(
                    ordinal,
                    codec.dim,
                    codec.nbits,
                    &centroids,
                    &cutoffs,
                )?,
            )),
        }
    }

    fn encode(&mut self, values: &[f16]) -> Result<(Vec<i64>, Vec<u8>)> {
        let (codes, residuals) = match self {
            Self::Cpu(assignment, encoder) => {
                let codes = assignment.assign(values)?;
                let encoded = encoder.encode(values, &codes, false)?;
                (codes, encoded.packed)
            },
            #[cfg(feature = "cuda")]
            Self::Cuda(assignment, encoder) => {
                let codes = assignment.assign(values)?;
                let encoded = encoder.encode(values, &codes, false)?;
                (codes, encoded.packed)
            },
        };
        Ok((codes, residuals))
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
    let source = NpyEmbeddingSource::open(embeddings_path)?;
    ensure!(source.num_docs() > 0, "No embeddings provided");
    fs::create_dir_all(index_path)?;
    ensure!(
        fs::canonicalize(codec_index)? != fs::canonicalize(index_path)?,
        "Output and codec index must differ"
    );

    // Snapshot the saved codec before taking the output writer lock.
    let stage = new_stage(index_path)?;
    let stage_path = stage.path().to_path_buf();
    let codec = {
        let _publication = read_guard(codec_index)?;
        let metadata = IndexMetadata::load(codec_index)?;
        for name in [
            "centroids.npy",
            "bucket_weights.npy",
            "bucket_cutoffs.npy",
            "avg_residual.npy",
            "cluster_threshold.npy",
        ] {
            fs::copy(codec_index.join(name), stage_path.join(name))
                .with_context(|| format!("Copying saved codec {name}"))?;
        }
        metadata
    };
    packed_width(codec.dim, codec.nbits)?;
    let writer = IndexWriter::lock(index_path)?;
    for item in fs::read_dir(index_path)? {
        let item = item?;
        let name = item.file_name();
        let name = name.to_string_lossy();
        ensure!(
            name == ".compaction.lock"
                || (name.starts_with(".compaction-") && item.file_type()?.is_dir()),
            "Output index directory already contains {}",
            item.path().display()
        );
    }

    let mut encoder = Encoder::new(&codec, &stage_path, options.device)?;
    let mut doc_offset = 0usize;
    let mut row_offset = 0usize;
    let mut num_chunks = 0;
    for (chunk, blocks) in source.chunks(options.indexing_chunk_size, 0)?.enumerate() {
        let stats = write_chunk(
            &stage_path,
            chunk,
            blocks?,
            &mut encoder,
            &codec,
            options.compression_batch_size,
            (doc_offset, row_offset),
        )?;
        doc_offset = doc_offset
            .checked_add(stats.num_passages)
            .context("Document offset overflow")?;
        row_offset = row_offset
            .checked_add(stats.num_embeddings)
            .context("Embedding offset overflow")?;
        num_chunks += 1;
    }
    drop(encoder);
    ensure!(
        doc_offset == source.num_docs(),
        "Embedding source document count changed"
    );
    let prepared = prepare_postings(
        &stage_path,
        stage,
        &CompactionOptions {
            num_chunks,
            num_centroids: codec.num_centroids,
            dim: codec.dim,
            nbits: usize::from(codec.nbits),
            partition_bytes: options.partition_bytes,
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
        created_at: Utc::now().to_rfc3339(),
    };
    prepared.publish(
        &writer,
        Some(&metadata),
        MaintenanceFiles {
            incremental_start: Some(0),
            publish_codec: true,
            ..MaintenanceFiles::default()
        },
    )?;
    Ok(metadata)
}

fn write_chunk(
    stage: &Path,
    chunk: usize,
    blocks: Vec<EmbeddingRows>,
    encoder: &mut Encoder,
    codec: &IndexMetadata,
    compression_batch_size: usize,
    (doc_offset, row_offset): (usize, usize),
) -> Result<ChunkMetadata> {
    let packed_dim = packed_width(codec.dim, codec.nbits)?;
    let dim = i64::try_from(codec.dim)?;
    let mut documents = 0usize;
    let mut rows = 0usize;
    for block in &blocks {
        ensure!(
            block.shape[1] == dim,
            "Embedding dimension does not match the saved codec"
        );
        documents = documents
            .checked_add(block.doclens.len())
            .context("Document count overflow")?;
        rows = rows
            .checked_add(usize::try_from(block.shape[0])?)
            .context("Embedding count overflow")?;
    }
    let paths = chunk_files(chunk).map(|name| stage.join(name));
    let mut codes = BufWriter::new(File::create(&paths[0])?);
    let mut residuals = BufWriter::new(File::create(&paths[1])?);
    let mut doclens = BufWriter::new(File::create(&paths[2])?);
    let mut pids = BufWriter::new(File::create(&paths[3])?);
    write_header(&mut codes, Dtype::I64, &[rows])?;
    write_header(&mut residuals, Dtype::U8, &[rows, packed_dim])?;
    write_header(&mut doclens, Dtype::I64, &[documents])?;
    write_header(&mut pids, Dtype::I64, &[documents])?;

    for pid in doc_offset
        ..doc_offset
            .checked_add(documents)
            .context("Passage ID overflow")?
    {
        pids.write_all(&i64::try_from(pid)?.to_le_bytes())?;
    }
    for block in blocks {
        for len in block.doclens {
            doclens.write_all(&len.to_le_bytes())?;
        }
        let bytes_per_batch = compression_batch_size
            .checked_mul(codec.dim)
            .and_then(|len| len.checked_mul(block.dtype.element_size() as usize))
            .context("Compression batch size overflow")?;
        for bytes in block.bytes.chunks(bytes_per_batch) {
            let values = decode_half_values(block.dtype, bytes);
            let (batch_codes, packed) = encoder.encode(&values)?;
            for code in batch_codes {
                codes.write_all(&code.to_le_bytes())?;
            }
            residuals.write_all(&packed)?;
        }
    }
    for file in [&mut codes, &mut residuals, &mut doclens, &mut pids] {
        file.flush()?;
    }
    let metadata = ChunkMetadata {
        passage_offset: doc_offset,
        num_passages: documents,
        num_embeddings: rows,
        embedding_offset: row_offset,
    };
    let mut file = BufWriter::new(File::create(&paths[4])?);
    serde_json::to_writer(&mut file, &metadata)?;
    file.flush()?;
    Ok(metadata)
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
