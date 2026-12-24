use anyhow::{Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use tch::{Device, IndexOp, Kind, Tensor};

use crate::index::compact::build_partial_compacted;
use crate::storage::chunk::{chunk_files, ChunkMetadata};
use crate::storage::compaction_merge::prepare_incremental_postings;
use crate::storage::posting_publish::{new_stage, IndexWriter, MaintenanceFiles};
use crate::storage::tombstones::load_tombstones;
use crate::index::encode::{
    encode_chunks, encode_chunks_with_norms, read_chunk_data, ChunkData, CHUNK_SIZE,
};
use crate::index::source::EmbeddingSource;
use crate::utils::residual_codec::ResidualCodec;
use crate::utils::types::{AddResult, CompactStats, IndexMetadata, IndexPlan};

/// Threshold below which we append to the last chunk instead of creating a new one.
const COALESCE_THRESHOLD: usize = 2_000;

/// Add new documents to an existing index.
///
/// Encodes new embeddings as new chunk files, then incrementally merges them
/// into the compacted search structures. Call `compact_standalone` later to
/// physically reclaim space from any prior deletes.
pub fn add_to_index(
    embeddings: &mut dyn EmbeddingSource,
    index_path: &Path,
    device: Device,
    show_progress: bool,
) -> Result<AddResult> {
    let writer = IndexWriter::lock(index_path)?;
    let meta = IndexMetadata::load(index_path)?;
    let num_new_docs = embeddings.num_docs();
    if num_new_docs == 0 {
        return Ok(AddResult {
            new_passage_ids: Vec::new(),
            residual_norms: Vec::new(),
            embedding_dim: meta.dim,
        });
    }
    let next_pid = meta.next_passage_id;
    let new_watermark = next_pid.checked_add(i64::try_from(num_new_docs)?)
        .context("Passage ID watermark overflow")?;
    let new_passage_ids: Vec<i64> = (next_pid..new_watermark).collect();
    let codec = load_codec_from_disk(index_path, meta.nbits, device)?;
    let (start_chunk_idx, coalesce) = should_coalesce(index_path, &meta)?;
    let stage = new_stage(index_path)?;

    let new_num_chunks = (num_new_docs as f64 / CHUNK_SIZE as f64).ceil().max(1.0) as usize;
    let plan = IndexPlan {
        n_docs: num_new_docs,
        num_chunks: new_num_chunks,
        avg_doc_len: 0.0,
        est_total_embs: 0,
        nbits: meta.nbits,
    };

    let encode_result = encode_chunks_with_norms(
        &plan,
        embeddings,
        &codec.centroids,
        &codec,
        stage.path(),
        device,
        meta.dim as u32,
        Some(&new_passage_ids),
        start_chunk_idx,
        CHUNK_SIZE,
        crate::index::encode::EMB_BATCH_SIZE,
        false,
        show_progress,
    )?;

    let total_chunks = start_chunk_idx + encode_result.chunk_stats.len();
    if coalesce {
        let old = read_chunk_data(index_path, start_chunk_idx)?;
        prepend_chunk_data(stage.path(), start_chunk_idx, total_chunks, &old)?;
    }
    let residual_dim = (meta.dim * meta.nbits as usize) / 8;

    // Incremental merge: only process NEW embeddings, merge into existing compacted.
    // When coalescing, the chunk at start_chunk_idx contains both old and new data,
    // so we filter to only include the new passage IDs.
    let new_pids_set: HashSet<i64> = new_passage_ids.iter().copied().collect();
    let partial = build_partial_compacted(
        stage.path(),
        start_chunk_idx,
        total_chunks,
        meta.num_centroids,
        residual_dim,
        &HashSet::new(), // no tombstones to exclude from new data
        Some(&new_pids_set),
    )?;

    let prepared = prepare_incremental_postings(
        index_path,
        stage,
        &partial,
        &HashSet::new(),
        meta.num_centroids,
        residual_dim,
    )?;
    let updated = metadata_from_stats(
        &meta,
        prepared.stats(),
        total_chunks,
        new_watermark,
    );
    prepared.publish(&writer, Some(&updated), MaintenanceFiles {
        incremental_start: Some(start_chunk_idx),
        ..MaintenanceFiles::default()
    })?;

    Ok(AddResult {
        new_passage_ids,
        residual_norms: encode_result.residual_norms.unwrap_or_default(),
        embedding_dim: meta.dim,
    })
}

/// Update documents in-place: new embeddings, same passage IDs.
///
/// Encodes new data with the original IDs and replaces their compacted rows.
/// The old source rows remain until `compact_standalone` resolves the latest
/// occurrence of each PID and physically removes superseded rows.
pub fn update_in_index(
    passage_ids: &[i64],
    embeddings: &mut dyn EmbeddingSource,
    index_path: &Path,
    device: Device,
    show_progress: bool,
) -> Result<()> {
    anyhow::ensure!(
        passage_ids.len() == embeddings.num_docs(),
        "passage_ids length ({}) must match number of documents ({})",
        passage_ids.len(),
        embeddings.num_docs()
    );

    if passage_ids.is_empty() {
        return Ok(());
    }

    let writer = IndexWriter::lock(index_path)?;
    let meta = IndexMetadata::load(index_path)?;

    let updated_pids_set: HashSet<i64> = passage_ids.iter().copied().collect();
    anyhow::ensure!(
        updated_pids_set.len() == passage_ids.len(),
        "passage_ids must be unique when updating documents"
    );

    let codec = load_codec_from_disk(index_path, meta.nbits, device)?;

    let num_new_docs = embeddings.num_docs();
    let new_num_chunks = (num_new_docs as f64 / CHUNK_SIZE as f64).ceil().max(1.0) as usize;
    let plan = IndexPlan {
        n_docs: num_new_docs,
        num_chunks: new_num_chunks,
        avg_doc_len: 0.0,
        est_total_embs: 0,
        nbits: meta.nbits,
    };

    let stage = new_stage(index_path)?;
    let encode_result = encode_chunks(
        &plan,
        embeddings,
        &codec.centroids,
        &codec,
        stage.path(),
        device,
        meta.dim as u32,
        Some(passage_ids),
        meta.num_chunks,
        CHUNK_SIZE,
        crate::index::encode::EMB_BATCH_SIZE,
        false,
        show_progress,
    )?;

    // Incremental merge: only process the new chunks, same as add_to_index.
    let total_chunks = meta.num_chunks + encode_result.chunk_stats.len();
    let residual_dim = (meta.dim * meta.nbits as usize) / 8;

    let partial = build_partial_compacted(
        stage.path(),
        meta.num_chunks, // start from the first new chunk
        total_chunks,
        meta.num_centroids,
        residual_dim,
        &HashSet::new(),
        Some(&updated_pids_set),
    )?;

    // Remove old entries for updated PIDs from compacted, then merge new ones in.
    // We do this by rebuilding: remove old PIDs + merge new data.
    let prepared = prepare_incremental_postings(
        index_path,
        stage,
        &partial,
        &updated_pids_set,
        meta.num_centroids,
        residual_dim,
    )?;
    // The watermark is unchanged because the PIDs already exist.
    let updated = metadata_from_stats(&meta, prepared.stats(), total_chunks, meta.next_passage_id);
    let tombstones = load_tombstones(index_path)?;
    prepared.publish(&writer, Some(&updated), MaintenanceFiles {
        incremental_start: Some(meta.num_chunks),
        clear_tombstones: passage_ids.iter().copied().filter(|pid| tombstones.contains(pid)).collect(),
        ..MaintenanceFiles::default()
    })?;

    Ok(())
}

/// Rebuild the compacted index excluding tombstoned passages.
///
/// Rewrites chunk files to remove deleted data, prunes empty centroids,
/// rebuilds compacted structures, and recalibrates the cluster threshold.
/// Single-pass: no redundant recompaction.
pub fn compact_standalone(index_path: &Path, _device: Device, show_progress: bool) -> Result<()> {
    let mut bar = None;
    let result = crate::indexing::maintenance::compact_with_progress(index_path, |chunks| {
        let bar = bar.get_or_insert_with(|| {
            crate::utils::maybe_progress(show_progress, (chunks as u64).saturating_mul(2), "Compacting")
        });
        bar.inc(1);
    });
    if let Some(bar) = bar {
        bar.finish_and_clear();
    }
    result
}

/// Append new centroids to the codebook and extend compacted structures.
///
/// Called from Python after K-means on outlier embeddings produces new centroids.
pub fn append_centroids(index_path: &Path, new_centroids: &Tensor) -> Result<()> {
    let k_new = new_centroids.size()[0];
    if k_new == 0 {
        return Ok(());
    }

    let _writer = IndexWriter::lock(index_path)?;

    // Append to centroids.npy
    let old_centroids = Tensor::read_npy(index_path.join("centroids.npy"))?.to_device(Device::Cpu);
    let combined = Tensor::cat(
        &[
            old_centroids,
            new_centroids.to_device(Device::Cpu).to_kind(Kind::Half),
        ],
        0,
    );
    combined.write_npy(index_path.join("centroids.npy"))?;

    // Extend sizes.compacted with zeros
    let old_sizes =
        Tensor::read_npy(index_path.join("sizes.compacted.npy"))?.to_device(Device::Cpu);
    let ext = Tensor::zeros(&[k_new], (old_sizes.kind(), Device::Cpu));
    Tensor::cat(&[old_sizes, ext], 0).write_npy(index_path.join("sizes.compacted.npy"))?;

    // Extend offsets.compacted: new entries equal to old total
    let old_offsets =
        Tensor::read_npy(index_path.join("offsets.compacted.npy"))?.to_device(Device::Cpu);
    let total = old_offsets.i(-1).int64_value(&[]);
    let ext_offsets = Tensor::full(&[k_new], total, (old_offsets.kind(), Device::Cpu));
    Tensor::cat(&[old_offsets, ext_offsets], 0)
        .write_npy(index_path.join("offsets.compacted.npy"))?;

    // Update metadata
    let mut meta = IndexMetadata::load(index_path)?;
    meta.num_centroids += k_new as usize;
    meta.save(index_path)?;

    Ok(())
}

// ── Helpers ──

/// Decide whether the new data should be coalesced into the last existing chunk.
fn should_coalesce(index_path: &Path, meta: &IndexMetadata) -> Result<(usize, bool)> {
    if meta.num_chunks == 0 {
        return Ok((0, false));
    }
    let last_idx = meta.num_chunks - 1;
    let meta_path = index_path.join(format!("{}.metadata.json", last_idx));
    if !meta_path.exists() {
        return Ok((meta.num_chunks, false));
    }
    let f = std::fs::File::open(&meta_path)?;
    let chunk_meta: serde_json::Value = serde_json::from_reader(std::io::BufReader::new(f))?;
    let num_passages = chunk_meta
        .get("num_passages")
        .and_then(|v| v.as_u64())
        .unwrap_or(COALESCE_THRESHOLD as u64 + 1) as usize;
    if num_passages < COALESCE_THRESHOLD {
        Ok((last_idx, true))
    } else {
        Ok((meta.num_chunks, false))
    }
}

/// Prepend the old tail chunk and adjust the staged chunk offsets.
fn prepend_chunk_data(
    stage: &Path,
    first_chunk: usize,
    end_chunk: usize,
    old: &ChunkData,
) -> Result<()> {
    let new = read_chunk_data(stage, first_chunk)?;
    let paths = chunk_files(first_chunk).map(|name| stage.join(name));
    Tensor::cat(&[&old.codes, &new.codes], 0).write_npy(&paths[0])?;
    Tensor::cat(&[&old.residuals, &new.residuals], 0).write_npy(&paths[1])?;
    let doclens: Vec<i64> = old.doclens.iter().chain(&new.doclens).copied().collect();
    let pids: Vec<i64> = old.pids.iter().chain(&new.pids).copied().collect();
    Tensor::from_slice(&doclens).write_npy(&paths[2])?;
    Tensor::from_slice(&pids).write_npy(&paths[3])?;

    let old_rows = usize::try_from(old.codes.size()[0])?;
    for chunk in first_chunk..end_chunk {
        let path = stage.join(format!("{chunk}.metadata.json"));
        let mut metadata = ChunkMetadata::load(&path)?;
        if chunk == first_chunk {
            metadata.num_passages = doclens.len();
            metadata.num_embeddings = metadata.num_embeddings.checked_add(old_rows)
                .context("Coalesced chunk row count overflow")?;
        } else {
            metadata.passage_offset = metadata.passage_offset.checked_add(old.doclens.len())
                .context("Coalesced chunk passage offset overflow")?;
            metadata.embedding_offset = metadata.embedding_offset.checked_add(old_rows)
                .context("Coalesced chunk row offset overflow")?;
        }
        let mut file = BufWriter::new(File::create(path)?);
        serde_json::to_writer(&mut file, &metadata)?;
        file.flush()?;
    }
    Ok(())
}

/// Derive index metadata from compaction stats.
fn metadata_from_stats(
    meta: &IndexMetadata,
    stats: &CompactStats,
    num_chunks: usize,
    next_pid: i64,
) -> IndexMetadata {
    IndexMetadata {
        num_chunks,
        nbits: meta.nbits,
        num_partitions: meta.num_partitions,
        num_embeddings: stats.total_embeddings,
        avg_doclen: if stats.num_active_passages > 0 {
            stats.total_embeddings as f64 / stats.num_active_passages as f64
        } else {
            0.0
        },
        num_passages: stats.num_active_passages,
        next_passage_id: next_pid,
        num_centroids: meta.num_centroids,
        dim: meta.dim,
        created_at: meta.created_at.clone(),
    }
}

/// Load the residual codec from existing index files on disk.
fn load_codec_from_disk(index_path: &Path, nbits: u8, device: Device) -> Result<ResidualCodec> {
    let centroids = Tensor::read_npy(index_path.join("centroids.npy"))?
        .to_device(device)
        .to_kind(Kind::Half);
    let avg_residual = Tensor::read_npy(index_path.join("avg_residual.npy"))?.to_device(device);
    let bucket_cutoffs = Tensor::read_npy(index_path.join("bucket_cutoffs.npy"))?.to_device(device);
    let bucket_weights = Tensor::read_npy(index_path.join("bucket_weights.npy"))?.to_device(device);

    ResidualCodec::load(
        nbits,
        centroids,
        avg_residual,
        Some(bucket_cutoffs),
        Some(bucket_weights),
        device,
    )
}
