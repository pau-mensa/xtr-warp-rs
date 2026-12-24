use anyhow::Result;
use std::collections::HashSet;
use std::path::Path;
use tch::Device;

use crate::storage::compaction::{
    prepare_postings, CompactionOptions, PreparedPostings, DEFAULT_PARTITION_BYTES,
};
use crate::storage::posting_publish::{new_stage, IndexWriter, MaintenanceFiles};
use crate::storage::compaction_merge::merge_postings;
pub use crate::storage::compaction_merge::{build_partial_compacted, PartialCompacted};
use crate::utils::maybe_progress;
use crate::utils::types::CompactStats;

/// Compact all chunks into the compacted layout, excluding tombstoned passage IDs.
///
/// Two-pass counting sort: first counts per-centroid embeddings (excluding deleted),
/// then places surviving embeddings into the compacted layout.
/// Pass `&HashSet::new()` for `deleted_pids` when no filtering is needed.
pub fn compact_index(
    index_path: &Path,
    num_chunks: usize,
    num_centroids: usize,
    embedding_dim: usize,
    nbits: usize,
    _device: Device,
    deleted_pids: &HashSet<i64>,
    show_progress: bool,
) -> Result<CompactStats> {
    let writer = IndexWriter::lock(index_path)?;
    prepare_compacted_index(
        index_path,
        new_stage(index_path)?,
        num_chunks,
        num_centroids,
        embedding_dim,
        nbits,
        deleted_pids,
        show_progress,
    )?
    .publish(&writer, None, MaintenanceFiles::default())
}

pub(super) fn prepare_compacted_index(
    chunk_path: &Path,
    stage: tempfile::TempDir,
    num_chunks: usize,
    num_centroids: usize,
    embedding_dim: usize,
    nbits: usize,
    deleted_pids: &HashSet<i64>,
    show_progress: bool,
) -> Result<PreparedPostings> {
    let bar = maybe_progress(show_progress, (num_chunks as u64).saturating_mul(2), "Compacting");
    let result = prepare_postings(chunk_path, stage, &CompactionOptions {
        num_chunks,
        num_centroids,
        dim: embedding_dim,
        nbits,
        partition_bytes: DEFAULT_PARTITION_BYTES,
    }, deleted_pids, || bar.inc(1));
    bar.finish_and_clear();
    result
}

/// Append newly encoded postings to each centroid.
pub fn merge_compacted_incremental(
    index_path: &Path,
    partial: &PartialCompacted,
    num_centroids: usize,
    residual_dim: usize,
    device: Device,
) -> Result<CompactStats> {
    remove_and_merge_compacted(
        index_path, partial, &HashSet::new(), num_centroids, residual_dim, device,
    )
}

/// Remove postings for the supplied PIDs, then append newly encoded postings.
pub fn remove_and_merge_compacted(
    index_path: &Path,
    partial: &PartialCompacted,
    pids_to_remove: &HashSet<i64>,
    num_centroids: usize,
    residual_dim: usize,
    _device: Device,
) -> Result<CompactStats> {
    merge_postings(index_path, partial, pids_to_remove, num_centroids, residual_dim)
}
