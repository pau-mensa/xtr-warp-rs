use anyhow::Result;
use std::collections::HashSet;
use std::fs::File;
use std::path::Path;
use tch::{Device, Kind, Tensor};

use crate::backend::cpu::codec_stats;
use crate::storage::npy::{Dtype, NpyHeader};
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

/// Remove centroids with zero embeddings from the codebook and chunk files.
///
/// Determines which centroids are actually used by scanning chunk codes
/// directly (not relying on compacted sizes, which may be stale).
/// Returns the new centroid count, or `None` if no centroids were pruned.
pub(super) fn prune_empty_centroids(
    index_path: &Path,
    stage_path: &Path,
    num_chunks: usize,
    device: Device,
) -> Result<Option<usize>> {
    let centroids = Tensor::read_npy(index_path.join("centroids.npy"))?.to_device(Device::Cpu);
    let old_count = centroids.size()[0] as usize;

    // Scan chunk codes to find which centroids are actually used
    let mut used = vec![false; old_count];
    for chunk_idx in 0..num_chunks {
        let codes_path = stage_path.join(format!("{}.codes.npy", chunk_idx));
        if !codes_path.exists() {
            continue;
        }
        let codes: Vec<i64> = Tensor::read_npy(&codes_path)?
            .to_device(Device::Cpu)
            .to_kind(Kind::Int64)
            .try_into()?;
        for &c in &codes {
            used[c as usize] = true;
        }
    }

    let empty_count = used.iter().filter(|&&u| !u).count();
    if empty_count == 0 {
        return Ok(None);
    }

    // Build old->new renumbering map
    let mut old_to_new = vec![-1i64; old_count];
    let mut keep_indices: Vec<i64> = Vec::new();
    let mut new_id = 0i64;
    for (old_id, &is_used) in used.iter().enumerate() {
        if is_used {
            old_to_new[old_id] = new_id;
            keep_indices.push(old_id as i64);
            new_id += 1;
        }
    }
    let new_num_centroids = new_id as usize;

    // Rewrite centroids.npy
    let keep_tensor = Tensor::from_slice(&keep_indices);
    let new_centroids = centroids.index_select(0, &keep_tensor);
    new_centroids.write_npy(stage_path.join("centroids.npy"))?;

    // Rewrite chunk codes with renumbered centroid IDs
    let remap_tensor = Tensor::from_slice(&old_to_new).to_device(device);
    for chunk_idx in 0..num_chunks {
        let codes_path = stage_path.join(format!("{}.codes.npy", chunk_idx));
        if !codes_path.exists() {
            continue;
        }
        let codes = Tensor::read_npy(&codes_path)?
            .to_device(device)
            .to_kind(Kind::Int64);
        let new_codes = remap_tensor.index_select(0, &codes);
        // An unchanged staged chunk may be a hard link to the live chunk.
        std::fs::remove_file(&codes_path)?;
        new_codes.to_device(Device::Cpu).write_npy(&codes_path)?;
    }

    Ok(Some(new_num_centroids))
}

/// Recompute codec statistics from current index data.
///
/// Samples up to 50 000 embeddings, decompresses their quantized residuals
/// via bucket weights, and recomputes:
/// - `cluster_threshold.npy`: 75th percentile of residual L2 norms
/// - `avg_residual.npy`: per-dimension mean absolute residual
pub(super) fn recalibrate_threshold(
    index_path: &Path,
    stage_path: &Path,
    num_chunks: usize,
    nbits: u8,
    dim: usize,
    device: Device,
) -> Result<bool> {
    let bucket_weights_path = index_path.join("bucket_weights.npy");
    if !bucket_weights_path.exists() {
        return Ok(false);
    }
    let bucket_weights = Tensor::read_npy(&bucket_weights_path)?
        .to_device(device)
        .to_kind(Kind::Float);

    anyhow::ensure!(matches!(nbits, 2 | 4), "Unsupported residual width");
    let values_per_byte = 8 / usize::from(nbits);
    anyhow::ensure!(dim > 0 && dim % values_per_byte == 0, "Invalid residual dimension");
    let width = i64::try_from(dim / values_per_byte)?;
    let max_sample = 50_000i64;
    let mut all_approx: Vec<Tensor> = Vec::new();
    let mut total_sampled = 0i64;

    for chunk_idx in 0..num_chunks {
        if total_sampled >= max_sample {
            break;
        }

        let res_path = stage_path.join(format!("{}.residuals.npy", chunk_idx));
        if !res_path.exists() {
            continue;
        }
        let mut file = File::open(&res_path)?;
        let header = NpyHeader::read(&mut file)?;
        let [rows, packed_dim] = header.shape[..] else {
            anyhow::bail!("Invalid packed residual shape in chunk {chunk_idx}");
        };
        anyhow::ensure!(
            header.dtype == Dtype::U8 && packed_dim == width,
            "Invalid packed residual layout in chunk {chunk_idx}"
        );
        let take = (max_sample - total_sampled).min(rows);
        if take == 0 {
            continue;
        }
        let bytes = header.read_rows(&mut file, 0, take)?;
        let sample = Tensor::f_from_data_size(&bytes, &[take, width], Kind::Uint8)?.to_device(device);

        let bucket_indices = unpack_residuals(&sample, nbits, dim as i64);
        let approx = bucket_weights
            .index_select(0, &bucket_indices.flatten(0, -1).to_kind(Kind::Int64))
            .reshape([take, dim as i64]);
        all_approx.push(approx.to_device(Device::Cpu));
        total_sampled += take;
    }

    if total_sampled == 0 {
        return Ok(false);
    }

    let all_residuals = Tensor::cat(&all_approx, 0); // [total_sampled, dim]

    // Cluster threshold: 75th percentile of L2 norms
    let norms = all_residuals.norm_scalaropt_dim(2, &[1], false);
    let threshold = if codec_stats::enabled() {
        let mut norms: Vec<f32> = norms.try_into()?;
        Tensor::from(codec_stats::nearest_rank_75(&mut norms)?)
    } else {
        let n = norms.size()[0];
        norms.kthvalue(n - n / 4, 0, false).0
    };
    threshold
        .to_device(Device::Cpu)
        .write_npy(stage_path.join("cluster_threshold.npy"))?;

    // Average residual: per-dimension mean absolute value
    let avg_residual = all_residuals
        .abs()
        .mean_dim(Some(&[0i64][..]), false, Kind::Float);
    avg_residual
        .to_device(Device::Cpu)
        .write_npy(stage_path.join("avg_residual.npy"))?;

    Ok(true)
}

/// Unpack quantized residuals from packed bytes back to bucket indices.
///
/// Input: `[N, dim * nbits / 8]` uint8 tensor.
/// Output: `[N, dim]` int64 tensor with values in `[0, 2^nbits)`.
fn unpack_residuals(packed: &Tensor, nbits: u8, dim: i64) -> Tensor {
    let n = packed.size()[0];
    let device = packed.device();

    // Expand each byte into 8 bits
    let shifts = Tensor::from_slice(&[7i64, 6, 5, 4, 3, 2, 1, 0]).to_device(device);
    let bits = packed
        .to_kind(Kind::Int64)
        .unsqueeze(-1)
        .bitwise_right_shift(&shifts)
        .bitwise_and_tensor(&Tensor::ones(&[1], (Kind::Int64, device)));
    // bits: [N, bytes_per_row, 8]

    let total_bits = dim * nbits as i64;
    let bits_flat = bits.reshape([n, total_bits]);
    // bits_flat: [N, dim * nbits]

    // Group into nbits-wide chunks and combine: bucket = sum(bit_k * 2^k)
    let bits_grouped = bits_flat.reshape([n, dim, nbits as i64]);
    let powers: Vec<i64> = (0..nbits).map(|i| 1i64 << i).collect();
    let powers_tensor = Tensor::from_slice(&powers).to_device(device);
    (&bits_grouped * &powers_tensor).sum_dim_intlist(-1, false, Kind::Int64)
}
