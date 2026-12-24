use anyhow::{anyhow, Context, Result};
use memmap2::Mmap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tch::{Device, Kind, Tensor};

use crate::utils::types::{IndexMetadata, IndexShard, ShardedIndex, SharedIndexState};

use crate::storage::compacted::{residuals_path, CompactedLayout};
use crate::storage::npy::{Dtype, NpyHeader};
use crate::storage::posting_publish::read_guard;

fn tensor_kind(dtype: Dtype) -> Kind {
    match dtype {
        Dtype::U8 => Kind::Uint8,
        Dtype::I32 => Kind::Int,
        Dtype::I64 => Kind::Int64,
        Dtype::F16 => Kind::Half,
        Dtype::F32 => Kind::Float,
        Dtype::F64 => Kind::Double,
    }
}

/// Compute C-contiguous strides for a given shape.
fn compute_c_strides(shape: &[i64]) -> Vec<i64> {
    let mut strides = vec![1i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    strides
}

/// Index loader responsible for loading WARP index components from disk
pub struct IndexLoader {
    index_path: PathBuf,
    use_mmap: bool,
}

impl IndexLoader {
    /// Create a new index loader. Shard devices are specified later via
    /// `load_sharded(device_ratios, …)`.
    pub fn new(index_path: impl AsRef<Path>, use_mmap: bool) -> Result<Self> {
        let path = index_path.as_ref();

        if !path.exists() {
            return Err(anyhow!("Index path {:?} does not exist", path));
        }

        if !path.is_dir() {
            return Err(anyhow!("Index path {:?} is not a directory", path));
        }

        Ok(Self {
            index_path: path.to_path_buf(),
            use_mmap,
        })
    }

    /// Load a contiguous row slice from an NPY file into a tensor on
    /// `target_device`. Reads only the needed bytes from disk.
    fn load_tensor_npy_slice(
        &self,
        path: &Path,
        row_start: i64,
        row_count: i64,
        target_device: Device,
    ) -> Result<Tensor> {
        let mut file = File::open(path)
            .with_context(|| format!("Failed to open {:?} for slice read", path))?;
        let header = NpyHeader::read(&mut file).with_context(|| format!("Reading {:?}", path))?;
        let buf = header.read_rows(&mut file, row_start, row_count)?;
        let mut sliced_shape = header.shape;
        sliced_shape[0] = row_count;
        let cpu_tensor = Tensor::from_data_size(&buf, &sliced_shape, tensor_kind(header.dtype));
        Ok(cpu_tensor.to_device(target_device))
    }

    /// Memory-map a contiguous row slice from an NPY file (zero-copy, CPU only).
    ///
    /// # Safety
    /// The returned `Mmap` must outlive the tensor.
    fn load_tensor_mmap_slice(
        &self,
        path: &Path,
        row_start: i64,
        row_count: i64,
    ) -> Result<(Tensor, Mmap)> {
        let mut file = File::open(path)
            .with_context(|| format!("Failed to open {:?} for mmap slice", path))?;
        let header = NpyHeader::read(&mut file).with_context(|| format!("Reading {:?}", path))?;
        let range = header.row_range(row_start, row_count)?;
        anyhow::ensure!(
            range.start % header.dtype.element_size() == 0,
            "Misaligned NPY data in {:?}",
            path
        );
        let mmap =
            unsafe { Mmap::map(&file) }.with_context(|| format!("Failed to mmap {:?}", path))?;
        let data = mmap
            .get(usize::try_from(range.start)?..usize::try_from(range.end)?)
            .ok_or_else(|| anyhow!("NPY slice extends past the mapping: {:?}", path))?;
        let mut sliced_shape = header.shape;
        sliced_shape[0] = row_count;
        let strides = compute_c_strides(&sliced_shape);
        let tensor = unsafe {
            Tensor::from_blob(
                data.as_ptr(),
                &sliced_shape,
                &strides,
                tensor_kind(header.dtype),
                Device::Cpu,
            )
        };
        Ok((tensor, mmap))
    }

    /// Load a sharded index: shared state on `scoring_device`, per-shard
    /// data on each shard's device.
    pub fn load_sharded(
        &self,
        device_ratios: &[(Device, f64)],
        scoring_device: Device,
    ) -> Result<ShardedIndex> {
        let _publication = read_guard(&self.index_path)?;
        self.load_sharded_locked(device_ratios, scoring_device)
    }

    pub(crate) fn load_sharded_locked(
        &self,
        device_ratios: &[(Device, f64)],
        scoring_device: Device,
    ) -> Result<ShardedIndex> {
        let index_path = self.index_path.as_path();
        let layout = CompactedLayout::open_locked(index_path)?;

        // Shared small tensors — always Float32. The per-query ops (topk,
        // index_reduce, etc.) are faster in Float32 even on Blackwell; only
        // matmul benefits from FP16 Tensor Cores, but the einsum is <1% of
        // total search time so the trade-off isn't worth it.
        let bucket_weights = Tensor::read_npy(index_path.join("bucket_weights.npy"))
            .map_err(|e| anyhow!("bucket_weights: {}", e))?
            .to_kind(Kind::Float)
            .to_device(scoring_device);

        let centroids = Tensor::read_npy(index_path.join("centroids.npy"))
            .map_err(|e| anyhow!("centroids: {}", e))?
            .to_kind(Kind::Float)
            .to_device(scoring_device);

        let sizes_compacted = Tensor::from_slice(&layout.sizes);
        let boundaries = compute_shard_boundaries(&sizes_compacted, device_ratios)?;

        let mut shards = Vec::with_capacity(boundaries.len());
        for (device, start, end) in &boundaries {
            let start = *start;
            let end = *end;
            let num_centroids_shard = (end - start) as i64;

            let emb_start = layout.offsets[start];
            let emb_end = layout.offsets[end];
            let emb_count = emb_end - emb_start;

            let shard_sizes = sizes_compacted.narrow(0, start as i64, num_centroids_shard);
            let use_mmap = self.use_mmap && *device == Device::Cpu;

            let (pids, residuals, mmap_handles) = if emb_count == 0 {
                (
                    Tensor::zeros(&[0], (Kind::Int64, *device)),
                    Tensor::zeros(&[0, layout.packed_dim], (Kind::Uint8, *device)),
                    vec![],
                )
            } else if use_mmap {
                let (p, m1) =
                    self.load_tensor_mmap_slice(&layout.codes_path, emb_start, emb_count)?;
                let (r, m2) =
                    self.load_tensor_mmap_slice(&layout.residuals_path, emb_start, emb_count)?;
                (p, r, vec![m1, m2])
            } else {
                let p =
                    self.load_tensor_npy_slice(&layout.codes_path, emb_start, emb_count, *device)?;
                let r = self.load_tensor_npy_slice(
                    &layout.residuals_path,
                    emb_start,
                    emb_count,
                    *device,
                )?;
                (p, r, vec![])
            };

            let local_offsets: Vec<i64> = layout.offsets[start..=end]
                .iter()
                .map(|offset| offset - emb_start)
                .collect();
            let offsets = Tensor::from_slice(&local_offsets).to_device(*device);

            // Replicate bucket_weights on this shard's device so the
            // decompressor doesn't pay a cross-device `to_device` per call.
            let shard_bucket_weights = if *device == scoring_device {
                bucket_weights.shallow_clone()
            } else {
                bucket_weights.to_device(*device)
            };

            shards.push(IndexShard {
                centroid_start: start,
                centroid_end: end,
                device: *device,
                sizes_compacted: shard_sizes.to_device(*device),
                pids_compacted: pids,
                residuals_compacted: residuals,
                offsets_compacted: offsets,
                bucket_weights: shard_bucket_weights,
                _mmap_handles: Arc::new(mmap_handles),
            });
        }

        Ok(ShardedIndex::new(
            SharedIndexState {
                centroids,
                bucket_weights,
                sizes_compacted,
                metadata: layout.metadata,
                scoring_device,
            },
            shards,
        ))
    }
}

/// Compute per-shard centroid boundaries from device ratios.
///
/// Splits by **cumulative embedding count** so memory is proportional to ratio.
/// Returns `(device, start_centroid_inclusive, end_centroid_exclusive)` per shard.
fn compute_shard_boundaries(
    sizes: &Tensor,
    device_ratios: &[(Device, f64)],
) -> Result<Vec<(Device, usize, usize)>> {
    let num_centroids = sizes.size()[0] as usize;
    let total_embeddings: i64 = sizes.sum(Kind::Int64).int64_value(&[]);

    if num_centroids == 0 || total_embeddings == 0 || device_ratios.is_empty() {
        return Ok(device_ratios
            .iter()
            .map(|(d, _)| (*d, 0usize, 0usize))
            .collect());
    }

    // Normalize ratios to sum to 1.0
    let ratio_sum: f64 = device_ratios.iter().map(|(_, r)| r).sum();
    let ratios: Vec<(Device, f64)> = device_ratios
        .iter()
        .map(|(d, r)| (*d, r / ratio_sum))
        .collect();

    let cumsum = sizes.cumsum(0, Kind::Int64);
    let cumsum_vec: Vec<i64> = cumsum.try_into()?;

    let mut boundaries = Vec::with_capacity(ratios.len());
    let mut running_ratio = 0.0;
    let mut prev_end = 0usize;

    for (i, (device, ratio)) in ratios.iter().enumerate() {
        let start = prev_end;
        let is_last = i == ratios.len() - 1;

        if is_last {
            // Last shard gets everything remaining
            boundaries.push((*device, start, num_centroids));
        } else {
            running_ratio += ratio;
            let target = (running_ratio * total_embeddings as f64).ceil() as i64;
            // Find first centroid index where cumsum >= target
            let end = cumsum_vec
                .iter()
                .position(|&cs| cs >= target)
                .map(|idx| idx + 1) // position is 0-indexed, end is exclusive
                .unwrap_or(num_centroids);
            let end = end.max(start); // ensure end >= start
            boundaries.push((*device, start, end));
            prev_end = end;
        }
    }

    Ok(boundaries)
}

/// Estimate index memory usage by reading only metadata and NPY headers.
/// Returns a map of component name → size in bytes.
pub fn estimate_index_memory(index_path: &Path) -> Result<std::collections::HashMap<String, u64>> {
    let _publication = read_guard(index_path)?;
    let metadata = IndexMetadata::load(index_path)?;
    let mut result = std::collections::HashMap::new();

    let codes_path = index_path.join("codes.compacted.npy");
    let residuals_path = residuals_path(index_path);

    // Centroids: [num_centroids, dim] at float32 (4 bytes)
    let centroids_bytes = (metadata.num_centroids * metadata.dim * 4) as u64;
    result.insert("centroids".into(), centroids_bytes);

    for (name, path) in [
        ("bucket_weights", index_path.join("bucket_weights.npy")),
        ("pids", codes_path),
        ("residuals", residuals_path),
    ] {
        if path.exists() {
            result.insert(name.into(), NpyHeader::open(&path)?.data_len);
        }
    }

    // Sizes + offsets: small
    let sizes_bytes = (metadata.num_centroids * 8) as u64; // i64
    let offsets_bytes = ((metadata.num_centroids + 1) * 8) as u64;
    result.insert("sizes_and_offsets".into(), sizes_bytes + offsets_bytes);

    let total: u64 = result.values().sum();
    result.insert("total".into(), total);

    Ok(result)
}
