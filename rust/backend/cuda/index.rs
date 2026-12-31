//! CUDA-owned snapshots of the existing compacted index format.

use super::{
    refine::CudaPostingMap, CudaCentroidIndex, CudaPostingSizes, CudaRuntime, DenseKernel,
    PreparedPostingRanges, SelectionOptions,
};
use crate::storage::{
    cap_codec::{load_dim_scales, HouseholderTransform},
    compacted::{open_compacted_pids, CompactedLayout},
    metadata::IndexMetadata,
    npy::{read_floats, Dtype, NpyHeader},
    pole::load_or_estimate_pole,
    posting_publish::read_guard,
    tombstones::load_tombstones,
};
use anyhow::{ensure, Context, Result};
use cuda_core::{memory::memcpy_htod_async, DeviceBuffer, PinnedHostBuffer};
use std::collections::HashSet;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

const UPLOAD_BYTES: usize = 16 * 1024 * 1024;

pub struct CudaIndex {
    pub(super) runtime: CudaRuntime,
    pub(super) metadata: IndexMetadata,
    pub(super) centroids: CudaCentroidIndex,
    pub(super) sizes: CudaPostingSizes,
    pub(super) local_sizes: Option<CudaPostingSizes>,
    pub(super) local_cell_sizes: Vec<i64>,
    pub(super) pids: DeviceBuffer<u8>,
    pub(super) pid_width: u32,
    pub(super) residuals: DeviceBuffer<u8>,
    pub(super) cap_scales: Option<DeviceBuffer<u8>>,
    pub(super) cap_w_device: Option<DeviceBuffer<f32>>,
    pub(super) cap_sign: f32,
    pub(super) centroid_alphas: Option<DeviceBuffer<f32>>,
    pub(super) dim_scales: Option<DeviceBuffer<f32>>,
    pub(super) weights: DeviceBuffer<f32>,
    pub(super) deleted: HashSet<i64>,
    pub(super) pole_u1: Vec<f32>,
    #[cfg(feature = "native-python")]
    pub(super) pole_device: DeviceBuffer<f32>,
    pub(super) doc_mean_norm: f32,
    pub(super) document_ids: DocumentIds,
    pub(super) documents: DeviceDocumentIds,
    pub(super) posting_map: Mutex<Option<Arc<CudaPostingMap>>>,
}

/// Slot order follows unsigned-free, nonnegative passage ID order. Dense
/// indexes can address slots directly, while sparse IDs use a sorted table.
#[derive(Clone)]
pub(super) enum DocumentIds {
    Dense(u32),
    Sparse(Vec<i64>),
}

pub(super) struct DeviceDocumentIds {
    pub(super) count: u32,
    pub(super) sparse: Option<DeviceBuffer<i64>>,
}

impl DocumentIds {
    pub(super) fn load(layout: &CompactedLayout) -> Result<Self> {
        const READ_ROWS: i64 = 1 << 20;
        let rows = layout.metadata.num_embeddings;
        let (mut file, header) = open_compacted_pids(&layout.codes_path, rows)?;
        let dense_limit = layout
            .metadata
            .num_passages
            .max(1024)
            .saturating_mul(2)
            .min(u32::MAX as usize) as i64;
        let mut max_pid = -1;
        for start in (0..rows).step_by(READ_ROWS as usize) {
            let pids = header.read_integer_rows(&mut file, start, READ_ROWS.min(rows - start))?;
            max_pid = max_pid.max(pids.into_iter().max().unwrap_or(-1));
            if max_pid >= dense_limit {
                break;
            }
        }
        if max_pid < dense_limit {
            return Ok(Self::Dense(u32::try_from(max_pid + 1)?));
        }
        let mut distinct = HashSet::new();
        for start in (0..rows).step_by(READ_ROWS as usize) {
            let pids = header.read_integer_rows(&mut file, start, READ_ROWS.min(rows - start))?;
            distinct.extend(pids.into_iter().filter(|&pid| pid >= 0));
        }
        let mut ids = distinct.into_iter().collect::<Vec<_>>();
        ids.sort_unstable();
        Ok(Self::Sparse(ids))
    }

    fn upload(&self, runtime: &CudaRuntime) -> Result<DeviceDocumentIds> {
        let (count, sparse) = match self {
            Self::Dense(count) => (*count, None),
            Self::Sparse(ids) => (
                u32::try_from(ids.len()).context("CUDA index exceeds the document slot limit")?,
                Some(DeviceBuffer::from_host(&runtime.compute_stream, ids)?),
            ),
        };
        Ok(DeviceDocumentIds { count, sparse })
    }
}

impl DeviceDocumentIds {
    pub(super) fn pointer(&self) -> u64 {
        self.sparse.as_ref().map_or(0, DeviceBuffer::cu_deviceptr)
    }
}

impl CudaIndex {
    /// Load a coherent snapshot and keep its posting arrays resident. Large
    /// payloads pass through one reusable pinned host buffer.
    pub fn load(index_path: &Path, ordinal: usize) -> Result<Self> {
        let _publication = read_guard(index_path)?;
        let layout = CompactedLayout::open_locked(index_path)?;
        let documents = DocumentIds::load(&layout)?;
        Self::load_partition(
            index_path,
            &layout,
            &documents,
            0..layout.sizes.len(),
            ordinal,
        )
    }

    pub(super) fn load_partition(
        index_path: &Path,
        layout: &CompactedLayout,
        documents: &DocumentIds,
        cells: Range<usize>,
        ordinal: usize,
    ) -> Result<Self> {
        let metadata = layout.metadata.clone();
        let mut runtime = CudaRuntime::new(ordinal)?;
        let centroids = read_floats(
            &index_path.join("centroids.npy"),
            &[
                i64::try_from(metadata.num_centroids)?,
                i64::try_from(metadata.dim)?,
            ],
        )?;
        let (pole_u1, doc_mean_norm) = load_or_estimate_pole(
            index_path,
            &centroids,
            &layout.sizes,
            metadata.dim,
            metadata.doc_mean_norm,
        )?;
        #[cfg(feature = "native-python")]
        let pole_device = DeviceBuffer::from_host(&runtime.compute_stream, &pole_u1)?;
        let (cap_w_device, cap_sign, centroid_alphas) = if metadata.cap_codec.is_some() {
            let h = HouseholderTransform::from_pole(&pole_u1);
            let alphas = h.centroid_alphas(&centroids);
            let w_dev = DeviceBuffer::from_host(&runtime.compute_stream, &h.w)?;
            let a_dev = DeviceBuffer::from_host(&runtime.compute_stream, &alphas)?;
            (Some(w_dev), h.sign, Some(a_dev))
        } else {
            (None, 1.0f32, None)
        };
        let dim_scales = match load_dim_scales(index_path, metadata.dim, metadata.residual_dim_scales)? {
            Some(scales) => Some(DeviceBuffer::from_host(&runtime.compute_stream, &scales)?),
            None => None,
        };
        let centroids = runtime.upload_centroids(&centroids, metadata.dim)?;
        let sizes = runtime.upload_posting_sizes(&layout.sizes)?;
        let (local_sizes, local_cell_sizes) = if cells == (0..layout.sizes.len()) {
            (None, layout.sizes.clone())
        } else {
            let mut list_sizes = vec![0; layout.sizes.len()];
            list_sizes[cells.clone()].copy_from_slice(&layout.sizes[cells.clone()]);
            (Some(runtime.upload_posting_sizes(&list_sizes)?), list_sizes)
        };
        let weights = read_floats(
            &index_path.join("bucket_weights.npy"),
            &[1 << metadata.nbits],
        )?;
        let weights = DeviceBuffer::from_host(&runtime.compute_stream, &weights)?;

        let (mut pid_file, pid_header) =
            open_compacted_pids(&layout.codes_path, metadata.num_embeddings)?;
        let mut residual_file = File::open(&layout.residuals_path)?;
        let residual_header = NpyHeader::read(&mut residual_file)?;
        ensure!(
            residual_header.dtype == Dtype::U8
                && residual_header.shape == [metadata.num_embeddings, layout.packed_dim],
            "Compacted residual layout changed during load"
        );
        let start = layout.offsets[cells.start];
        let rows = layout.offsets[cells.end] - start;
        let pid_range = pid_header.row_range(start, rows)?;
        let residual_range = residual_header.row_range(start, rows)?;
        pid_file.seek(SeekFrom::Start(pid_range.start))?;
        residual_file.seek(SeekFrom::Start(residual_range.start))?;
        let pid_bytes = usize::try_from(pid_range.end - pid_range.start)?;
        let residual_bytes = usize::try_from(residual_range.end - residual_range.start)?;
        let staging = PinnedHostBuffer::zeroed(
            &runtime.context,
            UPLOAD_BYTES.min(pid_bytes.max(residual_bytes)),
        )?;
        let (pids, staging) = runtime
            .upload_payload(&mut pid_file, pid_bytes, staging)
            .context("Uploading compacted passage IDs")?;
        let (residuals, staging) = runtime
            .upload_payload(&mut residual_file, residual_bytes, staging)
            .context("Uploading packed residuals")?;
        let cap_scales = match &layout.cap_scales_path {
            Some(path) => {
                let mut cap_file = File::open(path)?;
                let cap_header = NpyHeader::read(&mut cap_file)?;
                ensure!(
                    cap_header.dtype == Dtype::U8
                        && cap_header.shape == [metadata.num_embeddings, 2],
                    "Compacted cap_scales layout changed during load"
                );
                let cap_range = cap_header.row_range(start, rows)?;
                cap_file.seek(SeekFrom::Start(cap_range.start))?;
                let cap_bytes = usize::try_from(cap_range.end - cap_range.start)?;
                let staging = if staging.len() < UPLOAD_BYTES.min(cap_bytes) {
                    PinnedHostBuffer::zeroed(&runtime.context, UPLOAD_BYTES.min(cap_bytes))?
                } else {
                    staging
                };
                let (buf, _) = runtime
                    .upload_payload(&mut cap_file, cap_bytes, staging)
                    .context("Uploading compacted cap_scales")?;
                Some(buf)
            },
            None => None,
        };
        let deleted = load_tombstones(index_path)?;
        let device_documents = documents.upload(&runtime)?;
        Ok(Self {
            runtime,
            metadata,
            centroids,
            sizes,
            local_sizes,
            local_cell_sizes,
            pids,
            pid_width: u32::try_from(pid_header.dtype.element_size())?,
            residuals,
            cap_scales,
            cap_w_device,
            cap_sign,
            centroid_alphas,
            dim_scales,
            weights,
            deleted,
            pole_u1,
            #[cfg(feature = "native-python")]
            pole_device,
            doc_mean_norm,
            document_ids: documents.clone(),
            documents: device_documents,
            posting_map: Mutex::new(None),
        })
    }

    pub(crate) fn posting_map(&self) -> Result<Arc<CudaPostingMap>> {
        self.posting_map_with_scale(None)
    }

    pub(crate) fn posting_map_with_scale(
        &self,
        scale_override: Option<(f32, f32)>,
    ) -> Result<Arc<CudaPostingMap>> {
        let mut guard = self
            .posting_map
            .lock()
            .map_err(|_| anyhow::anyhow!("CUDA posting map lock poisoned"))?;
        if let Some(map) = guard.as_ref() {
            return Ok(Arc::clone(map));
        }
        let built = Arc::new(CudaPostingMap::build(self, scale_override)?);
        *guard = Some(Arc::clone(&built));
        Ok(built)
    }

    #[cfg(feature = "native-python")]
    pub(super) fn has_posting_map(&self) -> bool {
        self.posting_map
            .lock()
            .ok()
            .is_some_and(|guard| guard.is_some())
    }

    #[cfg(feature = "native-python")]
    pub(super) fn sample_inv_norms(&self) -> Result<Vec<f32>> {
        CudaPostingMap::sample_inv_norms(self)
    }

    pub fn posting_map_bytes(&self) -> usize {
        self.posting_map
            .lock()
            .ok()
            .and_then(|guard| guard.as_ref().map(|map| map.resident_bytes()))
            .unwrap_or(0)
    }

    pub fn metadata(&self) -> &IndexMetadata {
        &self.metadata
    }

    pub fn pole_u1(&self) -> &[f32] {
        &self.pole_u1
    }

    pub fn doc_mean_norm(&self) -> f32 {
        self.doc_mean_norm
    }

    pub fn ordinal(&self) -> usize {
        self.runtime.ordinal()
    }

    #[cfg(feature = "native-python")]
    pub(crate) fn runtime(&self) -> &CudaRuntime {
        &self.runtime
    }

    pub fn pid_width(&self) -> u32 {
        self.pid_width
    }

    pub fn posting_bytes(&self) -> usize {
        self.pids.len()
            + self.residuals.len()
            + self.cap_scales.as_ref().map_or(0, DeviceBuffer::len)
    }

    pub fn resident_bytes(&self) -> usize {
        self.posting_bytes()
            + self.centroids.centroids.num_bytes()
            + self.weights.num_bytes()
            + self.cap_w_device.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self
                .centroid_alphas
                .as_ref()
                .map_or(0, DeviceBuffer::num_bytes)
            + self.dim_scales.as_ref().map_or(0, DeviceBuffer::num_bytes)
            + self.sizes.offsets.num_bytes()
            + self.metadata.num_centroids * size_of::<i64>()
            + self
                .documents
                .sparse
                .as_ref()
                .map_or(0, DeviceBuffer::num_bytes)
            + self.posting_map_bytes()
    }

    /// Prepare posting ranges from the saved centroid and offset tables.
    pub fn prepare_ranges(
        &mut self,
        queries: &[f32],
        tokens_per_query: usize,
        options: SelectionOptions,
    ) -> Result<PreparedPostingRanges> {
        self.runtime.prepare_posting_ranges(
            &self.centroids,
            &self.sizes,
            queries,
            tokens_per_query,
            DenseKernel::Tile32x64,
            options,
        )
    }
}

impl CudaRuntime {
    fn upload_payload(
        &self,
        file: &mut File,
        bytes: usize,
        mut staging: PinnedHostBuffer<u8>,
    ) -> Result<(DeviceBuffer<u8>, PinnedHostBuffer<u8>)> {
        let stream = &self.compute_stream;
        // SAFETY: every byte becomes initialized by a copy on this stream
        // before any consumer can read the returned buffer.
        let device = unsafe { DeviceBuffer::<u8>::uninitialized_async(stream, bytes)? };
        let block = staging.len().max(1);
        for start in (0..bytes).step_by(block) {
            let count = block.min(bytes - start);
            file.read_exact(&mut staging.as_mut_slice()[..count])?;
            let address = device
                .cu_deviceptr()
                .checked_add(u64::try_from(start)?)
                .context("Device upload address overflow")?;
            // SAFETY: both checked ranges cover count bytes. Wait before
            // reusing or releasing the page-locked source and destination.
            let submitted =
                unsafe { memcpy_htod_async(address, staging.as_ptr(), count, stream.cu_stream()) };
            if let Err(error) = stream.synchronize() {
                std::mem::forget((device, staging));
                return Err(error.into());
            }
            submitted?;
        }
        Ok((device, staging))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::npy::write_header;
    use std::io::Write;

    #[test]
    #[ignore = "requires a CUDA 13-compatible NVIDIA GPU"]
    fn loads_both_pid_widths_and_preferred_residuals() -> Result<()> {
        for pid_dtype in [Dtype::I32, Dtype::I64] {
            let dir = tempfile::tempdir()?;
            let path = dir.path();
            let rows = UPLOAD_BYTES / 4 + 11;
            let metadata = IndexMetadata {
                num_chunks: 0,
                nbits: 4,
                num_partitions: 2,
                num_embeddings: rows as i64,
                avg_doclen: rows as f64,
                num_passages: 1,
                next_passage_id: 1,
                num_centroids: 2,
                dim: 8,
                created_at: String::new(),
                doc_mean_norm: None,
                angular_kmeans: false,
                polar_prune: None,
                cap_codec: None,
                residual_dim_scales: false,
            };
            metadata.save(path)?;
            let write = |name, dtype, shape: &[usize], bytes: &[u8]| -> Result<()> {
                let mut file = File::create(path.join(name))?;
                write_header(&mut file, dtype, shape)?;
                file.write_all(bytes)?;
                Ok(())
            };
            let mut centroids = [0.0f32; 16];
            centroids[0] = 1.0;
            centroids[9] = 1.0;
            write(
                "centroids.npy",
                Dtype::F32,
                &[2, 8],
                &centroids.map(f32::to_le_bytes).concat(),
            )?;
            write("bucket_weights.npy", Dtype::F32, &[16], &[0; 64])?;
            write(
                "sizes.compacted.npy",
                Dtype::I64,
                &[2],
                &[0i64, rows as i64].map(i64::to_le_bytes).concat(),
            )?;
            let width = usize::try_from(pid_dtype.element_size())?;
            let mut pids = vec![0; rows * width];
            pids[rows * width - width] = 0x2a;
            write("codes.compacted.npy", pid_dtype, &[rows], &pids)?;
            let mut residuals = vec![0; rows * 4];
            residuals[rows * 4 - 1] = 0xba;
            write(
                "residuals.repacked.compacted.npy",
                Dtype::U8,
                &[rows, 4],
                &residuals,
            )?;
            let mut index = CudaIndex::load(path, 0)?;
            assert_eq!(index.pid_width() as usize, width);
            assert_eq!(index.posting_bytes(), pids.len() + residuals.len());
            assert_eq!(index.pids.to_host_vec(&index.runtime.compute_stream)?, pids);
            assert_eq!(
                index.residuals.to_host_vec(&index.runtime.compute_stream)?,
                residuals
            );
            let ranges = index.prepare_ranges(
                &centroids[8..],
                1,
                SelectionOptions {
                    bound: 2,
                    nprobe: 1,
                    t_prime: 5,
                    threshold: 0.4,
                },
            )?;
            assert_eq!(ranges.totals, [rows as i64]);
            assert_eq!(ranges.tile_ends, [rows.div_ceil(256) as i64]);
        }
        Ok(())
    }
}
