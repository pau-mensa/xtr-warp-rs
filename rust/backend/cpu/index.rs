//! Owned compacted posting buffers for the native CPU engine.

use super::dense::{CentroidLayout, CentroidTable};
use super::posting_map::CpuPostingMap;
use crate::storage::{
    cap_codec::{load_dim_scales, HouseholderTransform},
    compacted::{open_compacted_pids, CompactedLayout},
    metadata::IndexMetadata,
    npy::{read_floats, Dtype, NpyHeader},
    pole::load_or_estimate_pole,
    tombstones::load_tombstones,
};
use anyhow::{ensure, Result};
use memmap2::{Mmap, MmapOptions};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct CpuIndex {
    pub(super) metadata: IndexMetadata,
    pub(super) offsets: Vec<usize>,
    pub(super) packed_dim: usize,
    pub(super) centroids: CentroidTable,
    pub(super) weights: Vec<f32>,
    pub(super) pids: PidRows,
    pub(super) residuals: PostingBytes,
    pub(super) cap_scales: Option<PostingBytes>,
    pub(super) cap_householder: Option<HouseholderTransform>,
    pub(super) centroid_alphas: Option<Vec<f32>>,
    pub(super) dim_scales: Option<Vec<f32>>,
    pub(super) deleted: HashSet<i64>,
    pub(super) pole_u1: Vec<f32>,
    pub(super) doc_mean_norm: f32,
    pools: Mutex<HashMap<usize, Arc<ThreadPool>>>,
    posting_map: Mutex<Option<Arc<CpuPostingMap>>>,
}

pub(super) enum PostingBytes {
    Owned(Vec<u8>),
    Mapped(Mmap),
}

impl Deref for PostingBytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Self::Owned(bytes) => bytes,
            Self::Mapped(bytes) => bytes,
        }
    }
}

impl PostingBytes {
    fn load(file: &mut File, header: &NpyHeader, rows: Range<i64>, mmap: bool) -> Result<Self> {
        if mmap && !rows.is_empty() {
            let bytes = header.row_range(rows.start, rows.end - rows.start)?;
            // SAFETY: the publication guard protects opening the generation.
            // Writers publish replacements by renaming complete files and
            // never mutate a loaded generation in place.
            let map = unsafe {
                MmapOptions::new()
                    .offset(bytes.start)
                    .len(usize::try_from(bytes.end - bytes.start)?)
                    .map(&*file)?
            };
            Ok(Self::Mapped(map))
        } else {
            Ok(Self::Owned(header.read_rows(
                file,
                rows.start,
                rows.end - rows.start,
            )?))
        }
    }
}

pub(super) enum PidRows {
    I32(PostingBytes),
    I64(PostingBytes),
}

impl PidRows {
    pub(super) fn get(&self, row: usize) -> i64 {
        match self {
            Self::I32(bytes) => {
                i32::from_ne_bytes(bytes[row * 4..(row + 1) * 4].try_into().unwrap()) as i64
            },
            Self::I64(bytes) => {
                i64::from_ne_bytes(bytes[row * 8..(row + 1) * 8].try_into().unwrap())
            },
        }
    }
}

impl CpuIndex {
    /// Load a snapshot of the existing compacted index without tensor allocation.
    /// The caller must reload after modifying index files.
    pub fn load(index_path: &Path) -> Result<Self> {
        Self::load_with_centroid_layout(index_path, CentroidLayout::Rows)
    }

    pub fn load_with_centroid_layout(
        index_path: &Path,
        centroid_layout: CentroidLayout,
    ) -> Result<Self> {
        Self::load_snapshot(index_path, centroid_layout, false)
    }

    pub fn load_snapshot(
        index_path: &Path,
        centroid_layout: CentroidLayout,
        mmap: bool,
    ) -> Result<Self> {
        let _publication = crate::storage::posting_publish::read_guard(index_path)?;
        let layout = CompactedLayout::open_locked(index_path)?;
        Self::load_partition(
            index_path,
            &layout,
            0..layout.sizes.len(),
            centroid_layout,
            mmap,
        )
    }

    pub(crate) fn load_partition(
        index_path: &Path,
        layout: &CompactedLayout,
        cells: Range<usize>,
        centroid_layout: CentroidLayout,
        mmap: bool,
    ) -> Result<Self> {
        let metadata = layout.metadata.clone();
        let rows = layout.offsets[cells.start]..layout.offsets[cells.end];
        let offsets = layout
            .offsets
            .iter()
            .map(|&offset| usize::try_from(offset.clamp(rows.start, rows.end) - rows.start))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (mut pid_file, header) =
            open_compacted_pids(&layout.codes_path, metadata.num_embeddings)?;
        let bytes = PostingBytes::load(&mut pid_file, &header, rows.clone(), mmap)?;
        let pids = match header.dtype {
            Dtype::I32 => PidRows::I32(bytes),
            Dtype::I64 => PidRows::I64(bytes),
            _ => anyhow::bail!("Invalid compacted PID dtype"),
        };
        let mut residual_file = File::open(&layout.residuals_path)?;
        let header = NpyHeader::read(&mut residual_file)?;
        ensure!(
            header.dtype == Dtype::U8
                && header.shape == [metadata.num_embeddings, layout.packed_dim],
            "Compacted residual layout changed during load"
        );
        let residuals = PostingBytes::load(&mut residual_file, &header, rows.clone(), mmap)?;
        let cap_scales = match &layout.cap_scales_path {
            Some(path) => {
                let mut cap_file = File::open(path)?;
                let cap_header = NpyHeader::read(&mut cap_file)?;
                ensure!(
                    cap_header.dtype == Dtype::U8
                        && cap_header.shape == [metadata.num_embeddings, 2],
                    "Compacted cap_scales layout changed during load"
                );
                Some(PostingBytes::load(&mut cap_file, &cap_header, rows, mmap)?)
            },
            None => None,
        };
        let centroids = read_floats(
            &index_path.join("centroids.npy"),
            &[metadata.num_centroids as i64, metadata.dim as i64],
        )?;
        let (pole_u1, doc_mean_norm) = load_or_estimate_pole(
            index_path,
            &centroids,
            &layout.sizes,
            metadata.dim,
            metadata.doc_mean_norm,
        )?;
        let (cap_householder, centroid_alphas) = if metadata.cap_codec.is_some() {
            let h = HouseholderTransform::from_pole(&pole_u1);
            let alphas = h.centroid_alphas(&centroids);
            (Some(h), Some(alphas))
        } else {
            (None, None)
        };
        let dim_scales = load_dim_scales(index_path, metadata.dim, metadata.residual_dim_scales)?;
        let centroids = CentroidTable::new(centroids, metadata.dim, centroid_layout)?;
        let weights = read_floats(
            &index_path.join("bucket_weights.npy"),
            &[1 << metadata.nbits],
        )?;
        let deleted = load_tombstones(index_path)?;

        Ok(Self {
            metadata,
            offsets,
            packed_dim: usize::try_from(layout.packed_dim)?,
            centroids,
            weights,
            pids,
            residuals,
            cap_scales,
            cap_householder,
            centroid_alphas,
            dim_scales,
            deleted,
            pole_u1,
            doc_mean_norm,
            pools: Mutex::new(HashMap::new()),
            posting_map: Mutex::new(None),
        })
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

    /// Update the loaded search snapshot after persistent deletion.
    pub fn update_tombstones(&mut self, pids: &[i64]) {
        self.deleted.extend(pids);
    }

    pub(crate) fn posting_map(&self) -> Result<Arc<CpuPostingMap>> {
        self.posting_map_with_scale(None)
    }

    pub(crate) fn posting_map_with_scale(
        &self,
        scale_override: Option<(f32, f32)>,
    ) -> Result<Arc<CpuPostingMap>> {
        let mut guard = self
            .posting_map
            .lock()
            .map_err(|_| anyhow::anyhow!("CPU posting map lock poisoned"))?;
        if let Some(map) = guard.as_ref() {
            return Ok(Arc::clone(map));
        }
        let built = Arc::new(CpuPostingMap::build_with_scale(self, scale_override)?);
        *guard = Some(Arc::clone(&built));
        Ok(built)
    }

    #[cfg(all(feature = "cuda", feature = "native-python"))]
    pub(crate) fn sample_inv_norms(&self) -> Result<Vec<f32>> {
        CpuPostingMap::sample_inv_norms(self)
    }

    pub(super) fn worker_pool(&self, threads: usize) -> Result<Arc<ThreadPool>> {
        let mut pools = self
            .pools
            .lock()
            .map_err(|_| anyhow::anyhow!("CPU worker pool lock poisoned"))?;
        if let Some(pool) = pools.get(&threads) {
            return Ok(Arc::clone(pool));
        }
        let pool = Arc::new(ThreadPoolBuilder::new().num_threads(threads).build()?);
        pools.insert(threads, Arc::clone(&pool));
        Ok(pool)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{backend::cpu::search::CpuSearchOptions, storage::npy::write_header};
    use std::fs::File;
    use std::io::Write;

    #[test]
    fn loaded_index_preserves_signed_scores_missing_tokens_and_budget() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        let big_pid = 1i64 << 40;
        IndexMetadata {
            num_chunks: 1,
            nbits: 2,
            num_partitions: 2,
            num_embeddings: 4,
            avg_doclen: 1.0,
            num_passages: 3,
            next_passage_id: big_pid + 1,
            num_centroids: 2,
            dim: 4,
            created_at: String::new(),
            doc_mean_norm: None,
            angular_kmeans: false,
            polar_prune: None,
            cap_codec: None,
            residual_dim_scales: false,
        }
        .save(path)?;
        let write = |name, dtype, shape: &[usize], bytes: &[u8]| -> Result<()> {
            let mut file = File::create(path.join(name))?;
            write_header(&mut file, dtype, shape)?;
            file.write_all(bytes)?;
            Ok(())
        };
        let ints = |values: &[i64]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let floats = |values: &[f32]| {
            values
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        };
        write("sizes.compacted.npy", Dtype::I64, &[2], &ints(&[2, 2]))?;
        write(
            "codes.compacted.npy",
            Dtype::I64,
            &[4],
            &ints(&[big_pid, 2, 2, 3]),
        )?;
        write(
            "residuals.compacted.npy",
            Dtype::U8,
            &[4, 1],
            &[128, 0, 0, 0],
        )?;
        write(
            "centroids.npy",
            Dtype::F32,
            &[2, 4],
            &floats(&[1., 0., 0., 0., 0.5, 1., 0., 0.]),
        )?;
        write(
            "bucket_weights.npy",
            Dtype::F32,
            &[4],
            &floats(&[0., -0.5, 0., 0.]),
        )?;
        write("deleted_pids.npy", Dtype::I64, &[1], &ints(&[2]))?;

        let index = CpuIndex::load(path)?;
        let query = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 0., 0.];
        let mut options = CpuSearchOptions {
            k: 3,
            nprobe: 1,
            bound: 2,
            t_prime: Some(1),
            max_candidates: 3,
            ..Default::default()
        };
        for int8 in [false, true] {
            options.int8 = int8;
            let result = index.search(&query, 1, 3, &options, None)?;
            assert_eq!(result[0].passage_ids, [3, big_pid]);
            assert_eq!(result[0].scores, [2.0, 1.5]);
        }
        options.k = 1;
        options.max_candidates = 1;
        assert!(index.search(&query, 1, 3, &options, None)?[0]
            .passage_ids
            .is_empty());
        options.max_candidates = 2;
        assert_eq!(
            index.search(&query, 1, 3, &options, None)?[0].passage_ids,
            [3]
        );
        // The global MSE is independent of the requested subset.
        let filtered = index.search(&query, 1, 3, &options, Some(&[vec![big_pid]]))?;
        assert_eq!(filtered[0].passage_ids, [big_pid]);
        assert_eq!(filtered[0].scores, [1.5]);
        Ok(())
    }

    #[test]
    fn loads_i32_and_i64_boundary_pids_with_mmap_and_partitions() -> Result<()> {
        let max_i32 = i64::from(i32::MAX);
        let over_i32 = max_i32 + 1;
        for (dtype, high_pid) in [(Dtype::I32, max_i32), (Dtype::I64, over_i32)] {
            let dir = tempfile::tempdir()?;
            let path = dir.path();
            IndexMetadata {
                num_chunks: 1,
                nbits: 2,
                num_partitions: 2,
                num_embeddings: 4,
                avg_doclen: 1.0,
                num_passages: 3,
                next_passage_id: high_pid + 1,
                num_centroids: 2,
                dim: 4,
                created_at: String::new(),
                doc_mean_norm: None,
                angular_kmeans: false,
                polar_prune: None,
                cap_codec: None,
                residual_dim_scales: false,
            }
            .save(path)?;
            let write = |name, dtype, shape: &[usize], bytes: &[u8]| -> Result<()> {
                let mut file = File::create(path.join(name))?;
                write_header(&mut file, dtype, shape)?;
                file.write_all(bytes)?;
                Ok(())
            };
            let ints = |values: &[i64]| {
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            };
            let pid_bytes = match dtype {
                Dtype::I32 => [high_pid as i32, 2, 2, 3]
                    .into_iter()
                    .flat_map(i32::to_le_bytes)
                    .collect::<Vec<_>>(),
                Dtype::I64 => ints(&[high_pid, 2, 2, 3]),
                _ => unreachable!(),
            };
            let floats = |values: &[f32]| {
                values
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<_>>()
            };
            write("sizes.compacted.npy", Dtype::I64, &[2], &ints(&[2, 2]))?;
            write("codes.compacted.npy", dtype, &[4], &pid_bytes)?;
            write("residuals.compacted.npy", Dtype::U8, &[4, 1], &[0; 4])?;
            write(
                "centroids.npy",
                Dtype::F32,
                &[2, 4],
                &floats(&[1., 0., 0., 0., 0., 1., 0., 0.]),
            )?;
            write("bucket_weights.npy", Dtype::F32, &[4], &floats(&[0.; 4]))?;
            write("deleted_pids.npy", Dtype::I64, &[1], &ints(&[2]))?;

            let query = [1., 0., 0., 0., 0., 1., 0., 0.];
            let options = CpuSearchOptions {
                k: 3,
                nprobe: 1,
                bound: 2,
                t_prime: Some(1),
                max_candidates: 3,
                ..Default::default()
            };
            for mmap in [false, true] {
                let index = CpuIndex::load_snapshot(path, CentroidLayout::Rows, mmap)?;
                let result = index.search(&query, 1, 2, &options, None)?;
                assert_eq!(result[0].passage_ids, [3, high_pid]);

                // Partitioned reload (second shard only) reads aligned i32/i64 slices.
                let layout = CompactedLayout::open(path)?;
                let shard =
                    CpuIndex::load_partition(path, &layout, 1..2, CentroidLayout::Rows, mmap)?;
                assert_eq!(shard.pids.get(0), 2);
                assert_eq!(shard.pids.get(1), 3);
            }
        }
        Ok(())
    }
}
