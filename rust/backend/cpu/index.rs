//! Owned compacted posting buffers for the Torch-independent CPU engine.

use super::dense::{CentroidLayout, CentroidTable};
use crate::storage::{
    compacted::{read_integer_vector, CompactedLayout},
    metadata::IndexMetadata,
    npy::{Dtype, NpyHeader},
};
use anyhow::{ensure, Context, Result};
use rayon::{ThreadPool, ThreadPoolBuilder};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::Path;
use std::sync::{Arc, Mutex};

pub struct CpuIndex {
    pub(super) metadata: IndexMetadata,
    pub(super) offsets: Vec<usize>,
    pub(super) packed_dim: usize,
    pub(super) centroids: CentroidTable,
    pub(super) weights: Vec<f32>,
    pub(super) pids: PidRows,
    pub(super) residuals: Vec<u8>,
    pub(super) deleted: HashSet<i64>,
    pools: Mutex<HashMap<usize, Arc<ThreadPool>>>,
}

pub(super) enum PidRows {
    I32(Vec<u8>),
    I64(Vec<u8>),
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
        let layout = CompactedLayout::open(index_path)?;
        let metadata = layout.metadata;
        let offsets = layout
            .offsets
            .into_iter()
            .map(usize::try_from)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (header, bytes) = read_payload(&layout.codes_path)?;
        ensure!(
            header.shape == [metadata.num_embeddings],
            "Compacted PID layout changed during load"
        );
        let pids = match header.dtype {
            Dtype::I32 => PidRows::I32(bytes),
            Dtype::I64 => PidRows::I64(bytes),
            _ => anyhow::bail!("Invalid compacted PID dtype"),
        };
        let (header, residuals) = read_payload(&layout.residuals_path)?;
        ensure!(
            header.dtype == Dtype::U8
                && header.shape == [metadata.num_embeddings, layout.packed_dim],
            "Compacted residual layout changed during load"
        );
        let centroids = read_floats(
            &index_path.join("centroids.npy"),
            &[metadata.num_centroids as i64, metadata.dim as i64],
        )?;
        let centroids = CentroidTable::new(centroids, metadata.dim, centroid_layout)?;
        let weights = read_floats(
            &index_path.join("bucket_weights.npy"),
            &[1 << metadata.nbits],
        )?;
        let deleted_path = index_path.join("deleted_pids.npy");
        let deleted = if deleted_path.try_exists()? {
            read_integer_vector(&deleted_path)?.into_iter().collect()
        } else {
            HashSet::new()
        };

        Ok(Self {
            metadata,
            offsets,
            packed_dim: usize::try_from(layout.packed_dim)?,
            centroids,
            weights,
            pids,
            residuals,
            deleted,
            pools: Mutex::new(HashMap::new()),
        })
    }

    pub fn metadata(&self) -> &IndexMetadata {
        &self.metadata
    }

    /// Update the loaded search snapshot after persistent deletion.
    pub fn update_tombstones(&mut self, pids: &[i64]) {
        self.deleted.extend(pids);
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

fn read_payload(path: &Path) -> Result<(NpyHeader, Vec<u8>)> {
    let mut file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let header = NpyHeader::read(&mut file)?;
    let bytes = header.read_rows(
        &mut file,
        0,
        *header.shape.first().context("Expected an array")?,
    )?;
    Ok((header, bytes))
}

fn read_floats(path: &Path, shape: &[i64]) -> Result<Vec<f32>> {
    let (header, bytes) = read_payload(path)?;
    ensure!(
        header.shape == shape,
        "Array layout changed during load: {}",
        path.display()
    );
    let values = match header.dtype {
        Dtype::F16 => bytes
            .chunks_exact(2)
            .map(|row| half::f16::from_bits(u16::from_ne_bytes(row.try_into().unwrap())).to_f32())
            .collect::<Vec<_>>(),
        Dtype::F32 => bytes
            .chunks_exact(4)
            .map(|row| f32::from_ne_bytes(row.try_into().unwrap()))
            .collect(),
        Dtype::F64 => bytes
            .chunks_exact(8)
            .map(|row| f64::from_ne_bytes(row.try_into().unwrap()) as f32)
            .collect(),
        _ => anyhow::bail!("Expected floating-point dtype: {}", path.display()),
    };
    ensure!(
        values.iter().all(|v| v.is_finite()),
        "Non-finite index values: {}",
        path.display()
    );
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{backend::cpu::search::CpuSearchOptions, storage::npy::write_header};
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
}
