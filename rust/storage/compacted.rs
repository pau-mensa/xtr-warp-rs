//! Validated compacted index layout shared by CPU and accelerator loaders.

use super::metadata::IndexMetadata;
use super::npy::{Dtype, NpyHeader};
use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

pub struct CompactedLayout {
    pub metadata: IndexMetadata,
    pub sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub codes_path: PathBuf,
    pub residuals_path: PathBuf,
    pub packed_dim: i64,
}

impl CompactedLayout {
    pub fn open(index_path: &Path) -> Result<Self> {
        let metadata = IndexMetadata::load(index_path)?;
        let centroid_count = i64::try_from(metadata.num_centroids)?;
        let dim = i64::try_from(metadata.dim)?;
        ensure!(
            matches!(metadata.nbits, 2 | 4),
            "Unsupported residual width"
        );
        let values_per_byte = 8 / i64::from(metadata.nbits);
        ensure!(
            dim > 0 && dim % values_per_byte == 0,
            "Invalid packed embedding dimension"
        );
        let packed_dim = dim / values_per_byte;

        let sizes = read_integer_vector(&index_path.join("sizes.compacted.npy"))?;
        ensure!(
            sizes.len() == metadata.num_centroids,
            "Centroid count and sizes disagree"
        );
        let mut offsets = Vec::with_capacity(sizes.len() + 1);
        offsets.push(0i64);
        for &size in &sizes {
            ensure!(size >= 0, "Negative centroid posting count");
            offsets.push(
                offsets
                    .last()
                    .unwrap()
                    .checked_add(size)
                    .context("Posting count overflow")?,
            );
        }
        let rows = *offsets.last().unwrap();
        ensure!(
            rows == metadata.num_embeddings,
            "Compacted size and metadata embedding count disagree"
        );
        let offsets_path = index_path.join("offsets.compacted.npy");
        if offsets_path.exists() {
            ensure!(
                read_integer_vector(&offsets_path)? == offsets,
                "Persisted offsets do not match centroid sizes"
            );
        }

        let centroids = NpyHeader::open(&index_path.join("centroids.npy"))?;
        ensure!(
            matches!(centroids.dtype, Dtype::F16 | Dtype::F32 | Dtype::F64)
                && centroids.shape == [centroid_count, dim],
            "Invalid centroid table layout"
        );
        let weights = NpyHeader::open(&index_path.join("bucket_weights.npy"))?;
        ensure!(
            matches!(weights.dtype, Dtype::F16 | Dtype::F32 | Dtype::F64)
                && weights.shape == [1 << metadata.nbits],
            "Invalid bucket weight layout"
        );

        let codes_path = index_path.join("codes.compacted.npy");
        let residuals_path = residuals_path(index_path);
        let codes = NpyHeader::open(&codes_path)?;
        ensure!(
            matches!(codes.dtype, Dtype::I32 | Dtype::I64) && codes.shape == [rows],
            "Invalid compacted PID layout"
        );
        let residuals = NpyHeader::open(&residuals_path)?;
        ensure!(
            residuals.dtype == Dtype::U8 && residuals.shape == [rows, packed_dim],
            "Invalid compacted residual layout"
        );

        Ok(Self {
            metadata,
            sizes,
            offsets,
            codes_path,
            residuals_path,
            packed_dim,
        })
    }
}

/// Older indexes can contain a repacked residual file preferred by the loader.
pub fn residuals_path(index_path: &Path) -> PathBuf {
    let repacked = index_path.join("residuals.repacked.compacted.npy");
    if repacked.exists() {
        repacked
    } else {
        index_path.join("residuals.compacted.npy")
    }
}

/// A compacted rewrite invalidates an older repacked copy of the posting rows.
pub fn invalidate_repacked_residuals(index_path: &Path) -> Result<()> {
    match std::fs::remove_file(index_path.join("residuals.repacked.compacted.npy")) {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err.into()),
    }
}

pub(crate) fn read_integer_vector(path: &Path) -> Result<Vec<i64>> {
    let mut file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let header = NpyHeader::read(&mut file)?;
    ensure!(
        header.shape.len() == 1,
        "Expected one-dimensional integer array in {}",
        path.display()
    );
    let count = usize::try_from(header.shape[0])?;
    let mut reader = BufReader::new(file);
    match header.dtype {
        Dtype::I32 => (0..count)
            .map(|_| {
                let mut value = [0; 4];
                reader.read_exact(&mut value)?;
                Ok(i32::from_ne_bytes(value) as i64)
            })
            .collect(),
        Dtype::I64 => (0..count)
            .map(|_| {
                let mut value = [0; 8];
                reader.read_exact(&mut value)?;
                Ok(i64::from_ne_bytes(value))
            })
            .collect(),
        _ => anyhow::bail!("Expected integer NPY dtype in {}", path.display()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::npy::write_header;
    use std::io::Write;

    #[test]
    fn validates_compacted_layout() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        let metadata = IndexMetadata {
            num_chunks: 1,
            nbits: 2,
            num_partitions: 2,
            num_embeddings: 3,
            avg_doclen: 1.5,
            num_passages: 2,
            next_passage_id: 2,
            num_centroids: 2,
            dim: 128,
            created_at: String::new(),
        };
        metadata.save(path)?;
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
        write("sizes.compacted.npy", Dtype::I64, &[2], &ints(&[1, 2]))?;
        write("offsets.compacted.npy", Dtype::I64, &[3], &ints(&[0, 1, 3]))?;
        write("centroids.npy", Dtype::F16, &[2, 128], &[0; 512])?;
        write("bucket_weights.npy", Dtype::F32, &[4], &[0; 16])?;
        write("codes.compacted.npy", Dtype::I64, &[3], &ints(&[0, 1, 1]))?;
        write("residuals.compacted.npy", Dtype::U8, &[3, 32], &[0; 96])?;
        let layout = CompactedLayout::open(path)?;
        assert_eq!(layout.offsets, [0, 1, 3]);
        assert_eq!(layout.packed_dim, 32);
        write("offsets.compacted.npy", Dtype::I64, &[3], &ints(&[0, 2, 3]))?;
        assert!(CompactedLayout::open(path).is_err());
        write("offsets.compacted.npy", Dtype::I64, &[3], &ints(&[0, 1, 3]))?;
        write("sizes.compacted.npy", Dtype::I64, &[2], &ints(&[-1, 4]))?;
        assert!(CompactedLayout::open(path).is_err());
        Ok(())
    }
}
