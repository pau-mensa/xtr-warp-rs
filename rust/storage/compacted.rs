//! Validated compacted index layout shared by CPU and accelerator loaders.

use super::cap_codec::{CAP_SCALES_COMPACTED, DIM_SCALES_FILE};
use super::metadata::IndexMetadata;
use super::npy::{read_integer_vector, Dtype, NpyHeader};
use super::posting_publish::read_guard;
use anyhow::{ensure, Context, Result};
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct CompactedLayout {
    pub metadata: IndexMetadata,
    pub sizes: Vec<i64>,
    pub offsets: Vec<i64>,
    pub codes_path: PathBuf,
    pub pid_dtype: Dtype,
    pub residuals_path: PathBuf,
    pub cap_scales_path: Option<PathBuf>,
    pub dim_scales_path: Option<PathBuf>,
    pub packed_dim: i64,
}

/// Compacted PIDs narrow to signed 32-bit storage only when every live PID
/// fits in `0..=i32::MAX`.
pub(crate) fn pid_fits_i32(pid: i64) -> bool {
    (0..=i64::from(i32::MAX)).contains(&pid)
}

pub(crate) fn pid_dtype_for_range(all_fit_i32: bool) -> Dtype {
    if all_fit_i32 {
        Dtype::I32
    } else {
        Dtype::I64
    }
}

pub(crate) fn decode_pid(bytes: &[u8]) -> i64 {
    match bytes.len() {
        4 => i64::from(i32::from_ne_bytes(bytes.try_into().unwrap())),
        8 => i64::from_ne_bytes(bytes.try_into().unwrap()),
        len => panic!("Unsupported compacted PID byte width: {len}"),
    }
}

pub(crate) fn write_pid(writer: &mut impl Write, pid: i64, dtype: Dtype) -> Result<()> {
    match dtype {
        Dtype::I32 => {
            ensure!(
                pid_fits_i32(pid),
                "Compacted passage ID {pid} does not fit in nonnegative i32"
            );
            writer.write_all(&(pid as i32).to_le_bytes())?;
        },
        Dtype::I64 => {
            writer.write_all(&pid.to_le_bytes())?;
        },
        _ => anyhow::bail!("Unsupported compacted PID dtype"),
    }
    Ok(())
}

/// Open and validate a compacted PID array (`codes.compacted.npy`), accepting
/// both narrowed `i32` and wide `i64` payloads.
pub(crate) fn open_compacted_pids(path: &Path, expected_rows: i64) -> Result<(File, NpyHeader)> {
    let mut file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
    let header = NpyHeader::read(&mut file)
        .with_context(|| format!("Reading compacted PID header {}", path.display()))?;
    ensure!(
        matches!(header.dtype, Dtype::I32 | Dtype::I64) && header.shape == [expected_rows],
        "Invalid compacted PID layout"
    );
    Ok((file, header))
}

impl CompactedLayout {
    pub fn open(index_path: &Path) -> Result<Self> {
        let _publication = read_guard(index_path)?;
        Self::open_locked(index_path)
    }

    pub(crate) fn open_locked(index_path: &Path) -> Result<Self> {
        Self::open_layout(index_path, residuals_path(index_path))
    }

    pub(crate) fn open_locked_for_mutation(index_path: &Path) -> Result<Self> {
        Self::open_layout(index_path, index_path.join("residuals.compacted.npy"))
    }

    fn open_layout(index_path: &Path, residuals_path: PathBuf) -> Result<Self> {
        let metadata = IndexMetadata::load(index_path)?;
        let centroid_count = i64::try_from(metadata.num_centroids)?;
        let dim = i64::try_from(metadata.dim)?;
        ensure!(
            matches!(metadata.nbits, 1 | 2 | 4),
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
        let (_, codes) = open_compacted_pids(&codes_path, rows)?;
        let residuals = NpyHeader::open(&residuals_path)?;
        ensure!(
            residuals.dtype == Dtype::U8 && residuals.shape == [rows, packed_dim],
            "Invalid compacted residual layout"
        );
        let cap_scales_path = if metadata.cap_codec.is_some() {
            let path = index_path.join(CAP_SCALES_COMPACTED);
            let header = NpyHeader::open(&path)?;
            ensure!(
                header.dtype == Dtype::U8 && header.shape == [rows, 2],
                "Invalid compacted cap_scales layout"
            );
            Some(path)
        } else {
            None
        };
        let dim_scales_path = {
            let path = index_path.join(DIM_SCALES_FILE);
            if path.try_exists()? {
                let header = NpyHeader::open(&path)?;
                ensure!(
                    matches!(header.dtype, Dtype::F16 | Dtype::F32 | Dtype::F64)
                        && header.shape == [dim],
                    "Invalid residual_dim_scales layout"
                );
                Some(path)
            } else {
                ensure!(
                    !metadata.residual_dim_scales,
                    "Missing residual_dim_scales.npy required by metadata"
                );
                None
            }
        };

        Ok(Self {
            metadata,
            sizes,
            offsets,
            codes_path,
            pid_dtype: codes.dtype,
            residuals_path,
            cap_scales_path,
            dim_scales_path,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::npy::write_header;
    use std::fs::File;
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
