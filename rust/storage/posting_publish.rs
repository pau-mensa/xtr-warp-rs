//! Recoverable publication of complete posting and metadata generations.

use super::cap_codec::{cap_scales_chunk_file, CAP_SCALES_COMPACTED, DIM_SCALES_FILE};
use super::chunk::{chunk_files, ChunkMetadata};
use super::compacted::invalidate_repacked_residuals;
use super::metadata::IndexMetadata;
use super::npy::{read_integer_vector, Dtype, NpyHeader};
use super::tombstones::remove_published_tombstones;
use super::{sync_dir, sync_file};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, ErrorKind};
use std::path::{Component, Path, PathBuf};
use tempfile::{NamedTempFile, TempDir};

const JOURNAL: &str = ".compaction-commit.json";
const LOCK: &str = ".compaction.lock";
const STAGE_PREFIX: &str = ".compaction-";
pub(crate) const POSTINGS: [&str; 4] = [
    "codes.compacted.npy",
    "residuals.compacted.npy",
    "sizes.compacted.npy",
    "offsets.compacted.npy",
];

pub(crate) struct IndexWriter<'a> {
    index_path: &'a Path,
    _lock: File,
}

impl<'a> IndexWriter<'a> {
    pub(crate) fn lock(index_path: &'a Path) -> Result<Self> {
        let lock = open_lock(index_path)?;
        lock.lock()?;
        if index_path.join(JOURNAL).try_exists()? {
            let journal = File::open(index_path.join(JOURNAL))?;
            let pending: PendingPublication = serde_json::from_reader(BufReader::new(journal))?;
            pending
                .replay(index_path)
                .context("Recovering compaction publication")?;
        }
        Ok(Self {
            index_path,
            _lock: lock,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        self.index_path
    }
}

fn open_lock(index_path: &Path) -> std::io::Result<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(index_path.join(LOCK))
}

/// Hold this guard until all files for the snapshot have been opened.
pub(crate) fn read_guard(index_path: &Path) -> Result<Option<File>> {
    let path = index_path.join(LOCK);
    let lock = match File::open(path) {
        Ok(lock) => lock,
        Err(err) if err.kind() == ErrorKind::NotFound => match open_lock(index_path) {
            Ok(lock) => lock,
            Err(err)
                if matches!(
                    err.kind(),
                    ErrorKind::PermissionDenied | ErrorKind::ReadOnlyFilesystem
                ) && !index_path.join(JOURNAL).try_exists()? =>
            {
                return Ok(None);
            },
            Err(err) => return Err(err).context("Opening compaction lock"),
        },
        Err(err) => return Err(err).context("Opening compaction lock"),
    };
    loop {
        lock.lock_shared()?;
        if !index_path.join(JOURNAL).try_exists()? {
            return Ok(Some(lock));
        }
        lock.unlock()?;
        IndexWriter::lock(index_path)?;
    }
}

pub(crate) fn new_stage(index_path: &Path) -> Result<TempDir> {
    Ok(tempfile::Builder::new()
        .prefix(STAGE_PREFIX)
        .tempdir_in(index_path)?)
}

pub(crate) fn stage_file(source: &Path, destination: &Path) -> Result<()> {
    if !fs::symlink_metadata(source)?.is_file() || fs::hard_link(source, destination).is_err() {
        fs::copy(source, destination)?;
    }
    Ok(())
}

#[derive(Default, Serialize, Deserialize)]
pub(crate) struct MaintenanceFiles {
    pub(crate) previous_chunks: Option<usize>,
    #[serde(default)]
    pub(crate) incremental_start: Option<usize>,
    pub(crate) centroids: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) centroid_growth: bool,
    pub(crate) codec_stats: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) threshold: bool,
    #[serde(default)]
    pub(crate) publish_codec: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) pole: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) angular_centroids: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) cap_scales: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) dim_scales: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) clear_tombstones: Vec<i64>,
}

#[derive(Serialize, Deserialize)]
struct PendingPublication {
    staging_dir: String,
    rows: i64,
    centroids: i64,
    packed_dim: i64,
    metadata: bool,
    maintenance: MaintenanceFiles,
}

pub(crate) fn publish(
    writer: &IndexWriter,
    stage: TempDir,
    rows: i64,
    centroids: i64,
    packed_dim: i64,
    metadata: Option<&IndexMetadata>,
    maintenance: MaintenanceFiles,
) -> Result<()> {
    let index_path = writer.path();
    if let Some(metadata) = metadata {
        let mut file = File::create(stage.path().join("metadata.json"))?;
        serde_json::to_writer_pretty(&mut file, metadata)?;
    }
    let pending = PendingPublication {
        staging_dir: stage
            .path()
            .file_name()
            .and_then(|name| name.to_str())
            .context("Invalid compaction staging directory")?
            .to_owned(),
        rows,
        centroids,
        packed_dim,
        metadata: metadata.is_some(),
        maintenance,
    };
    let files = pending.validate(index_path, stage.path(), false)?;
    for name in &files {
        sync_file(&stage.path().join(name))?;
    }
    sync_dir(stage.path())?;
    let journal = NamedTempFile::new_in(index_path)?;
    serde_json::to_writer(journal.as_file(), &pending)?;
    journal.as_file().sync_all()?;
    journal.persist(index_path.join(JOURNAL))?;
    let staged_path = stage.keep();
    // The durable journal precedes the first replacement of any live file.
    sync_dir(index_path)?;
    pending.finish(index_path, &staged_path, files)
}

impl PendingPublication {
    fn replay(&self, index_path: &Path) -> Result<()> {
        let name = Path::new(&self.staging_dir);
        ensure!(
            matches!(name.components().next(), Some(Component::Normal(_)))
                && name.file_name() == Some(name.as_os_str())
                && self
                    .staging_dir
                    .strip_prefix(STAGE_PREFIX)
                    .is_some_and(|suffix| !suffix.is_empty()
                        && suffix.bytes().all(|b| b.is_ascii_alphanumeric())),
            "Invalid compaction staging directory"
        );
        let stage = index_path.join(name);
        ensure!(
            fs::symlink_metadata(&stage)?.is_dir(),
            "Invalid compaction staging directory"
        );
        let files = self.validate(index_path, &stage, true)?;
        self.finish(index_path, &stage, files)
    }

    fn validate(&self, root: &Path, stage: &Path, replay: bool) -> Result<Vec<String>> {
        ensure!(
            self.rows >= 0 && self.centroids >= 0 && self.packed_dim > 0,
            "Invalid compaction dimensions"
        );
        ensure!(
            self.metadata
                || (self.maintenance.previous_chunks.is_none()
                    && self.maintenance.incremental_start.is_none()
                    && !self.maintenance.centroids
                    && !self.maintenance.centroid_growth
                    && !self.maintenance.codec_stats
                    && !self.maintenance.threshold
                    && !self.maintenance.publish_codec
                    && !self.maintenance.pole
                    && !self.maintenance.angular_centroids
                    && !self.maintenance.dim_scales),
            "Maintenance publication requires index metadata"
        );
        ensure!(
            self.maintenance.clear_tombstones.is_empty()
                || self.maintenance.previous_chunks.is_some()
                || self.maintenance.incremental_start.is_some(),
            "Tombstone cleanup requires publication of source chunks"
        );
        let file = |name: &str| -> Result<PathBuf> {
            let path = stage.join(name);
            let path = if replay && !path.try_exists()? {
                root.join(name)
            } else {
                path
            };
            ensure!(
                fs::symlink_metadata(&path)?.is_file(),
                "Invalid publication file {}",
                path.display()
            );
            Ok(path)
        };
        let check_npy = |name: &str, dtypes: &[Dtype], shape: &[i64]| -> Result<()> {
            let header = NpyHeader::open(&file(name)?)?;
            ensure!(
                dtypes.contains(&header.dtype) && header.shape == shape,
                "Invalid layout for {name} in compaction publication"
            );
            Ok(())
        };

        let boundary_count = self
            .centroids
            .checked_add(1)
            .context("Centroid count overflow")?;
        let growth = self.maintenance.centroid_growth;
        if growth {
            ensure!(
                self.maintenance.previous_chunks.is_none()
                    && self.maintenance.incremental_start.is_none(),
                "Centroid expansion cannot replace source chunks"
            );
            let pids = NpyHeader::open(&root.join(POSTINGS[0]))?;
            let residuals = NpyHeader::open(&root.join(POSTINGS[1]))?;
            ensure!(
                matches!(pids.dtype, Dtype::I32 | Dtype::I64)
                    && pids.shape == [self.rows]
                    && residuals.dtype == Dtype::U8
                    && residuals.shape == [self.rows, self.packed_dim],
                "Invalid existing posting payloads for centroid expansion"
            );
        } else {
            check_npy(POSTINGS[0], &[Dtype::I32, Dtype::I64], &[self.rows])?;
            check_npy(POSTINGS[1], &[Dtype::U8], &[self.rows, self.packed_dim])?;
        }
        check_npy(POSTINGS[2], &[Dtype::I64], &[self.centroids])?;
        check_npy(POSTINGS[3], &[Dtype::I64], &[boundary_count])?;
        let sizes = read_integer_vector(&file(POSTINGS[2])?)?;
        let offsets = read_integer_vector(&file(POSTINGS[3])?)?;
        ensure!(
            offsets.first() == Some(&0)
                && offsets.last() == Some(&self.rows)
                && sizes
                    .iter()
                    .zip(offsets.windows(2))
                    .all(|(&size, pair)| size >= 0 && pair[0].checked_add(size) == Some(pair[1])),
            "Invalid posting boundaries in compaction publication"
        );

        let mut files: Vec<_> = POSTINGS[if growth { 2 } else { 0 }..]
            .iter()
            .map(|name| (*name).to_owned())
            .collect();
        if self.maintenance.cap_scales && !growth {
            check_npy(CAP_SCALES_COMPACTED, &[Dtype::U8], &[self.rows, 2])?;
            files.push(CAP_SCALES_COMPACTED.to_owned());
        }
        if self.metadata {
            let meta: IndexMetadata =
                serde_json::from_reader(BufReader::new(File::open(file("metadata.json")?)?))?;
            ensure!(
                i64::try_from(meta.num_centroids)? == self.centroids
                    && meta.num_embeddings == self.rows
                    && matches!(meta.nbits, 1 | 2 | 4)
                    && i64::try_from(meta.dim)?
                        == self
                            .packed_dim
                            .checked_mul(8 / i64::from(meta.nbits))
                            .context("Embedding dimension overflow")?,
                "Metadata does not match compacted postings"
            );
            if meta.cap_codec.is_some() {
                if growth {
                    let cap = NpyHeader::open(&root.join(CAP_SCALES_COMPACTED))?;
                    ensure!(
                        cap.dtype == Dtype::U8 && cap.shape == [self.rows, 2],
                        "Invalid existing cap_scales payload for centroid expansion"
                    );
                } else if !self.maintenance.cap_scales {
                    check_npy(CAP_SCALES_COMPACTED, &[Dtype::U8], &[self.rows, 2])?;
                    files.push(CAP_SCALES_COMPACTED.to_owned());
                }
            }
            let full = self.maintenance.previous_chunks;
            let incremental = self.maintenance.incremental_start;
            let publish_codec = self.maintenance.publish_codec;
            ensure!(
                !publish_codec || incremental == Some(0),
                "A new codec requires all source chunks"
            );
            ensure!(
                full.is_none() || incremental.is_none(),
                "Conflicting chunk publication modes"
            );
            if let Some(start) = full.map(|_| 0).or(incremental) {
                ensure!(
                    start <= meta.num_chunks
                        && full.is_none_or(|previous| meta.num_chunks <= previous),
                    "Invalid published chunk range"
                );
                let mut passages = 0usize;
                let mut rows = 0usize;
                for chunk in start..meta.num_chunks {
                    let names = chunk_files(chunk);
                    let counts = ChunkMetadata::load(&file(&names[4])?)?;
                    ensure!(
                        counts.passage_offset == passages && counts.embedding_offset == rows,
                        "Invalid offsets in published chunk {chunk}"
                    );
                    let payloads = names[..4]
                        .iter()
                        .map(|name| file(name))
                        .collect::<Result<Vec<_>>>()?;
                    counts.validate_payloads(&payloads, self.packed_dim)?;
                    if meta.cap_codec.is_some() {
                        let cap_name = cap_scales_chunk_file(chunk);
                        counts.validate_cap_scales(&file(&cap_name)?)?;
                        files.push(cap_name);
                    }
                    passages = passages
                        .checked_add(counts.num_passages)
                        .context("Chunk passage count overflow")?;
                    rows = rows
                        .checked_add(counts.num_embeddings)
                        .context("Chunk row count overflow")?;
                    files.extend(names);
                }
                if full.is_some() || publish_codec {
                    ensure!(
                        passages == meta.num_passages && i64::try_from(rows)? == self.rows,
                        "Compacted chunks do not match index metadata"
                    );
                }
            }
            let floats = [Dtype::F16, Dtype::F32, Dtype::F64];
            if self.maintenance.centroids || growth || publish_codec {
                check_npy(
                    "centroids.npy",
                    &floats,
                    &[self.centroids, i64::try_from(meta.dim)?],
                )?;
                files.push("centroids.npy".to_owned());
            }
            if self.maintenance.threshold || self.maintenance.codec_stats || publish_codec {
                check_npy("cluster_threshold.npy", &floats, &[])?;
                files.push("cluster_threshold.npy".to_owned());
            }
            if self.maintenance.codec_stats || publish_codec {
                check_npy("avg_residual.npy", &floats, &[i64::try_from(meta.dim)?])?;
                files.push("avg_residual.npy".to_owned());
            }
            if publish_codec {
                let buckets = 1 << meta.nbits;
                check_npy("bucket_cutoffs.npy", &floats, &[buckets - 1])?;
                check_npy("bucket_weights.npy", &floats, &[buckets])?;
                files.extend([
                    "bucket_cutoffs.npy".to_owned(),
                    "bucket_weights.npy".to_owned(),
                ]);
            }
            if self.maintenance.pole {
                check_npy(
                    super::pole::POLE_FILE,
                    &floats,
                    &[i64::try_from(meta.dim)?],
                )?;
                files.push(super::pole::POLE_FILE.to_owned());
            }
            if self.maintenance.angular_centroids {
                check_npy(
                    "centroids_angular.npy",
                    &floats,
                    &[self.centroids, i64::try_from(meta.dim)?],
                )?;
                files.push("centroids_angular.npy".to_owned());
            }
            if self.maintenance.dim_scales {
                check_npy(DIM_SCALES_FILE, &floats, &[i64::try_from(meta.dim)?])?;
                files.push(DIM_SCALES_FILE.to_owned());
            }
            files.push("metadata.json".to_owned());
        }
        Ok(files)
    }

    fn finish(&self, root: &Path, stage: &Path, files: Vec<String>) -> Result<()> {
        invalidate_repacked_residuals(root)?;
        for name in files {
            let source = stage.join(&name);
            if source.try_exists()? {
                fs::rename(source, root.join(name))?;
            }
        }
        if let Some(previous) = self.maintenance.previous_chunks {
            let meta = IndexMetadata::load(root)?;
            for chunk in meta.num_chunks..previous {
                for name in chunk_files(chunk)
                    .into_iter()
                    .chain(std::iter::once(cap_scales_chunk_file(chunk)))
                {
                    match fs::remove_file(root.join(name)) {
                        Ok(()) => (),
                        Err(err) if err.kind() == ErrorKind::NotFound => (),
                        Err(err) => return Err(err.into()),
                    }
                }
            }
        }
        sync_dir(root)?;
        sync_dir(stage)?;
        remove_published_tombstones(self.maintenance.clear_tombstones.iter().copied(), root)?;
        fs::remove_file(root.join(JOURNAL))?;
        sync_dir(root)?;
        let _ = fs::remove_dir_all(stage);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::compacted::CompactedLayout;
    use crate::storage::npy::write_header;
    use crate::storage::tombstones::{delete_from_index, load_tombstones};
    use std::collections::HashSet;
    use std::io::Write;

    fn array(root: &Path, name: &str, dtype: Dtype, shape: &[usize], bytes: &[u8]) -> Result<()> {
        let mut file = File::create(root.join(name))?;
        write_header(&mut file, dtype, shape)?;
        file.write_all(bytes)?;
        Ok(())
    }

    fn generation(root: &Path, pid: i64, packed_byte: u8, centroids: usize) -> Result<()> {
        let metadata = IndexMetadata {
            num_chunks: 1,
            nbits: 2,
            num_partitions: 2,
            num_embeddings: 1,
            avg_doclen: 1.0,
            num_passages: 1,
            next_passage_id: 24,
            num_centroids: centroids,
            dim: 8,
            created_at: String::new(),
            doc_mean_norm: None,
            angular_kmeans: false,
            polar_prune: None,
            cap_codec: None,
            residual_dim_scales: false,
        };
        metadata.save(root)?;
        array(root, POSTINGS[0], Dtype::I64, &[1], &pid.to_le_bytes())?;
        array(root, POSTINGS[1], Dtype::U8, &[1, 2], &[packed_byte; 2])?;
        let mut sizes = vec![0u8; centroids * 8];
        sizes[0] = 1;
        let mut offsets = vec![0u8; (centroids + 1) * 8];
        for offset in offsets[8..].chunks_exact_mut(8) {
            offset[0] = 1;
        }
        array(root, POSTINGS[2], Dtype::I64, &[centroids], &sizes)?;
        array(root, POSTINGS[3], Dtype::I64, &[centroids + 1], &offsets)?;
        array(
            root,
            "centroids.npy",
            Dtype::F32,
            &[centroids, 8],
            &vec![0; centroids * 32],
        )?;
        Ok(())
    }

    fn chunk(root: &Path, id: usize, pid: i64, doc_offset: i64) -> Result<()> {
        let names = chunk_files(id);
        array(root, &names[0], Dtype::I32, &[1], &0i32.to_le_bytes())?;
        array(root, &names[1], Dtype::U8, &[1, 2], &[0; 2])?;
        array(root, &names[2], Dtype::I32, &[1], &1i32.to_le_bytes())?;
        array(root, &names[3], Dtype::I64, &[1], &pid.to_le_bytes())?;
        serde_json::to_writer(
            File::create(root.join(&names[4]))?,
            &serde_json::json!({
                "passage_offset": doc_offset,
                "embedding_offset": doc_offset,
                "num_passages": 1,
                "num_embeddings": 1
            }),
        )?;
        Ok(())
    }

    fn interrupt(root: &Path, renamed: usize, incremental: bool) -> Result<PathBuf> {
        generation(root, 12, 31, 2)?;
        chunk(root, 0, 12, 0)?;
        if !incremental {
            chunk(root, 1, 23, 1)?;
        }
        array(root, "bucket_weights.npy", Dtype::F32, &[4], &[0; 16])?;
        File::create(root.join("residuals.repacked.compacted.npy"))?;
        delete_from_index(&[12], root)?;
        if incremental {
            delete_from_index(&[23], root)?;
        }

        let stage = new_stage(root)?;
        generation(stage.path(), 23, 58, 1)?;
        if incremental {
            let mut metadata = IndexMetadata::load(stage.path())?;
            metadata.num_chunks = 2;
            metadata.save(stage.path())?;
            chunk(stage.path(), 1, 23, 0)?;
        } else {
            chunk(stage.path(), 0, 23, 0)?;
        }
        let pending = PendingPublication {
            staging_dir: stage
                .path()
                .file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .to_owned(),
            rows: 1,
            centroids: 1,
            packed_dim: 2,
            metadata: true,
            maintenance: MaintenanceFiles {
                previous_chunks: (!incremental).then_some(2),
                incremental_start: incremental.then_some(1),
                centroids: true,
                codec_stats: false,
                clear_tombstones: if incremental { vec![23] } else { Vec::new() },
                ..MaintenanceFiles::default()
            },
        };
        let files = pending.validate(root, stage.path(), false)?;
        serde_json::to_writer(File::create(root.join(JOURNAL))?, &pending)?;
        let stage = stage.keep();
        for name in files.into_iter().take(renamed) {
            fs::rename(stage.join(&name), root.join(name))?;
        }
        Ok(stage)
    }

    #[test]
    fn replays_publication_after_each_replacement() -> Result<()> {
        for renamed in 0..=11 {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let stage = interrupt(root, renamed, false)?;
            let previous_fd = File::open(root.join(POSTINGS[1]))?;
            let layout = CompactedLayout::open(root)?;
            assert_eq!(layout.metadata.num_centroids, 1);
            assert_eq!(layout.offsets, [0, 1]);
            assert_eq!(read_integer_vector(&layout.codes_path)?, [23]);
            assert_eq!(read_integer_vector(&root.join("0.passage_ids.npy"))?, [23]);
            for name in chunk_files(1) {
                assert!(!root.join(name).exists());
            }
            let mut residuals = File::open(layout.residuals_path)?;
            let header = NpyHeader::read(&mut residuals)?;
            assert_eq!(header.read_rows(&mut residuals, 0, 1)?, [58, 58]);
            assert_eq!(load_tombstones(root)?, HashSet::from([12]));
            assert!(!root.join("residuals.repacked.compacted.npy").exists());
            assert!(!root.join(JOURNAL).exists());
            assert!(!stage.exists());
            let mut previous_fd = previous_fd;
            let header = NpyHeader::read(&mut previous_fd)?;
            let byte = if renamed < 2 { 31 } else { 58 };
            assert_eq!(header.read_rows(&mut previous_fd, 0, 1)?, [byte, byte]);
            assert_eq!(CompactedLayout::open(root)?.metadata.num_centroids, 1);
        }
        Ok(())
    }

    #[test]
    fn replays_incremental_chunks_without_replacing_the_earlier_prefix() -> Result<()> {
        for renamed in 0..=11 {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let stage = interrupt(root, renamed, true)?;
            let layout = CompactedLayout::open(root)?;
            assert_eq!(layout.metadata.num_chunks, 2);
            assert_eq!(read_integer_vector(&root.join("0.passage_ids.npy"))?, [12]);
            assert_eq!(read_integer_vector(&root.join("1.passage_ids.npy"))?, [23]);
            assert_eq!(read_integer_vector(&layout.codes_path)?, [23]);
            assert_eq!(load_tombstones(root)?, HashSet::from([12]));
            assert!(!root.join(JOURNAL).exists());
            assert!(!stage.exists());
        }
        Ok(())
    }

    #[test]
    fn deletion_after_interrupted_update_survives_replay() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        interrupt(root, 11, true)?;
        delete_from_index(&[23], root)?;
        assert_eq!(load_tombstones(root)?, HashSet::from([12, 23]));
        assert_eq!(
            read_integer_vector(&CompactedLayout::open(root)?.codes_path)?,
            [23]
        );
        assert!(!root.join(JOURNAL).exists());
        Ok(())
    }

    #[test]
    fn replays_centroid_growth_with_legacy_posting_payloads() -> Result<()> {
        for renamed in 0..=4 {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            generation(root, 12, 31, 2)?;
            array(root, POSTINGS[0], Dtype::I32, &[1], &12i32.to_le_bytes())?;
            array(root, "bucket_weights.npy", Dtype::F32, &[4], &[0; 16])?;
            File::create(root.join("residuals.repacked.compacted.npy"))?;

            let stage = new_stage(root)?;
            generation(stage.path(), 12, 31, 3)?;
            for name in &POSTINGS[..2] {
                fs::remove_file(stage.path().join(name))?;
            }
            let pending = PendingPublication {
                staging_dir: stage
                    .path()
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned(),
                rows: 1,
                centroids: 3,
                packed_dim: 2,
                metadata: true,
                maintenance: MaintenanceFiles {
                    centroid_growth: true,
                    ..MaintenanceFiles::default()
                },
            };
            let files = pending.validate(root, stage.path(), false)?;
            assert_eq!(files.len(), 4);
            serde_json::to_writer(File::create(root.join(JOURNAL))?, &pending)?;
            let stage = stage.keep();
            for name in files.into_iter().take(renamed) {
                fs::rename(stage.join(&name), root.join(name))?;
            }
            let layout = CompactedLayout::open(root)?;
            assert_eq!(layout.metadata.num_centroids, 3);
            assert_eq!(layout.sizes, [1, 0, 0]);
            assert_eq!(layout.offsets, [0, 1, 1, 1]);
            assert_eq!(NpyHeader::open(&layout.codes_path)?.dtype, Dtype::I32);
            assert_eq!(read_integer_vector(&layout.codes_path)?, [12]);
            assert!(!root.join("residuals.repacked.compacted.npy").exists());
            assert!(!stage.exists());
        }
        Ok(())
    }

    #[test]
    fn refuses_to_replay_an_invalid_stage() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let stage = interrupt(root, 1, false)?;
        array(&stage, POSTINGS[3], Dtype::I64, &[2], &[0; 16])?;
        assert!(CompactedLayout::open(root).is_err());
        assert!(root.join(JOURNAL).exists());
        assert!(stage.join(POSTINGS[1]).exists());
        assert!(root.join("residuals.repacked.compacted.npy").exists());
        assert_eq!(IndexMetadata::load(root)?.num_centroids, 2);
        Ok(())
    }

    #[test]
    fn publishes_and_replays_narrowed_i32_postings() -> Result<()> {
        for renamed in 0..=5 {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            generation(root, 12, 31, 2)?;
            array(root, "bucket_weights.npy", Dtype::F32, &[4], &[0; 16])?;

            let stage = new_stage(root)?;
            generation(stage.path(), i64::from(i32::MAX), 58, 2)?;
            array(
                stage.path(),
                POSTINGS[0],
                Dtype::I32,
                &[1],
                &i32::MAX.to_le_bytes(),
            )?;
            let pending = PendingPublication {
                staging_dir: stage
                    .path()
                    .file_name()
                    .unwrap()
                    .to_str()
                    .unwrap()
                    .to_owned(),
                rows: 1,
                centroids: 2,
                packed_dim: 2,
                metadata: true,
                maintenance: MaintenanceFiles::default(),
            };
            let files = pending.validate(root, stage.path(), false)?;
            serde_json::to_writer(File::create(root.join(JOURNAL))?, &pending)?;
            let stage = stage.keep();
            for name in files.into_iter().take(renamed) {
                fs::rename(stage.join(&name), root.join(name))?;
            }
            let layout = CompactedLayout::open(root)?;
            assert_eq!(layout.pid_dtype, Dtype::I32);
            assert_eq!(
                read_integer_vector(&layout.codes_path)?,
                [i64::from(i32::MAX)]
            );
            assert!(!root.join(JOURNAL).exists());
            assert!(!stage.exists());
        }
        Ok(())
    }
}
