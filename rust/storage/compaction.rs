//! Bounded compaction of encoded chunk rows into centroid posting lists.

use super::{
    cap_codec::{cap_scales_chunk_file, CAP_SCALES_COMPACTED},
    compacted::{pid_dtype_for_range, pid_fits_i32},
    metadata::IndexMetadata,
    npy::{read_integer_vector, write_header, Dtype, NpyHeader},
    posting_publish::{self, IndexWriter, MaintenanceFiles, POSTINGS as FILES},
};
use anyhow::{ensure, Context, Result};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

const RECORD_HEADER_BYTES: usize = 16;
const WRITE_BUFFER_BYTES: usize = 8 * 1024 * 1024;
pub const DEFAULT_PARTITION_BYTES: usize = 256 * 1024 * 1024;

pub struct CompactStats {
    pub total_embeddings: i64,
    pub num_active_passages: usize,
}

pub struct CompactionOptions {
    pub num_chunks: usize,
    pub num_centroids: usize,
    pub dim: usize,
    pub nbits: usize,
    pub partition_bytes: usize,
    pub cap_codec: bool,
}

pub(crate) struct PreparedPostings {
    pub(super) stage: tempfile::TempDir,
    pub(super) stats: CompactStats,
    pub(super) centroids: i64,
    pub(super) packed_dim: i64,
    pub(super) pid_dtype: Dtype,
    pub(super) cap_codec: bool,
}

impl PreparedPostings {
    pub(crate) fn stats(&self) -> &CompactStats {
        &self.stats
    }

    pub(crate) fn stage_empty_lists(&mut self, count: usize) -> Result<&Path> {
        let path = self.stage.path();
        let cells = usize::try_from(self.centroids)?
            .checked_add(count)
            .context("Centroid count overflow")?;
        let mut sizes = read_integer_vector(&path.join(FILES[2]))?;
        let mut offsets = read_integer_vector(&path.join(FILES[3]))?;
        sizes.resize(cells, 0);
        offsets.resize(cells + 1, self.stats.total_embeddings);
        write_array(&path.join(FILES[2]), &sizes)?;
        write_array(&path.join(FILES[3]), &offsets)?;
        self.centroids = i64::try_from(cells)?;
        Ok(path)
    }

    pub(crate) fn publish(
        self,
        writer: &IndexWriter,
        metadata: Option<&IndexMetadata>,
        maintenance: MaintenanceFiles,
    ) -> Result<CompactStats> {
        posting_publish::publish(
            writer,
            self.stage,
            self.stats.total_embeddings,
            self.centroids,
            self.packed_dim,
            metadata,
            maintenance,
        )?;
        Ok(self.stats)
    }
}

/// Rebuild the posting files from the supplied encoded chunks. The caller
/// resolves superseded document versions and updates index metadata.
pub fn compact_postings(
    index_path: &Path,
    options: &CompactionOptions,
    deleted: &HashSet<i64>,
    on_chunk: impl FnMut(),
) -> Result<CompactStats> {
    let writer = IndexWriter::lock(index_path)?;
    let stage = posting_publish::new_stage(index_path)?;
    prepare_postings(index_path, stage, options, deleted, on_chunk)?.publish(
        &writer,
        None,
        MaintenanceFiles {
            cap_scales: options.cap_codec,
            ..MaintenanceFiles::default()
        },
    )
}

pub(crate) fn prepare_postings(
    chunk_path: &Path,
    stage: tempfile::TempDir,
    options: &CompactionOptions,
    deleted: &HashSet<i64>,
    mut on_chunk: impl FnMut(),
) -> Result<PreparedPostings> {
    ensure!(
        matches!(options.nbits, 1 | 2 | 4),
        "Unsupported residual width"
    );
    ensure!(
        options.partition_bytes > 0,
        "Partition byte budget must be positive"
    );
    let values_per_byte = 8 / options.nbits;
    ensure!(
        options.dim > 0 && options.dim % values_per_byte == 0,
        "Invalid residual dimension"
    );
    let width = options.dim / values_per_byte;
    let cap_width = if options.cap_codec { 2 } else { 0 };
    let payload_width = width
        .checked_add(cap_width)
        .context("Compaction payload size overflow")?;
    let record_size = RECORD_HEADER_BYTES
        .checked_add(payload_width)
        .context("Compaction record size overflow")?;
    let records_per_partition = (options.partition_bytes / record_size).max(1);
    let mut counts = vec![0usize; options.num_centroids];
    let mut active = HashSet::new();
    let mut all_fit_i32 = true;

    for chunk in 0..options.num_chunks {
        visit_chunk(
            chunk_path,
            chunk,
            options.num_centroids,
            None,
            false,
            |pid| deleted.contains(&pid),
            |pid| {
                active.insert(pid);
            },
            |pid, cell, _, _| {
                all_fit_i32 &= pid_fits_i32(pid);
                counts[cell] = counts[cell]
                    .checked_add(1)
                    .context("Posting count overflow")?;
                Ok(())
            },
        )?;
        on_chunk();
    }
    let num_active_passages = active.len();
    drop(active);

    let mut offsets = vec![0usize];
    for &count in &counts {
        offsets.push(
            offsets
                .last()
                .unwrap()
                .checked_add(count)
                .context("Compacted count overflow")?,
        );
    }
    let rows = *offsets.last().unwrap();
    let total_embeddings = i64::try_from(rows)?;
    let mut partitions = PartitionWriter {
        root: stage.path(),
        records_per_partition,
        flush_bytes: WRITE_BUFFER_BYTES.min(options.partition_bytes),
        bytes: 0,
        pending: HashMap::new(),
    };
    let mut next = offsets[..counts.len()].to_vec();
    for chunk in 0..options.num_chunks {
        visit_chunk(
            chunk_path,
            chunk,
            options.num_centroids,
            Some(width),
            options.cap_codec,
            |pid| deleted.contains(&pid),
            |_| {},
            |pid, cell, residual, cap| {
                let ordinal = next[cell];
                ensure!(
                    ordinal < offsets[cell + 1],
                    "Posting counts changed during compaction"
                );
                next[cell] += 1;
                partitions.push(ordinal, pid, residual, cap)
            },
        )?;
        on_chunk();
    }
    ensure!(next == offsets[1..], "Compaction count mismatch");
    partitions.flush()?;

    let pid_dtype = pid_dtype_for_range(all_fit_i32);
    let mut pids = BufWriter::new(File::create(stage.path().join(FILES[0]))?);
    let mut residuals = BufWriter::new(File::create(stage.path().join(FILES[1]))?);
    write_header(&mut pids, pid_dtype, &[rows])?;
    write_header(&mut residuals, Dtype::U8, &[rows, width])?;
    let mut cap_scales = if options.cap_codec {
        let mut writer = BufWriter::new(File::create(stage.path().join(CAP_SCALES_COMPACTED))?);
        write_header(&mut writer, Dtype::U8, &[rows, 2])?;
        Some(writer)
    } else {
        None
    };
    for (partition, first) in (0..rows).step_by(records_per_partition).enumerate() {
        let count = records_per_partition.min(rows - first);
        let path = partition_path(stage.path(), partition);
        let (pid_bytes, residual_bytes, cap_bytes) =
            scatter_partition(&path, first, count, width, cap_width, pid_dtype)?;
        pids.write_all(&pid_bytes)?;
        residuals.write_all(&residual_bytes)?;
        if let Some(writer) = cap_scales.as_mut() {
            writer.write_all(&cap_bytes)?;
        }
        fs::remove_file(path)?;
    }
    pids.flush()?;
    residuals.flush()?;
    if let Some(mut writer) = cap_scales {
        writer.flush()?;
    }
    write_array(&stage.path().join(FILES[2]), &counts)?;
    write_array(&stage.path().join(FILES[3]), &offsets)?;

    Ok(PreparedPostings {
        stage,
        stats: CompactStats {
            total_embeddings,
            num_active_passages,
        },
        centroids: i64::try_from(options.num_centroids)?,
        packed_dim: i64::try_from(width)?,
        pid_dtype,
        cap_codec: options.cap_codec,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn visit_chunk(
    index_path: &Path,
    chunk: usize,
    centroids: usize,
    residual_width: Option<usize>,
    read_cap_scales: bool,
    mut skip_pid: impl FnMut(i64) -> bool,
    mut visit_document: impl FnMut(i64),
    mut visit_row: impl FnMut(i64, usize, &[u8], Option<&[u8; 2]>) -> Result<()>,
) -> Result<()> {
    let doclens = read_integer_vector(&index_path.join(format!("doclens.{chunk}.npy")))?;
    let pids = read_integer_vector(&index_path.join(format!("{chunk}.passage_ids.npy")))?;
    ensure!(
        doclens.len() == pids.len(),
        "Document count mismatch in chunk {chunk}"
    );

    let codes_path = index_path.join(format!("{chunk}.codes.npy"));
    let mut codes =
        File::open(&codes_path).with_context(|| format!("Opening {}", codes_path.display()))?;
    let header =
        NpyHeader::read(&mut codes).with_context(|| format!("Reading {}", codes_path.display()))?;
    ensure!(
        matches!(header.dtype, Dtype::I32 | Dtype::I64) && header.shape.len() == 1,
        "Invalid centroid codes in chunk {chunk}"
    );
    let code_width = header.dtype.element_size() as usize;
    let num_rows = doclens.iter().try_fold(0i64, |sum, &len| {
        ensure!(len >= 0, "Negative document length in chunk {chunk}");
        sum.checked_add(len)
            .context("Chunk document lengths overflow")
    })?;
    ensure!(
        header.shape == [num_rows],
        "Document lengths do not cover chunk {chunk}"
    );
    let mut codes = BufReader::new(codes);
    let mut residuals = if let Some(width) = residual_width {
        let path = index_path.join(format!("{chunk}.residuals.npy"));
        let mut file = File::open(&path).with_context(|| format!("Opening {}", path.display()))?;
        let header =
            NpyHeader::read(&mut file).with_context(|| format!("Reading {}", path.display()))?;
        ensure!(
            header.dtype == Dtype::U8 && header.shape == [num_rows, i64::try_from(width)?],
            "Invalid packed residual layout in chunk {chunk}"
        );
        Some(BufReader::new(file))
    } else {
        None
    };
    let mut cap_scales = if read_cap_scales {
        let path = index_path.join(cap_scales_chunk_file(chunk));
        let mut file = File::open(&path).with_context(|| format!("Opening {}", path.display()))?;
        let header =
            NpyHeader::read(&mut file).with_context(|| format!("Reading {}", path.display()))?;
        ensure!(
            header.dtype == Dtype::U8 && header.shape == [num_rows, 2],
            "Invalid cap_scales layout in chunk {chunk}"
        );
        Some(BufReader::new(file))
    } else {
        None
    };

    let mut code = [0; 8];
    let mut residual = vec![0; residual_width.unwrap_or(0)];
    let mut cap = [0u8; 2];
    for (pid, len) in pids.into_iter().zip(doclens) {
        if skip_pid(pid) {
            codes.seek_relative(
                len.checked_mul(code_width as i64)
                    .context("Code skip overflow")?,
            )?;
            if let Some(reader) = residuals.as_mut() {
                reader.seek_relative(
                    len.checked_mul(i64::try_from(residual.len())?)
                        .context("Residual skip overflow")?,
                )?;
            }
            if let Some(reader) = cap_scales.as_mut() {
                reader.seek_relative(len.checked_mul(2).context("Cap scales skip overflow")?)?;
            }
            continue;
        }
        visit_document(pid);
        for _ in 0..len {
            codes.read_exact(&mut code[..code_width])?;
            let cell = if code_width == 4 {
                i64::from(i32::from_ne_bytes(code[..4].try_into().unwrap()))
            } else {
                i64::from_ne_bytes(code)
            };
            let cell = usize::try_from(cell).context("Negative centroid code")?;
            ensure!(
                cell < centroids,
                "Centroid code {cell} out of range in chunk {chunk}"
            );
            if let Some(reader) = residuals.as_mut() {
                reader.read_exact(&mut residual)?;
            }
            let cap_ref = if let Some(reader) = cap_scales.as_mut() {
                reader.read_exact(&mut cap)?;
                Some(&cap)
            } else {
                None
            };
            visit_row(pid, cell, &residual, cap_ref)?;
        }
    }
    Ok(())
}

struct PartitionWriter<'a> {
    root: &'a Path,
    records_per_partition: usize,
    flush_bytes: usize,
    bytes: usize,
    pending: HashMap<usize, Vec<u8>>,
}

impl PartitionWriter<'_> {
    fn push(
        &mut self,
        ordinal: usize,
        pid: i64,
        residual: &[u8],
        cap: Option<&[u8; 2]>,
    ) -> Result<()> {
        let partition = ordinal / self.records_per_partition;
        let buffer = self.pending.entry(partition).or_default();
        buffer.extend_from_slice(&(ordinal as u64).to_le_bytes());
        buffer.extend_from_slice(&pid.to_le_bytes());
        buffer.extend_from_slice(residual);
        if let Some(cap) = cap {
            buffer.extend_from_slice(cap);
            self.bytes += 2;
        }
        self.bytes += RECORD_HEADER_BYTES + residual.len();
        if self.bytes >= self.flush_bytes {
            self.flush()?;
        }
        Ok(())
    }

    fn flush(&mut self) -> Result<()> {
        // Only one disk writer is opened at a time. Pending buffers are
        // released even when the next block targets different partitions.
        for (partition, buffer) in self.pending.drain() {
            let path = partition_path(self.root, partition);
            OpenOptions::new()
                .append(true)
                .create(true)
                .open(path)?
                .write_all(&buffer)?;
        }
        self.bytes = 0;
        Ok(())
    }
}

fn partition_path(root: &Path, partition: usize) -> PathBuf {
    root.join(format!("part-{partition}.bin"))
}

fn scatter_partition(
    path: &Path,
    first: usize,
    count: usize,
    width: usize,
    cap_width: usize,
    pid_dtype: Dtype,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    let record_size = RECORD_HEADER_BYTES + width + cap_width;
    let file = File::open(path)?;
    let bytes = count
        .checked_mul(record_size)
        .context("Compaction partition size overflow")?;
    ensure!(
        file.metadata()?.len() == bytes as u64,
        "Compaction partition count mismatch"
    );
    let pid_width = usize::try_from(pid_dtype.element_size())?;
    let mut pids = vec![0; count * pid_width];
    let mut residuals = vec![0; count * width];
    let mut cap_scales = vec![0; count * cap_width];
    let mut seen = vec![false; count];
    let mut reader = BufReader::new(file);
    let mut record = vec![0; record_size];
    for _ in 0..count {
        reader.read_exact(&mut record)?;
        let ordinal = usize::try_from(u64::from_le_bytes(record[..8].try_into().unwrap()))?;
        let local = ordinal
            .checked_sub(first)
            .filter(|&local| local < count)
            .context("Compaction ordinal outside partition")?;
        ensure!(!seen[local], "Duplicate compaction ordinal {ordinal}");
        seen[local] = true;
        let pid = i64::from_le_bytes(record[8..RECORD_HEADER_BYTES].try_into().unwrap());
        match pid_dtype {
            Dtype::I32 => {
                ensure!(
                    pid_fits_i32(pid),
                    "Compacted passage ID {pid} does not fit in nonnegative i32"
                );
                pids[local * 4..(local + 1) * 4].copy_from_slice(&(pid as i32).to_le_bytes());
            },
            Dtype::I64 => {
                pids[local * 8..(local + 1) * 8].copy_from_slice(&pid.to_le_bytes());
            },
            _ => anyhow::bail!("Unsupported compacted PID dtype"),
        }
        let res_end = RECORD_HEADER_BYTES + width;
        residuals[local * width..(local + 1) * width]
            .copy_from_slice(&record[RECORD_HEADER_BYTES..res_end]);
        if cap_width > 0 {
            cap_scales[local * cap_width..(local + 1) * cap_width]
                .copy_from_slice(&record[res_end..]);
        }
    }
    Ok((pids, residuals, cap_scales))
}

pub(super) fn write_array<T: Copy + TryInto<i64>>(path: &Path, entries: &[T]) -> Result<()> {
    let mut writer = BufWriter::new(File::create(path)?);
    write_header(&mut writer, Dtype::I64, &[entries.len()])?;
    for &entry in entries {
        let value = entry.try_into().ok().context("Posting count exceeds i64")?;
        writer.write_all(&value.to_le_bytes())?;
    }
    Ok(writer.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Seek;

    fn write_npy(path: &Path, dtype: Dtype, shape: &[usize], bytes: &[u8]) -> Result<()> {
        let mut file = File::create(path)?;
        write_header(&mut file, dtype, shape)?;
        file.write_all(bytes)?;
        Ok(())
    }

    fn chunk(
        root: &Path,
        idx: usize,
        codes: &[i32],
        pids: &[i64],
        lengths: &[i64],
        residuals: &[u8],
    ) -> Result<()> {
        let ints = |values: &[i64]| {
            values
                .iter()
                .flat_map(|x| x.to_le_bytes())
                .collect::<Vec<_>>()
        };
        let codes_bytes: Vec<_> = codes.iter().flat_map(|x| x.to_le_bytes()).collect();
        write_npy(
            &root.join(format!("{idx}.codes.npy")),
            Dtype::I32,
            &[codes.len()],
            &codes_bytes,
        )?;
        write_npy(
            &root.join(format!("{idx}.passage_ids.npy")),
            Dtype::I64,
            &[pids.len()],
            &ints(pids),
        )?;
        write_npy(
            &root.join(format!("doclens.{idx}.npy")),
            Dtype::I64,
            &[lengths.len()],
            &ints(lengths),
        )?;
        write_npy(
            &root.join(format!("{idx}.residuals.npy")),
            Dtype::U8,
            &[codes.len(), 2],
            residuals,
        )?;
        Ok(())
    }

    #[test]
    fn streams_old_chunks_in_stable_order_with_tombstones_and_small_partitions() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        let big_pid = 1 << 40;
        chunk(
            root,
            0,
            &[2, 0, 1, 2, 0, 1],
            &[big_pid, 7, 9, 10],
            &[3, 0, 1, 2],
            &(0..12).collect::<Vec<_>>(),
        )?;
        chunk(
            root,
            1,
            &[2, 1, 0, 2],
            &[big_pid, 11],
            &[2, 2],
            &(12..20).collect::<Vec<_>>(),
        )?;
        let repacked = root.join("residuals.repacked.compacted.npy");
        File::create(&repacked)?;
        let options = CompactionOptions {
            num_chunks: 2,
            num_centroids: 3,
            dim: 8,
            nbits: 2,
            partition_bytes: 36,
            cap_codec: false,
        };
        let mut ticks = 0;
        let stats = compact_postings(root, &options, &HashSet::from([9]), || ticks += 1)?;
        assert_eq!(ticks, 4);
        assert_eq!(stats.total_embeddings, 9);
        assert_eq!(stats.num_active_passages, 4);
        assert_eq!(
            read_integer_vector(&root.join(FILES[0]))?,
            [big_pid, 10, 11, big_pid, 10, big_pid, big_pid, big_pid, 11]
        );
        assert_eq!(read_integer_vector(&root.join(FILES[2]))?, [3, 3, 3]);
        assert_eq!(read_integer_vector(&root.join(FILES[3]))?, [0, 3, 6, 9]);
        let mut file = File::open(root.join(FILES[1]))?;
        let header = NpyHeader::read(&mut file)?;
        assert_eq!(header.shape, [9, 2]);
        assert_eq!(
            header.read_rows(&mut file, 0, 9)?,
            [2, 3, 8, 9, 16, 17, 4, 5, 10, 11, 14, 15, 0, 1, 12, 13, 18, 19]
        );
        assert!(!repacked.exists());

        // A bad second-pass input leaves the published generation intact.
        let original: Vec<_> = FILES
            .iter()
            .map(|name| fs::read(root.join(name)).unwrap())
            .collect();
        File::create(&repacked)?;
        write_npy(&root.join("1.residuals.npy"), Dtype::U8, &[4, 1], &[0; 4])?;
        assert!(compact_postings(root, &options, &HashSet::new(), || {}).is_err());
        assert!(repacked.exists());
        for (name, before) in FILES.iter().zip(original) {
            assert_eq!(fs::read(root.join(name))?, before);
        }
        Ok(())
    }

    #[test]
    fn scatter_rejects_duplicate_out_of_range_and_truncated_ordinals() -> Result<()> {
        let mut file = tempfile::NamedTempFile::new()?;
        for ordinals in [[5u64, 5], [5, 7]] {
            file.as_file_mut().set_len(0)?;
            file.rewind()?;
            for ordinal in ordinals {
                file.write_all(&ordinal.to_le_bytes())?;
                file.write_all(&[0; 10])?;
            }
            assert!(scatter_partition(file.path(), 5, 2, 2, 0, Dtype::I64).is_err());
        }
        file.as_file_mut().set_len(35)?;
        assert!(scatter_partition(file.path(), 5, 2, 2, 0, Dtype::I64).is_err());

        // Out-of-range PIDs are rejected when scattering as i32.
        file.as_file_mut().set_len(0)?;
        file.rewind()?;
        file.write_all(&5u64.to_le_bytes())?;
        file.write_all(&(i64::from(i32::MAX) + 1).to_le_bytes())?;
        file.write_all(&[0; 2])?;
        assert!(scatter_partition(file.path(), 5, 1, 2, 0, Dtype::I32).is_err());
        Ok(())
    }

    #[test]
    fn narrows_pids_to_i32_only_when_every_surviving_row_fits() -> Result<()> {
        let max_i32 = i64::from(i32::MAX);
        let over_i32 = max_i32 + 1;
        let options = CompactionOptions {
            num_chunks: 1,
            num_centroids: 2,
            dim: 8,
            nbits: 2,
            partition_bytes: 36,
            cap_codec: false,
        };

        // Zero rows -> narrowed to i32 with empty payload.
        let dir = tempfile::tempdir()?;
        chunk(dir.path(), 0, &[], &[], &[], &[])?;
        let stats = compact_postings(dir.path(), &options, &HashSet::new(), || {})?;
        assert_eq!(stats.total_embeddings, 0);
        let header = NpyHeader::open(&dir.path().join(FILES[0]))?;
        assert_eq!(header.dtype, Dtype::I32);
        assert_eq!(header.shape, [0]);
        assert_eq!(header.data_len, 0);

        // Exact i32::MAX boundary fits in i32.
        let dir = tempfile::tempdir()?;
        chunk(
            dir.path(),
            0,
            &[1, 0, 1],
            &[0, max_i32],
            &[1, 2],
            &[1, 2, 3, 4, 5, 6],
        )?;
        compact_postings(dir.path(), &options, &HashSet::new(), || {})?;
        let header = NpyHeader::open(&dir.path().join(FILES[0]))?;
        assert_eq!(header.dtype, Dtype::I32);
        assert_eq!(header.data_len, 3 * 4);
        assert_eq!(
            read_integer_vector(&dir.path().join(FILES[0]))?,
            [max_i32, 0, max_i32]
        );

        // i32::MAX + 1 promotes to i64.
        let dir = tempfile::tempdir()?;
        chunk(
            dir.path(),
            0,
            &[1, 0, 1],
            &[0, over_i32],
            &[1, 2],
            &[1, 2, 3, 4, 5, 6],
        )?;
        compact_postings(dir.path(), &options, &HashSet::new(), || {})?;
        let header = NpyHeader::open(&dir.path().join(FILES[0]))?;
        assert_eq!(header.dtype, Dtype::I64);
        assert_eq!(header.data_len, 3 * 8);
        assert_eq!(
            read_integer_vector(&dir.path().join(FILES[0]))?,
            [over_i32, 0, over_i32]
        );

        // Deleting i32::MAX + 1 narrows surviving rows back to i32.
        compact_postings(dir.path(), &options, &HashSet::from([over_i32]), || {})?;
        let header = NpyHeader::open(&dir.path().join(FILES[0]))?;
        assert_eq!(header.dtype, Dtype::I32);
        assert_eq!(header.data_len, 4);
        assert_eq!(read_integer_vector(&dir.path().join(FILES[0]))?, [0]);

        // Negative PIDs stay i64.
        let dir = tempfile::tempdir()?;
        chunk(dir.path(), 0, &[0, 1], &[-1, 4], &[1, 1], &[1, 2, 3, 4])?;
        compact_postings(dir.path(), &options, &HashSet::new(), || {})?;
        assert_eq!(
            NpyHeader::open(&dir.path().join(FILES[0]))?.dtype,
            Dtype::I64
        );
        assert_eq!(read_integer_vector(&dir.path().join(FILES[0]))?, [-1, 4]);
        Ok(())
    }
}
