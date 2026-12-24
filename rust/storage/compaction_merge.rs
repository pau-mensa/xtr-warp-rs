//! Stream existing compacted rows into a staged incremental posting generation.

use super::compaction::{visit_chunk, write_array, CompactStats, PreparedPostings};
use super::npy::{read_integer_vector, write_header, Dtype, NpyHeader};
use super::posting_publish::{new_stage, IndexWriter, MaintenanceFiles, POSTINGS};
use anyhow::{ensure, Context, Result};
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;
use tempfile::TempDir;

const BLOCK_BYTES: usize = 1024 * 1024;

/// Posting lists built from newly encoded chunks, in source row order.
pub struct PartialCompacted {
    pub centroid_pids: Vec<Vec<i64>>,
    pub centroid_residuals: Vec<Vec<u8>>,
    pub centroid_counts: Vec<i64>,
    pub num_active_passages: usize,
    pub total_embeddings: i64,
}

pub fn build_partial_compacted(
    index_path: &Path,
    start_chunk: usize,
    end_chunk: usize,
    num_centroids: usize,
    residual_dim: usize,
    deleted_pids: &HashSet<i64>,
    include_only_pids: Option<&HashSet<i64>>,
) -> Result<PartialCompacted> {
    let mut centroid_pids = vec![Vec::new(); num_centroids];
    let mut centroid_residuals = vec![Vec::new(); num_centroids];
    let mut active = HashSet::new();
    for chunk in start_chunk..end_chunk {
        visit_chunk(
            index_path,
            chunk,
            num_centroids,
            Some(residual_dim),
            |pid| {
                deleted_pids.contains(&pid)
                    || include_only_pids.is_some_and(|pids| !pids.contains(&pid))
            },
            |pid| {
                active.insert(pid);
            },
            |pid, cell, residual| {
                centroid_pids[cell].push(pid);
                centroid_residuals[cell].extend_from_slice(residual);
                Ok(())
            },
        )?;
    }
    let centroid_counts: Vec<i64> = centroid_pids
        .iter()
        .map(|pids| i64::try_from(pids.len()))
        .collect::<Result<_, _>>()?;
    let total_embeddings = centroid_counts.iter().try_fold(0i64, |sum, &rows| {
        sum.checked_add(rows)
            .context("Incremental posting count overflow")
    })?;
    Ok(PartialCompacted {
        centroid_pids,
        centroid_residuals,
        centroid_counts,
        num_active_passages: active.len(),
        total_embeddings,
    })
}

/// Rewrite the compacted posting arrays, filtering old PIDs before appending
/// new rows. Callers publishing index metadata use the staged writer below.
pub fn merge_postings(
    index_path: &Path,
    partial: &PartialCompacted,
    removed: &HashSet<i64>,
    num_centroids: usize,
    packed_dim: usize,
) -> Result<CompactStats> {
    let writer = IndexWriter::lock(index_path)?;
    prepare_incremental_postings(
        index_path,
        new_stage(index_path)?,
        partial,
        removed,
        num_centroids,
        packed_dim,
    )?
    .publish(&writer, None, MaintenanceFiles::default())
}

pub(crate) fn prepare_incremental_postings(
    index_path: &Path,
    stage: TempDir,
    partial: &PartialCompacted,
    removed: &HashSet<i64>,
    num_centroids: usize,
    packed_dim: usize,
) -> Result<PreparedPostings> {
    ensure!(
        partial.centroid_counts.len() == num_centroids
            && partial.centroid_pids.len() == num_centroids
            && partial.centroid_residuals.len() == num_centroids,
        "Posting sizes do not match centroid count"
    );
    let counts = partial
        .centroid_pids
        .iter()
        .enumerate()
        .map(|(cell, pids)| {
            let rows = pids.len();
            ensure!(
                i64::try_from(rows)? == partial.centroid_counts[cell]
                    && rows.checked_mul(packed_dim) == Some(partial.centroid_residuals[cell].len()),
                "Invalid appended postings for centroid {cell}"
            );
            Ok(rows)
        })
        .collect::<Result<Vec<_>>>()?;
    prepare_merge(
        index_path,
        stage,
        removed,
        packed_dim,
        &counts,
        |cell, _, out| {
            let appended = &partial.centroid_pids[cell];
            for &pid in appended {
                out.active.insert(pid);
                out.pids.write_all(&pid.to_le_bytes())?;
            }
            out.residuals.write_all(&partial.centroid_residuals[cell])?;
            Ok(())
        },
        HashSet::new(),
    )
}

/// Stream both the existing postings and the disk-partitioned new postings.
pub(crate) fn prepare_staged_incremental_postings(
    index_path: &Path,
    stage: TempDir,
    delta: PreparedPostings,
    removed: &HashSet<i64>,
    empty_passages: HashSet<i64>,
) -> Result<PreparedPostings> {
    let root = delta.stage.path();
    let packed_dim = usize::try_from(delta.packed_dim)?;
    let counts = posting_sizes(root)?;
    let rows = counts.iter().try_fold(0i64, |sum, &count| {
        sum.checked_add(i64::try_from(count)?)
            .context("Posting count overflow")
    })?;
    ensure!(
        rows == delta.stats.total_embeddings && counts.len() == usize::try_from(delta.centroids)?,
        "Invalid incremental posting counts"
    );
    let mut pids = File::open(root.join(POSTINGS[0]))?;
    let pid_header = NpyHeader::read(&mut pids)?;
    let mut residuals = File::open(root.join(POSTINGS[1]))?;
    let res_header = NpyHeader::read(&mut residuals)?;
    ensure!(
        pid_header.dtype == Dtype::I64
            && pid_header.shape == [rows]
            && res_header.dtype == Dtype::U8
            && res_header.shape == [rows, delta.packed_dim],
        "Invalid incremental posting layout"
    );
    let mut pids = BufReader::with_capacity(BLOCK_BYTES, pids);
    let mut residuals = BufReader::with_capacity(BLOCK_BYTES, residuals);
    prepare_merge(
        index_path,
        stage,
        removed,
        packed_dim,
        &counts,
        |cell, block, out| {
            for start in (0..counts[cell]).step_by(block.len() / 8) {
                let count = (block.len() / 8).min(counts[cell] - start);
                let block = &mut block[..count * 8];
                pids.read_exact(block)?;
                out.active.extend(block.chunks_exact(8).map(decode_pid));
                out.pids.write_all(block)?;
                copy_bytes(&mut residuals, &mut out.residuals, count * packed_dim)?;
            }
            Ok(())
        },
        empty_passages,
    )
}

fn posting_sizes(root: &Path) -> Result<Vec<usize>> {
    read_integer_vector(&root.join(POSTINGS[2]))?
        .into_iter()
        .map(|count| Ok(usize::try_from(count)?))
        .collect()
}

struct PostingOutput {
    pids: BufWriter<File>,
    residuals: BufWriter<File>,
    active: HashSet<i64>,
}

fn prepare_merge(
    index_path: &Path,
    stage: TempDir,
    removed: &HashSet<i64>,
    packed_dim: usize,
    appended: &[usize],
    mut append_cell: impl FnMut(usize, &mut [u8], &mut PostingOutput) -> Result<()>,
    empty_passages: HashSet<i64>,
) -> Result<PreparedPostings> {
    ensure!(packed_dim > 0, "Invalid residual dimension");
    let old_sizes = posting_sizes(index_path)?;
    let num_centroids = appended.len();
    ensure!(
        old_sizes.len() == num_centroids,
        "Posting sizes do not match centroid count"
    );

    let mut old_offsets = vec![0usize];
    for &count in &old_sizes {
        old_offsets.push(
            old_offsets
                .last()
                .unwrap()
                .checked_add(count)
                .context("Posting count overflow")?,
        );
    }
    let offsets_path = index_path.join(POSTINGS[3]);
    if offsets_path.try_exists()? {
        let saved = read_integer_vector(&offsets_path)?;
        ensure!(
            saved.len() == old_offsets.len()
                && saved
                    .iter()
                    .zip(&old_offsets)
                    .all(|(&stored, &offset)| usize::try_from(stored) == Ok(offset)),
            "Persisted offsets do not match centroid sizes"
        );
    }

    let mut pids = File::open(index_path.join(POSTINGS[0]))?;
    let pid_header = NpyHeader::read(&mut pids)?;
    let old_rows = i64::try_from(*old_offsets.last().unwrap())?;
    ensure!(
        matches!(pid_header.dtype, Dtype::I32 | Dtype::I64) && pid_header.shape == [old_rows],
        "Invalid compacted PID layout"
    );
    let mut residuals = File::open(index_path.join(POSTINGS[1]))?;
    let res_header = NpyHeader::read(&mut residuals)?;
    let packed_width = i64::try_from(packed_dim)?;
    ensure!(
        res_header.dtype == Dtype::U8 && res_header.shape == [old_rows, packed_width],
        "Invalid compacted residual layout"
    );

    let mut pids = BufReader::with_capacity(BLOCK_BYTES, pids);
    let mut residuals = BufReader::with_capacity(BLOCK_BYTES, residuals);
    let pid_width = usize::try_from(pid_header.dtype.element_size())?;
    let block_rows = (BLOCK_BYTES / packed_dim.max(8)).max(1);
    let mut pid_block = vec![0; block_rows * 8];
    let mut res_block = vec![0; block_rows * packed_dim];

    let mut sizes = Vec::with_capacity(num_centroids);
    let mut offsets = vec![0usize];
    for (cell, &old_count) in old_sizes.iter().enumerate() {
        let old_kept = if removed.is_empty() {
            old_count
        } else {
            let mut kept = 0;
            for start in (0..old_count).step_by(block_rows) {
                let rows = block_rows.min(old_count - start);
                let block = &mut pid_block[..rows * pid_width];
                pids.read_exact(block)?;
                kept += block
                    .chunks_exact(pid_width)
                    .filter(|bytes| !removed.contains(&decode_pid(bytes)))
                    .count();
            }
            kept
        };
        let count = old_kept
            .checked_add(appended[cell])
            .context("Centroid posting count overflow")?;
        sizes.push(count);
        offsets.push(
            offsets
                .last()
                .unwrap()
                .checked_add(count)
                .context("Posting count overflow")?,
        );
    }
    if !removed.is_empty() {
        pids.seek(SeekFrom::Start(pid_header.data_offset))?;
    }

    let rows = *offsets.last().unwrap();
    let mut out = PostingOutput {
        pids: BufWriter::with_capacity(BLOCK_BYTES, File::create(stage.path().join(POSTINGS[0]))?),
        residuals: BufWriter::with_capacity(
            BLOCK_BYTES,
            File::create(stage.path().join(POSTINGS[1]))?,
        ),
        active: empty_passages,
    };
    write_header(&mut out.pids, Dtype::I64, &[rows])?;
    write_header(&mut out.residuals, Dtype::U8, &[rows, packed_dim])?;

    for cell in 0..num_centroids {
        let mut old_written = 0;
        for start in (0..old_sizes[cell]).step_by(block_rows) {
            let count = block_rows.min(old_sizes[cell] - start);
            let block = &mut pid_block[..count * pid_width];
            pids.read_exact(block)?;
            let bytes = count * packed_dim;
            if removed.is_empty() {
                if pid_width == 8 && cfg!(target_endian = "little") {
                    out.active
                        .extend(block.chunks_exact(pid_width).map(decode_pid));
                    out.pids.write_all(block)?;
                } else {
                    for value in block.chunks_exact(pid_width) {
                        let pid = decode_pid(value);
                        out.active.insert(pid);
                        out.pids.write_all(&pid.to_le_bytes())?;
                    }
                }
                copy_bytes(&mut residuals, &mut out.residuals, bytes)?;
                old_written += count;
            } else {
                let packed = &mut res_block[..bytes];
                residuals.read_exact(packed)?;
                for (value, residual) in block
                    .chunks_exact(pid_width)
                    .zip(packed.chunks_exact(packed_dim))
                {
                    let pid = decode_pid(value);
                    if !removed.contains(&pid) {
                        out.active.insert(pid);
                        out.pids.write_all(&pid.to_le_bytes())?;
                        out.residuals.write_all(residual)?;
                        old_written += 1;
                    }
                }
            }
        }

        ensure!(
            old_written + appended[cell] == sizes[cell],
            "Posting count changed during merge"
        );
        append_cell(cell, &mut pid_block, &mut out)?;
    }
    out.pids.flush()?;
    out.residuals.flush()?;
    write_array(&stage.path().join(POSTINGS[2]), &sizes)?;
    write_array(&stage.path().join(POSTINGS[3]), &offsets)?;

    Ok(PreparedPostings {
        stage,
        stats: CompactStats {
            total_embeddings: i64::try_from(rows)?,
            num_active_passages: out.active.len(),
        },
        centroids: i64::try_from(num_centroids)?,
        packed_dim: packed_width,
    })
}

fn copy_bytes(input: &mut impl Read, output: &mut impl Write, len: usize) -> Result<()> {
    let len = u64::try_from(len)?;
    ensure!(
        io::copy(&mut input.take(len), output)? == len,
        "Truncated posting residuals"
    );
    Ok(())
}

fn decode_pid(bytes: &[u8]) -> i64 {
    if bytes.len() == 4 {
        i64::from(i32::from_ne_bytes(bytes.try_into().unwrap()))
    } else {
        i64::from_ne_bytes(bytes.try_into().unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_legacy_pids_and_preserves_old_open_payloads() -> Result<()> {
        for removed in [HashSet::new(), HashSet::from([5])] {
            let dir = tempfile::tempdir()?;
            let root = dir.path();
            let files = POSTINGS.map(|name| root.join(name));
            let (mut old_pids, mut old_residuals) =
                (File::create(&files[0])?, File::create(&files[1])?);
            let wide_count = BLOCK_BYTES / 4 + 1;
            let old_count = wide_count + 5;
            write_header(&mut old_pids, Dtype::I32, &[old_count])?;
            write_header(&mut old_residuals, Dtype::U8, &[old_count, 4])?;
            // Repeat PID 5 across a buffer boundary and in a second centroid.
            old_pids.write_all(&vec![5i32.to_le_bytes(); wide_count].concat())?;
            old_residuals.write_all(&vec![18; wide_count * 4])?;
            for pid in [3i32, 5, 8, 8, 9] {
                old_pids.write_all(&pid.to_le_bytes())?;
                old_residuals.write_all(&[pid as u8; 4])?;
            }
            write_array(&files[2], &[wide_count + 1, 4, 0])?;
            write_array(&files[3], &[0, wide_count + 1, old_count, old_count])?;
            let mut original = File::open(&files[1])?;
            let original_header = NpyHeader::read(&mut original)?;

            let big_pid = 1 << 40;
            let partial = PartialCompacted {
                centroid_pids: vec![vec![big_pid], vec![], vec![5]],
                centroid_residuals: vec![vec![14; 4], vec![], vec![16; 4]],
                centroid_counts: vec![1, 0, 1],
                num_active_passages: 2,
                total_embeddings: 2,
            };
            let stats = merge_postings(root, &partial, &removed, 3, 4)?;
            let kept = if removed.is_empty() { wide_count } else { 0 };
            let maybe_five = usize::from(removed.is_empty());
            assert_eq!(
                stats.total_embeddings,
                i64::try_from(kept + 6 + maybe_five)?
            );
            assert_eq!(stats.num_active_passages, 5);
            let mut pids = vec![5; kept];
            let mut residuals = vec![18; kept * 4];
            pids.extend([3, big_pid]);
            residuals.extend([3; 4]);
            residuals.extend([14; 4]);
            if maybe_five == 1 {
                pids.push(5);
                residuals.extend([5; 4]);
            }
            pids.extend([8, 8, 9, 5]);
            residuals.extend([8; 8]);
            residuals.extend([9; 4]);
            residuals.extend([16; 4]);
            assert_eq!(read_integer_vector(&files[0])?, pids);
            assert_eq!(
                read_integer_vector(&files[2])?,
                [i64::try_from(kept + 2)?, i64::try_from(3 + maybe_five)?, 1]
            );
            let mut file = File::open(&files[1])?;
            let header = NpyHeader::read(&mut file)?;
            assert_eq!(
                header.read_rows(&mut file, 0, stats.total_embeddings)?,
                residuals
            );
            assert_eq!(
                original_header.read_rows(&mut original, i64::try_from(old_count - 1)?, 1)?,
                [9; 4]
            );
        }
        Ok(())
    }
}
