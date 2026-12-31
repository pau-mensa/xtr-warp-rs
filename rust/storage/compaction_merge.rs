//! Stream existing compacted rows into a staged incremental posting generation.

use super::cap_codec::CAP_SCALES_COMPACTED;
use super::compacted::{decode_pid, open_compacted_pids, write_pid};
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
const PID_WIDTH: usize = 4;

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
            false,
            |pid| {
                deleted_pids.contains(&pid)
                    || include_only_pids.is_some_and(|pids| !pids.contains(&pid))
            },
            |pid| {
                active.insert(pid);
            },
            |pid, cell, residual, _| {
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
        false,
        &counts,
        |cell, _, out| {
            for &pid in &partial.centroid_pids[cell] {
                out.active.insert(pid);
                write_pid(&mut out.pids, pid)?;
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
    let cap_codec = delta.cap_codec;
    let counts = posting_sizes(root)?;
    let rows = counts.iter().try_fold(0i64, |sum, &count| {
        sum.checked_add(i64::try_from(count)?)
            .context("Posting count overflow")
    })?;
    ensure!(
        rows == delta.stats.total_embeddings && counts.len() == usize::try_from(delta.centroids)?,
        "Invalid incremental posting counts"
    );
    let (pids, _) = open_compacted_pids(&root.join(POSTINGS[0]), rows)?;
    let mut residuals = File::open(root.join(POSTINGS[1]))?;
    let res_header = NpyHeader::read(&mut residuals)?;
    ensure!(
        res_header.dtype == Dtype::U8 && res_header.shape == [rows, delta.packed_dim],
        "Invalid incremental posting layout"
    );
    let mut delta_cap = if cap_codec {
        let mut file = File::open(root.join(CAP_SCALES_COMPACTED))?;
        let header = NpyHeader::read(&mut file)?;
        ensure!(
            header.dtype == Dtype::U8 && header.shape == [rows, 2],
            "Invalid incremental cap_scales layout"
        );
        Some(BufReader::with_capacity(BLOCK_BYTES, file))
    } else {
        None
    };
    let mut pids = BufReader::with_capacity(BLOCK_BYTES, pids);
    let mut residuals = BufReader::with_capacity(BLOCK_BYTES, residuals);
    prepare_merge(
        index_path,
        stage,
        removed,
        packed_dim,
        cap_codec,
        &counts,
        |cell, block, out| {
            let max_rows = (block.len() / PID_WIDTH).max(1);
            for start in (0..counts[cell]).step_by(max_rows) {
                let count = max_rows.min(counts[cell] - start);
                let block = &mut block[..count * PID_WIDTH];
                pids.read_exact(block)?;
                out.active
                    .extend(block.chunks_exact(PID_WIDTH).map(decode_pid));
                out.pids.write_all(block)?;
                copy_bytes(&mut residuals, &mut out.residuals, count * packed_dim)?;
                if let (Some(src_cap), Some(dst_cap)) =
                    (delta_cap.as_mut(), out.cap_scales.as_mut())
                {
                    copy_bytes(src_cap, dst_cap, count * 2)?;
                }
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
    cap_scales: Option<BufWriter<File>>,
    active: HashSet<i64>,
}

#[allow(clippy::too_many_arguments)]
fn prepare_merge(
    index_path: &Path,
    stage: TempDir,
    removed: &HashSet<i64>,
    packed_dim: usize,
    cap_codec: bool,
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

    let old_rows = i64::try_from(*old_offsets.last().unwrap())?;
    let (pids, pid_header) = open_compacted_pids(&index_path.join(POSTINGS[0]), old_rows)?;
    let mut residuals = File::open(index_path.join(POSTINGS[1]))?;
    let res_header = NpyHeader::read(&mut residuals)?;
    let packed_width = i64::try_from(packed_dim)?;
    ensure!(
        res_header.dtype == Dtype::U8 && res_header.shape == [old_rows, packed_width],
        "Invalid compacted residual layout"
    );

    let mut pids = BufReader::with_capacity(BLOCK_BYTES, pids);
    let mut residuals = BufReader::with_capacity(BLOCK_BYTES, residuals);
    let mut old_cap = if cap_codec {
        let mut file = File::open(index_path.join(CAP_SCALES_COMPACTED))?;
        let header = NpyHeader::read(&mut file)?;
        ensure!(
            header.dtype == Dtype::U8 && header.shape == [old_rows, 2],
            "Invalid compacted cap_scales layout"
        );
        Some(BufReader::with_capacity(BLOCK_BYTES, file))
    } else {
        None
    };
    let block_rows = (BLOCK_BYTES / packed_dim.max(PID_WIDTH)).max(1);
    let mut pid_block = vec![0; block_rows * PID_WIDTH];
    let mut res_block = vec![0; block_rows * packed_dim];
    let mut cap_block = vec![0; if cap_codec { block_rows * 2 } else { 0 }];

    let mut sizes = Vec::with_capacity(num_centroids);
    let mut offsets = vec![0usize];
    for (cell, &old_count) in old_sizes.iter().enumerate() {
        let old_kept = if removed.is_empty() {
            old_count
        } else {
            let mut kept = 0;
            for start in (0..old_count).step_by(block_rows) {
                let rows = block_rows.min(old_count - start);
                let block = &mut pid_block[..rows * PID_WIDTH];
                pids.read_exact(block)?;
                for bytes in block.chunks_exact(PID_WIDTH) {
                    if !removed.contains(&decode_pid(bytes)) {
                        kept += 1;
                    }
                }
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
        cap_scales: if cap_codec {
            Some(BufWriter::with_capacity(
                BLOCK_BYTES,
                File::create(stage.path().join(CAP_SCALES_COMPACTED))?,
            ))
        } else {
            None
        },
        active: empty_passages,
    };
    write_header(&mut out.pids, Dtype::I32, &[rows])?;
    write_header(&mut out.residuals, Dtype::U8, &[rows, packed_dim])?;
    if let Some(writer) = out.cap_scales.as_mut() {
        write_header(writer, Dtype::U8, &[rows, 2])?;
    }

    for cell in 0..num_centroids {
        let mut old_written = 0;
        for start in (0..old_sizes[cell]).step_by(block_rows) {
            let count = block_rows.min(old_sizes[cell] - start);
            let block = &mut pid_block[..count * PID_WIDTH];
            pids.read_exact(block)?;
            let bytes = count * packed_dim;
            if removed.is_empty() {
                out.active
                    .extend(block.chunks_exact(PID_WIDTH).map(decode_pid));
                out.pids.write_all(block)?;
                copy_bytes(&mut residuals, &mut out.residuals, bytes)?;
                if let (Some(src_cap), Some(dst_cap)) = (old_cap.as_mut(), out.cap_scales.as_mut())
                {
                    copy_bytes(src_cap, dst_cap, count * 2)?;
                }
                old_written += count;
            } else {
                let packed = &mut res_block[..bytes];
                residuals.read_exact(packed)?;
                if let Some(src_cap) = old_cap.as_mut() {
                    src_cap.read_exact(&mut cap_block[..count * 2])?;
                }
                for (row_idx, (value, residual)) in block
                    .chunks_exact(PID_WIDTH)
                    .zip(packed.chunks_exact(packed_dim))
                    .enumerate()
                {
                    let pid = decode_pid(value);
                    if !removed.contains(&pid) {
                        out.active.insert(pid);
                        out.pids.write_all(value)?;
                        out.residuals.write_all(residual)?;
                        if let Some(dst_cap) = out.cap_scales.as_mut() {
                            dst_cap.write_all(&cap_block[row_idx * 2..(row_idx + 1) * 2])?;
                        }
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
    if let Some(mut writer) = out.cap_scales {
        writer.flush()?;
    }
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
        cap_codec,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_i32_pids_and_preserves_old_open_payloads() -> Result<()> {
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

            let high_pid = i64::from(i32::MAX);
            let partial = PartialCompacted {
                centroid_pids: vec![vec![high_pid], vec![], vec![5]],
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
            pids.extend([3, high_pid]);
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
            assert_eq!(NpyHeader::open(&files[0])?.dtype, Dtype::I32);
        }
        Ok(())
    }
}
