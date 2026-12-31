//! Native full maintenance over the standard chunk files.

use super::anisotropy::{project_tangent_rows_f32, ANGULAR_CENTROIDS_FILE};
use super::codec::write_f32;
use crate::backend::cpu::{codec_stats::nearest_rank_75, residual::decode_packed_bytes};
use crate::storage::{
    cap_codec::{cap_scales_chunk_file, load_dim_scales},
    chunk::{chunk_files, ChunkMetadata},
    compacted::CompactedLayout,
    compaction::{prepare_postings, CompactionOptions, DEFAULT_PARTITION_BYTES},
    metadata::IndexMetadata,
    npy::{read_floats, read_integer_vector, write_header, Dtype, NpyHeader},
    pole::POLE_FILE,
    posting_publish::{new_stage, publish, stage_file, IndexWriter, MaintenanceFiles, POSTINGS},
    tombstones::load_tombstones,
};
use anyhow::{ensure, Context, Result};
use half::f16;
use std::collections::HashSet;
use std::fs::File;
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Range;
use std::path::Path;

const ARRAY_BLOCK_ROWS: i64 = 4096;
const THRESHOLD_SAMPLE_ROWS: i64 = 50_000;

/// Append empty posting lists and their centroids to an existing codebook.
pub fn append_centroids(index_path: &Path, values: &[f32], dim: usize) -> Result<()> {
    ensure!(
        dim > 0 && values.len() % dim == 0,
        "Invalid new centroid layout"
    );
    if values.is_empty() {
        return Ok(());
    }
    let writer = IndexWriter::lock(index_path)?;
    let CompactedLayout {
        mut metadata,
        mut sizes,
        mut offsets,
        packed_dim,
        ..
    } = CompactedLayout::open_locked_for_mutation(index_path)?;
    ensure!(
        metadata.dim == dim,
        "New centroid dimension does not match the saved codec"
    );
    metadata.num_centroids = metadata
        .num_centroids
        .checked_add(values.len() / dim)
        .context("Centroid count overflow")?;
    let boundaries = metadata
        .num_centroids
        .checked_add(1)
        .context("Centroid count overflow")?;
    sizes.resize(metadata.num_centroids, 0);
    offsets.resize(boundaries, metadata.num_embeddings);

    let stage = new_stage(index_path)?;
    stage_centroid_table(
        index_path,
        stage.path(),
        values,
        dim,
        metadata.num_centroids,
    )?;
    let mut angular_centroids = false;
    if index_path.join(ANGULAR_CENTROIDS_FILE).try_exists()?
        && index_path.join(POLE_FILE).try_exists()?
    {
        let pole = read_floats(&index_path.join(POLE_FILE), &[i64::try_from(dim)?])?;
        let tangent = project_tangent_rows_f32(values, dim, &pole);
        stage_centroid_file(
            index_path,
            stage.path(),
            ANGULAR_CENTROIDS_FILE,
            &tangent,
            dim,
            metadata.num_centroids,
        )?;
        angular_centroids = true;
    }
    write_integers(&stage.path().join(POSTINGS[2]), &sizes)?;
    write_integers(&stage.path().join(POSTINGS[3]), &offsets)?;
    publish(
        &writer,
        stage,
        metadata.num_embeddings,
        i64::try_from(metadata.num_centroids)?,
        packed_dim,
        Some(&metadata),
        MaintenanceFiles {
            centroid_growth: true,
            angular_centroids,
            ..MaintenanceFiles::default()
        },
    )
}

pub(super) fn stage_centroid_table(
    index: &Path,
    stage: &Path,
    values: &[f32],
    dim: usize,
    count: usize,
) -> Result<()> {
    stage_centroid_file(index, stage, "centroids.npy", values, dim, count)
}

pub(super) fn stage_centroid_file(
    index: &Path,
    stage: &Path,
    name: &str,
    values: &[f32],
    dim: usize,
    count: usize,
) -> Result<()> {
    let mut existing = File::open(index.join(name))?;
    let header = NpyHeader::read(&mut existing)?;
    let mut out = BufWriter::new(File::create(stage.join(name))?);
    write_header(&mut out, header.dtype, &[count, dim])?;
    ensure!(
        io::copy(&mut existing, &mut out)? == header.data_len,
        "Truncated existing centroid payload"
    );
    for &value in values {
        let value = f16::from_f32(value);
        ensure!(
            value.is_finite(),
            "New centroid values must be finite in FP16"
        );
        match header.dtype {
            Dtype::F16 => out.write_all(&value.to_bits().to_le_bytes())?,
            Dtype::F32 => out.write_all(&value.to_f32().to_le_bytes())?,
            Dtype::F64 => out.write_all(&value.to_f64().to_le_bytes())?,
            _ => anyhow::bail!("Expected a floating-point centroid table"),
        }
    }
    out.flush()?;
    Ok(())
}

/// Reclaim tombstoned and superseded passages and republish the index.
pub fn compact(index_path: &Path) -> Result<()> {
    compact_on_device(index_path, super::BuildDevice::Cpu { num_threads: 1 })
}

pub(crate) fn compact_on_device(index_path: &Path, device: super::BuildDevice) -> Result<()> {
    compact_with_progress(index_path, device, |_| ())
}

fn compact_with_progress(
    index_path: &Path,
    device: super::BuildDevice,
    mut on_chunk: impl FnMut(usize),
) -> Result<()> {
    let writer = IndexWriter::lock(index_path)?;
    let mut metadata = IndexMetadata::load(index_path)?;
    ensure!(
        matches!(metadata.nbits, 1 | 2 | 4),
        "Unsupported residual width"
    );
    let values_per_byte = 8 / usize::from(metadata.nbits);
    ensure!(
        metadata.dim > 0 && metadata.dim % values_per_byte == 0,
        "Invalid residual dimension"
    );
    let packed_dim = i64::try_from(metadata.dim / values_per_byte)?;
    let has_cap = metadata.cap_codec.is_some();
    let deleted = load_tombstones(index_path)?;
    let stage = new_stage(index_path)?;
    let staged_path = stage.path().to_path_buf();
    let previous_chunks = metadata.num_chunks;
    metadata.num_chunks = filter_chunks(
        index_path,
        stage.path(),
        previous_chunks,
        &deleted,
        packed_dim,
        has_cap,
    )?;
    let (pruned, angular_pruned) = prune_centroids(index_path, stage.path(), &metadata)?;
    if let Some(count) = pruned {
        metadata.num_centroids = count;
    }
    let codec_stats = recalibrate(index_path, stage.path(), &metadata, packed_dim, device)?;
    let prepared = prepare_postings(
        &staged_path,
        stage,
        &CompactionOptions {
            num_chunks: metadata.num_chunks,
            num_centroids: metadata.num_centroids,
            dim: metadata.dim,
            nbits: usize::from(metadata.nbits),
            partition_bytes: DEFAULT_PARTITION_BYTES,
            cap_codec: has_cap,
        },
        &HashSet::new(),
        || on_chunk(metadata.num_chunks),
    )?;
    let stats = prepared.stats();
    metadata.num_embeddings = stats.total_embeddings;
    metadata.num_passages = stats.num_active_passages;
    metadata.avg_doclen = if metadata.num_passages == 0 {
        0.0
    } else {
        metadata.num_embeddings as f64 / metadata.num_passages as f64
    };
    prepared.publish(
        &writer,
        Some(&metadata),
        MaintenanceFiles {
            previous_chunks: Some(previous_chunks),
            centroids: pruned.is_some(),
            angular_centroids: angular_pruned,
            codec_stats,
            cap_scales: has_cap,
            clear_tombstones: deleted.into_iter().collect(),
            ..MaintenanceFiles::default()
        },
    )?;
    Ok(())
}

fn filter_chunks(
    root: &Path,
    stage: &Path,
    num_chunks: usize,
    deleted: &HashSet<i64>,
    packed_dim: i64,
    has_cap: bool,
) -> Result<usize> {
    let mut seen = HashSet::new();
    let mut removed = vec![Vec::new(); num_chunks];
    for chunk in (0..num_chunks).rev() {
        let pids = read_integer_vector(&root.join(format!("{chunk}.passage_ids.npy")))?;
        for (doc, pid) in pids.into_iter().enumerate().rev() {
            if deleted.contains(&pid) || !seen.insert(pid) {
                removed[chunk].push(doc);
            }
        }
    }
    drop(seen);
    let mut written = 0usize;
    let mut doc_offset = 0usize;
    let mut row_offset = 0usize;
    for (old, remove) in removed.into_iter().enumerate() {
        let input = chunk_files(old).map(|name| root.join(name));
        let output = chunk_files(written).map(|name| stage.join(name));
        let doclens = read_integer_vector(&input[2])?;
        let pids = read_integer_vector(&input[3])?;
        ensure!(
            pids.len() == doclens.len(),
            "Document count mismatch in chunk {old}"
        );

        let unfiltered = remove.is_empty();
        let mut row = 0i64;
        let mut kept_rows = 0i64;
        let mut keep = Vec::<Range<i64>>::new();
        let mut kept_lengths = Vec::new();
        let mut kept_ids = Vec::new();
        let mut remove = remove.into_iter().rev().peekable();
        for (doc, (pid, len)) in pids.into_iter().zip(doclens).enumerate() {
            ensure!(len >= 0, "Negative document length in chunk {old}");
            let end = row.checked_add(len).context("Chunk row count overflow")?;
            if remove.peek() == Some(&doc) {
                remove.next();
            } else {
                kept_lengths.push(len);
                kept_ids.push(pid);
                kept_rows += len;
                if len > 0 {
                    match keep.last_mut() {
                        Some(last) if last.end == row => last.end = end,
                        _ => keep.push(row..end),
                    }
                }
            }
            row = end;
        }
        ensure!(
            remove.next().is_none(),
            "Document removal index is outside chunk {old}"
        );
        if kept_ids.is_empty() {
            continue;
        }
        let codes = NpyHeader::open(&input[0])?;
        let residuals = NpyHeader::open(&input[1])?;
        ensure!(
            matches!(codes.dtype, Dtype::I32 | Dtype::I64) && codes.shape == [row],
            "Invalid centroid codes in chunk {old}"
        );
        ensure!(
            residuals.dtype == Dtype::U8 && residuals.shape == [row, packed_dim],
            "Invalid residual layout in chunk {old}"
        );
        let rows = usize::try_from(kept_rows)?;
        if kept_rows == row {
            stage_file(&input[0], &output[0])?;
            stage_file(&input[1], &output[1])?;
            if has_cap {
                stage_file(
                    &root.join(cap_scales_chunk_file(old)),
                    &stage.join(cap_scales_chunk_file(written)),
                )?;
            }
        } else {
            copy_ranges(&input[0], &output[0], &codes, &[rows], &keep)?;
            copy_ranges(
                &input[1],
                &output[1],
                &residuals,
                &[rows, usize::try_from(packed_dim)?],
                &keep,
            )?;
            if has_cap {
                let cap_in = root.join(cap_scales_chunk_file(old));
                let cap_out = stage.join(cap_scales_chunk_file(written));
                let cap_header = NpyHeader::open(&cap_in)?;
                ensure!(
                    cap_header.dtype == Dtype::U8 && cap_header.shape == [row, 2],
                    "Invalid cap_scales layout in chunk {old}"
                );
                copy_ranges(&cap_in, &cap_out, &cap_header, &[rows, 2], &keep)?;
            }
        }
        if unfiltered {
            stage_file(&input[2], &output[2])?;
            stage_file(&input[3], &output[3])?;
        } else {
            write_integers(&output[2], &kept_lengths)?;
            write_integers(&output[3], &kept_ids)?;
        }

        serde_json::to_writer(
            File::create(&output[4])?,
            &ChunkMetadata {
                passage_offset: doc_offset,
                num_passages: kept_ids.len(),
                num_embeddings: rows,
                embedding_offset: row_offset,
                embedding_sum: None,
                unpruned_embeddings: None,
            },
        )?;
        doc_offset = doc_offset
            .checked_add(kept_ids.len())
            .context("Document offset overflow")?;
        row_offset = row_offset
            .checked_add(rows)
            .context("Embedding offset overflow")?;
        written += 1;
    }
    Ok(written)
}

fn copy_ranges(
    source: &Path,
    target: &Path,
    header: &NpyHeader,
    shape: &[usize],
    ranges: &[Range<i64>],
) -> Result<()> {
    let mut input = File::open(source)?;
    let mut output = BufWriter::with_capacity(1024 * 1024, File::create(target)?);
    write_header(&mut output, header.dtype, shape)?;
    for range in ranges {
        let bytes = header.row_range(range.start, range.end - range.start)?;
        input.seek(SeekFrom::Start(bytes.start))?;
        let len = bytes.end - bytes.start;
        ensure!(
            io::copy(&mut (&mut input).take(len), &mut output)? == len,
            "Truncated NPY data in {}",
            source.display()
        );
    }
    Ok(output.flush()?)
}

fn write_integers(path: &Path, values: &[i64]) -> Result<()> {
    let mut out = BufWriter::new(File::create(path)?);
    write_header(&mut out, Dtype::I64, &[values.len()])?;
    for &value in values {
        out.write_all(&value.to_le_bytes())?;
    }
    Ok(out.flush()?)
}

fn prune_centroids(
    root: &Path,
    stage: &Path,
    metadata: &IndexMetadata,
) -> Result<(Option<usize>, bool)> {
    let count = metadata.num_centroids;
    let source = root.join("centroids.npy");
    let header = NpyHeader::open(&source)?;
    ensure!(
        matches!(header.dtype, Dtype::F16 | Dtype::F32 | Dtype::F64)
            && header.shape == [i64::try_from(count)?, i64::try_from(metadata.dim)?],
        "Invalid centroid layout"
    );
    let mut used = vec![false; count];
    for chunk in 0..metadata.num_chunks {
        visit_codes(&stage.join(format!("{chunk}.codes.npy")), |code| {
            *used
                .get_mut(usize::try_from(code)?)
                .context("Chunk centroid code out of range")? = true;
            Ok(())
        })?;
    }
    let mut map = vec![-1i64; count];
    let mut keep = Vec::<Range<i64>>::new();
    let mut kept = 0;
    for (code, live) in used.into_iter().enumerate() {
        if live {
            map[code] = i64::try_from(kept)?;
            let row = i64::try_from(code)?;
            match keep.last_mut() {
                Some(last) if last.end == row => last.end += 1,
                _ => keep.push(row..row + 1),
            }
            kept += 1;
        }
    }
    if kept == count {
        return Ok((None, false));
    }
    copy_ranges(
        &source,
        &stage.join("centroids.npy"),
        &header,
        &[kept, metadata.dim],
        &keep,
    )?;
    let ang_source = root.join(ANGULAR_CENTROIDS_FILE);
    let mut angular_pruned = false;
    if ang_source.try_exists()? {
        let ang_header = NpyHeader::open(&ang_source)?;
        if matches!(ang_header.dtype, Dtype::F16 | Dtype::F32 | Dtype::F64)
            && ang_header.shape == [i64::try_from(count)?, i64::try_from(metadata.dim)?]
        {
            copy_ranges(
                &ang_source,
                &stage.join(ANGULAR_CENTROIDS_FILE),
                &ang_header,
                &[kept, metadata.dim],
                &keep,
            )?;
            angular_pruned = true;
        }
    }
    for chunk in 0..metadata.num_chunks {
        let path = stage.join(format!("{chunk}.codes.npy"));
        let header = NpyHeader::open(&path)?;
        let mut replacement = tempfile::NamedTempFile::new_in(stage)?;
        {
            let mut writer = BufWriter::new(replacement.as_file_mut());
            write_header(
                &mut writer,
                Dtype::I64,
                &[usize::try_from(header.shape[0])?],
            )?;
            visit_codes(&path, |code| {
                let code = map[usize::try_from(code)?];
                writer.write_all(&code.to_le_bytes())?;
                Ok(())
            })?;
            writer.flush()?;
        }
        replacement.persist(path)?;
    }
    Ok((Some(kept), angular_pruned))
}

fn visit_codes(path: &Path, mut visit: impl FnMut(i64) -> Result<()>) -> Result<()> {
    let mut file = File::open(path)?;
    let header = NpyHeader::read(&mut file)?;
    let [rows] = header.shape[..] else {
        anyhow::bail!("Invalid centroid code shape in {}", path.display());
    };
    for start in (0..rows).step_by(ARRAY_BLOCK_ROWS as usize) {
        for code in
            header.read_integer_rows(&mut file, start, ARRAY_BLOCK_ROWS.min(rows - start))?
        {
            visit(code)?;
        }
    }
    Ok(())
}

fn recalibrate(
    root: &Path,
    stage: &Path,
    metadata: &IndexMetadata,
    packed_dim: i64,
    device: super::BuildDevice,
) -> Result<bool> {
    let weights_path = root.join("bucket_weights.npy");
    if !weights_path.try_exists()? {
        return Ok(false);
    }
    let weights = read_floats(&weights_path, &[1 << metadata.nbits])?;
    let dim_scales = load_dim_scales(root, metadata.dim, metadata.residual_dim_scales)?;
    let stats = match (device, dim_scales.as_deref()) {
        (super::BuildDevice::Cpu { .. }, scales) => {
            cpu_recalibrate(stage, metadata, packed_dim, &weights, scales)?
        },
        #[cfg(feature = "cuda")]
        (super::BuildDevice::Cuda { .. }, Some(scales)) => {
            cpu_recalibrate(stage, metadata, packed_dim, &weights, Some(scales))?
        },
        #[cfg(feature = "cuda")]
        (super::BuildDevice::Cuda { ordinal }, None) => {
            let mut stats = crate::backend::cuda::codec::PackedStatistics::new(
                ordinal,
                metadata.dim,
                metadata.nbits,
                &weights,
                THRESHOLD_SAMPLE_ROWS as usize,
            )?;
            visit_residual_sample(stage, metadata.num_chunks, packed_dim, |packed| {
                stats.observe(packed)
            })?;
            stats.finish()?
        },
    };
    let Some((average, threshold)) = stats else {
        return Ok(false);
    };
    write_f32(stage, "avg_residual.npy", &[metadata.dim], &average)?;
    write_f32(stage, "cluster_threshold.npy", &[], &[threshold])?;
    Ok(true)
}

fn visit_residual_sample(
    stage: &Path,
    chunks: usize,
    packed_dim: i64,
    mut visit: impl FnMut(&[u8]) -> Result<()>,
) -> Result<()> {
    let mut remaining = THRESHOLD_SAMPLE_ROWS;
    for chunk in 0..chunks {
        if remaining == 0 {
            break;
        }
        let mut file = File::open(stage.join(format!("{chunk}.residuals.npy")))?;
        let header = NpyHeader::read(&mut file)?;
        let [rows, width] = header.shape[..] else {
            anyhow::bail!("Invalid residual shape in chunk {chunk}");
        };
        ensure!(
            header.dtype == Dtype::U8 && width == packed_dim,
            "Invalid residual layout in chunk {chunk}"
        );
        let sampled = rows.min(remaining);
        for start in (0..sampled).step_by(ARRAY_BLOCK_ROWS as usize) {
            let packed =
                header.read_rows(&mut file, start, ARRAY_BLOCK_ROWS.min(sampled - start))?;
            visit(&packed)?;
        }
        remaining -= sampled;
    }
    Ok(())
}

fn cpu_recalibrate(
    stage: &Path,
    metadata: &IndexMetadata,
    packed_dim: i64,
    weights: &[f32],
    dim_scales: Option<&[f32]>,
) -> Result<Option<(Vec<f32>, f32)>> {
    let mut norms = Vec::new();
    let mut absolute_sums = vec![0.0f64; metadata.dim];
    visit_residual_sample(stage, metadata.num_chunks, packed_dim, |packed| {
        let buckets = decode_packed_bytes(packed, metadata.nbits)?;
        for row in buckets.chunks_exact(metadata.dim) {
            let mut squared = 0.0f32;
            for (d, (&bucket, mean)) in row.iter().zip(&mut absolute_sums).enumerate() {
                let scale = dim_scales.map_or(1.0, |s| s[d]);
                let residual = weights[usize::from(bucket)] * scale;
                squared += residual * residual;
                *mean += f64::from(residual.abs());
            }
            norms.push(squared.sqrt());
        }
        Ok(())
    })?;
    if norms.is_empty() {
        return Ok(None);
    }
    let n = norms.len() as f64;
    let average = absolute_sums
        .into_iter()
        .map(|sum| (sum / n) as f32)
        .collect();
    Ok(Some((average, nearest_rank_75(&mut norms)?)))
}
