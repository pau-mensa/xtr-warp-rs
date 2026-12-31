//! Disk-backed encoding and incremental publication using a saved codec.

use super::{
    anisotropy::{project_tangent_rows_f32, prune_document_tokens, ANGULAR_CENTROIDS_FILE},
    codec::write_f32,
    maintenance::{stage_centroid_file, stage_centroid_table},
    write_chunk, BuildDevice, ChunkOutput, Encoder, FrozenBuildOptions,
};
use crate::backend::cpu::{encoding::packed_width, kmeans::LloydOptions};
use crate::storage::{
    cap_codec::cap_scales_chunk_file,
    chunk::{chunk_files, ChunkMetadata},
    compaction::{prepare_postings, CompactionOptions},
    compaction_merge::prepare_staged_incremental_postings,
    embedding_source::NpyEmbeddingSource,
    metadata::{IndexMetadata, PolarPruneConfig},
    npy::{decode_f32, read_floats, read_integer_vector, write_header, Dtype, NpyHeader},
    pole::{load_or_estimate_pole, POLE_FILE},
    posting_publish::{new_stage, IndexWriter, MaintenanceFiles},
    tombstones::load_tombstones,
};
use anyhow::{ensure, Context, Result};
use rand::{rngs::StdRng, Rng, SeedableRng};
use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

const COALESCE_THRESHOLD: usize = 2_000;
const BLOCK_BYTES: usize = 1024 * 1024;
const OUTLIER_SAMPLE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy)]
pub struct CentroidGrowthOptions {
    pub min_outliers: usize,
    pub max_growth_rate: f64,
    pub max_points_per_centroid: usize,
}

/// Append passages from an NPY source using the existing codec.
pub fn add_from_npy(
    embeddings_path: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
) -> Result<Vec<i64>> {
    mutate(embeddings_path, index_path, options, None, None)
}

/// Append passages and train new centroids from a bounded sample of outliers.
pub fn add_with_centroid_growth(
    embeddings_path: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
    growth: CentroidGrowthOptions,
) -> Result<Vec<i64>> {
    ensure!(
        growth.max_growth_rate.is_finite() && growth.max_growth_rate >= 0.0,
        "max_growth_rate must be finite and nonnegative"
    );
    ensure!(
        growth.max_points_per_centroid > 0,
        "max_points_per_centroid must be positive"
    );
    mutate(
        embeddings_path,
        index_path,
        options,
        None,
        (growth.max_growth_rate > 0.0).then_some(growth),
    )
}

/// Replace passages with the given IDs using documents from an NPY source.
pub fn update_from_npy(
    embeddings_path: &Path,
    index_path: &Path,
    passage_ids: &[i64],
    options: &FrozenBuildOptions,
) -> Result<()> {
    mutate(
        embeddings_path,
        index_path,
        options,
        Some(passage_ids),
        None,
    )
    .map(|_| ())
}

fn mutate(
    embeddings_path: &Path,
    index_path: &Path,
    options: &FrozenBuildOptions,
    replacement: Option<&[i64]>,
    growth: Option<CentroidGrowthOptions>,
) -> Result<Vec<i64>> {
    ensure!(
        options.indexing_chunk_size > 0 && options.compression_batch_size > 0,
        "Indexing and compression batch sizes must be positive"
    );
    let source = NpyEmbeddingSource::open(embeddings_path)?;
    let writer = IndexWriter::lock(index_path)?;
    let mut meta = IndexMetadata::load(index_path)?;
    ensure!(
        source.dim() == i64::try_from(meta.dim)?,
        "Embedding dimension does not match the saved codec"
    );
    let num_docs = source.num_docs();
    let mut removed = HashSet::new();
    let mut assigned = Vec::new();
    if let Some(replacement) = replacement {
        ensure!(
            replacement.len() == num_docs,
            "Expected one passage ID per document"
        );
        for &pid in replacement {
            ensure!(
                (0..meta.next_passage_id).contains(&pid),
                "Passage ID {pid} is outside the assigned range"
            );
            ensure!(removed.insert(pid), "Passage IDs must be unique for update");
        }
    } else {
        ensure!(meta.next_passage_id >= 0, "Invalid passage ID watermark");
        let end = meta
            .next_passage_id
            .checked_add(i64::try_from(num_docs)?)
            .context("Passage ID watermark overflow")?;
        assigned.extend(meta.next_passage_id..end);
        meta.next_passage_id = end;
    }
    if num_docs == 0 {
        return Ok(assigned);
    }

    let inputs = source.file_stamps()?;
    let packed_dim = packed_width(meta.dim, meta.nbits)?;
    let encoded = new_stage(index_path)?;
    let norm_file =
        if replacement.is_none() && index_path.join("cluster_threshold.npy").try_exists()? {
            Some(tempfile::tempfile_in(index_path)?)
        } else {
            None
        };
    let mut norms = norm_file.map(BufWriter::new);
    let num_chunks = num_docs.div_ceil(options.indexing_chunk_size);
    let pole_u1 = if meta.polar_prune.is_some()
        || index_path.join(ANGULAR_CENTROIDS_FILE).try_exists()?
    {
        if index_path.join(POLE_FILE).try_exists()? {
            Some(read_floats(
                &index_path.join(POLE_FILE),
                &[i64::try_from(meta.dim)?],
            )?)
        } else {
            let centroids = read_floats(
                &index_path.join("centroids.npy"),
                &[
                    i64::try_from(meta.num_centroids)?,
                    i64::try_from(meta.dim)?,
                ],
            )?;
            let sizes = read_integer_vector(&index_path.join("sizes.compacted.npy"))?;
            Some(
                load_or_estimate_pole(
                    index_path,
                    &centroids,
                    &sizes,
                    meta.dim,
                    meta.doc_mean_norm,
                )?
                .0,
            )
        }
    } else {
        None
    };
    let prune_active = meta.polar_prune.zip(pole_u1.as_deref()).map(|(c, p)| (p, c));
    let mut encoder = Encoder::new(&meta, index_path, options.device)?;
    let mut doc_offset = 0usize;
    let mut row_offset = 0usize;
    for (chunk, blocks) in source
        .chunk_ranges(options.indexing_chunk_size, 0)?
        .enumerate()
    {
        let counts = write_chunk(
            encoded.path(),
            chunk,
            blocks?,
            &mut encoder,
            &meta,
            options.compression_batch_size,
            ChunkOutput {
                doc_offset,
                row_offset,
                passage_ids: Some(replacement.unwrap_or(&assigned)),
                norms: norms.as_mut().map(|sink| sink as &mut dyn Write),
                polar_prune: prune_active,
            },
        )?;
        doc_offset += counts.num_passages;
        row_offset = row_offset
            .checked_add(counts.num_embeddings)
            .context("Embedding count overflow")?;
    }
    drop(encoder);
    ensure!(
        doc_offset == num_docs && source.file_stamps()? == inputs,
        "Embedding source changed while encoding"
    );

    let has_cap = meta.cap_codec.is_some();
    let delta = prepare_postings(
        encoded.path(),
        new_stage(index_path)?,
        &CompactionOptions {
            num_chunks,
            num_centroids: meta.num_centroids,
            dim: meta.dim,
            nbits: usize::from(meta.nbits),
            partition_bytes: options.partition_bytes,
            cap_codec: has_cap,
        },
        &HashSet::new(),
        || (),
    )?;
    ensure!(
        usize::try_from(delta.stats().total_embeddings)? == row_offset
            && delta.stats().num_active_passages == doc_offset,
        "Incremental posting counts do not match encoded chunks"
    );
    let stage = new_stage(index_path)?;
    let mut additional_centroids = Vec::new();
    let threshold = if let Some(mut norms) = norms {
        norms.flush()?;
        let old_threshold = read_threshold(index_path)?;
        if let Some(growth) = growth {
            additional_centroids = train_outliers(
                &source,
                options,
                norms.get_mut(),
                old_threshold as f32,
                &meta,
                growth,
                prune_active,
            )?;
            ensure!(
                source.file_stamps()? == inputs,
                "Embedding source changed while sampling outliers"
            );
        }
        stage_threshold(
            stage.path(),
            norms.get_mut(),
            row_offset,
            meta.num_embeddings,
            old_threshold,
            options.device,
        )?
    } else {
        false
    };
    let empty_passages = empty_passages(
        index_path,
        meta.num_chunks,
        encoded.path(),
        num_chunks,
        &removed,
    )?;
    let start = stage_chunks(
        index_path,
        &meta,
        encoded.path(),
        stage.path(),
        num_chunks,
        packed_dim,
        replacement.is_none(),
    )?;
    let mut prepared =
        prepare_staged_incremental_postings(index_path, stage, delta, &removed, empty_passages)?;
    let centroid_growth = !additional_centroids.is_empty();
    let mut angular_centroids_updated = false;
    if centroid_growth {
        let added = additional_centroids.len() / meta.dim;
        meta.num_centroids = meta
            .num_centroids
            .checked_add(added)
            .context("Centroid count overflow")?;
        let stage_dir = prepared.stage_empty_lists(added)?.to_path_buf();
        stage_centroid_table(
            index_path,
            &stage_dir,
            &additional_centroids,
            meta.dim,
            meta.num_centroids,
        )?;
        if index_path.join(ANGULAR_CENTROIDS_FILE).try_exists()? {
            if let Some(pole) = pole_u1.as_deref() {
                let tangent_added = project_tangent_rows_f32(&additional_centroids, meta.dim, pole);
                stage_centroid_file(
                    index_path,
                    &stage_dir,
                    ANGULAR_CENTROIDS_FILE,
                    &tangent_added,
                    meta.dim,
                    meta.num_centroids,
                )?;
                angular_centroids_updated = true;
            }
        }
    }
    let stats = prepared.stats();
    meta.num_chunks = start
        .checked_add(num_chunks)
        .context("Chunk count overflow")?;
    meta.num_embeddings = stats.total_embeddings;
    meta.num_passages = stats.num_active_passages;
    meta.avg_doclen = if meta.num_passages == 0 {
        0.0
    } else {
        meta.num_embeddings as f64 / meta.num_passages as f64
    };
    let mut clear_tombstones = load_tombstones(index_path)?;
    clear_tombstones.retain(|pid| removed.contains(pid));
    prepared.publish(
        &writer,
        Some(&meta),
        MaintenanceFiles {
            incremental_start: Some(start),
            threshold,
            centroids: centroid_growth,
            angular_centroids: angular_centroids_updated,
            cap_scales: has_cap,
            clear_tombstones: clear_tombstones.into_iter().collect(),
            ..MaintenanceFiles::default()
        },
    )?;
    Ok(assigned)
}

fn empty_passages(
    root: &Path,
    old_chunks: usize,
    encoded: &Path,
    new_chunks: usize,
    replaced: &HashSet<i64>,
) -> Result<HashSet<i64>> {
    // All nonempty documents are counted from the merged postings. An older
    // empty occurrence can only duplicate an ID already present in that set,
    // unless the new version is itself empty (in which case it is also counted here).
    let no_replacements = HashSet::new();
    let mut empty = HashSet::new();
    for (path, count, exclude) in [
        (root, old_chunks, replaced),
        (encoded, new_chunks, &no_replacements),
    ] {
        for chunk in 0..count {
            let paths = chunk_files(chunk).map(|name| path.join(name));
            let lengths = read_integer_vector(&paths[2])?;
            if !lengths.contains(&0) {
                continue;
            }
            let pids = read_integer_vector(&paths[3])?;
            ensure!(
                pids.len() == lengths.len(),
                "Document count mismatch in chunk {chunk}"
            );
            empty.extend(pids.into_iter().zip(lengths).filter_map(|(pid, length)| {
                (length == 0 && !exclude.contains(&pid)).then_some(pid)
            }));
        }
    }
    Ok(empty)
}

fn stage_chunks(
    root: &Path,
    meta: &IndexMetadata,
    encoded: &Path,
    stage: &Path,
    num_chunks: usize,
    packed_dim: usize,
    add: bool,
) -> Result<usize> {
    let has_cap = meta.cap_codec.is_some();
    let mut start = meta.num_chunks;
    let mut tail = None;
    if add && start > 0 {
        let paths = chunk_files(start - 1).map(|name| root.join(name));
        if paths[4].try_exists()? {
            let old = ChunkMetadata::load(&paths[4])?;
            if old.num_passages < COALESCE_THRESHOLD {
                old.validate_payloads(&paths[..4], i64::try_from(packed_dim)?)?;
                let old_cap = if has_cap {
                    let p = root.join(cap_scales_chunk_file(start - 1));
                    old.validate_cap_scales(&p)?;
                    Some(p)
                } else {
                    None
                };
                start -= 1;
                tail = Some((paths, old_cap, old));
            }
        }
    }

    let mut doc_offset = 0usize;
    let mut row_offset = 0usize;
    for chunk in 0..num_chunks {
        let source = chunk_files(chunk).map(|name| encoded.join(name));
        let dst_chunk = start.checked_add(chunk).context("Chunk count overflow")?;
        let target = chunk_files(dst_chunk).map(|name| stage.join(name));
        let mut counts = ChunkMetadata::load(&source[4])?;
        if let Some((old, old_cap, previous)) = tail.take() {
            counts.num_passages = counts
                .num_passages
                .checked_add(previous.num_passages)
                .context("Coalesced document count overflow")?;
            counts.num_embeddings = counts
                .num_embeddings
                .checked_add(previous.num_embeddings)
                .context("Coalesced row count overflow")?;
            let shapes: [&[usize]; 4] = [
                &[counts.num_embeddings],
                &[counts.num_embeddings, packed_dim],
                &[counts.num_passages],
                &[counts.num_passages],
            ];
            for (file, shape) in shapes.into_iter().enumerate() {
                let dtype = if file == 1 { Dtype::U8 } else { Dtype::I64 };
                let mut out = BufWriter::with_capacity(BLOCK_BYTES, File::create(&target[file])?);
                write_header(&mut out, dtype, shape)?;
                append_payload(&old[file], dtype, &mut out)?;
                append_payload(&source[file], dtype, &mut out)?;
                out.flush()?;
            }
            if let Some(old_cap_path) = old_cap {
                let src_cap = encoded.join(cap_scales_chunk_file(chunk));
                let dst_cap = stage.join(cap_scales_chunk_file(dst_chunk));
                let mut out = BufWriter::with_capacity(BLOCK_BYTES, File::create(&dst_cap)?);
                write_header(&mut out, Dtype::U8, &[counts.num_embeddings, 2])?;
                append_payload(&old_cap_path, Dtype::U8, &mut out)?;
                append_payload(&src_cap, Dtype::U8, &mut out)?;
                out.flush()?;
            }
        } else {
            for (source, target) in source[..4].iter().zip(&target) {
                fs::rename(source, target)?;
            }
            if has_cap {
                fs::rename(
                    encoded.join(cap_scales_chunk_file(chunk)),
                    stage.join(cap_scales_chunk_file(dst_chunk)),
                )?;
            }
        }
        counts.passage_offset = doc_offset;
        counts.embedding_offset = row_offset;
        doc_offset = doc_offset
            .checked_add(counts.num_passages)
            .context("Document offset overflow")?;
        row_offset = row_offset
            .checked_add(counts.num_embeddings)
            .context("Embedding offset overflow")?;
        serde_json::to_writer(File::create(&target[4])?, &counts)?;
    }
    Ok(start)
}

fn append_payload(path: &Path, dtype: Dtype, out: &mut impl Write) -> Result<()> {
    let mut file = File::open(path)?;
    let header = NpyHeader::read(&mut file)?;
    let rows = header.shape[0];
    if header.dtype == dtype {
        let range = header.row_range(0, rows)?;
        let bytes = range.end - range.start;
        ensure!(
            io::copy(&mut file.take(bytes), out)? == bytes,
            "Truncated chunk payload in {}",
            path.display()
        );
    } else {
        ensure!(
            header.dtype == Dtype::I32 && dtype == Dtype::I64,
            "Invalid chunk dtype"
        );
        const BLOCK_ROWS: i64 = 32_768;
        for start in (0..rows).step_by(BLOCK_ROWS as usize) {
            for value in header.read_integer_rows(&mut file, start, BLOCK_ROWS.min(rows - start))? {
                out.write_all(&value.to_le_bytes())?;
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn train_outliers(
    source: &NpyEmbeddingSource,
    options: &FrozenBuildOptions,
    norms: &mut File,
    threshold: f32,
    metadata: &IndexMetadata,
    growth: CentroidGrowthOptions,
    polar_prune: Option<(&[f32], PolarPruneConfig)>,
) -> Result<Vec<f32>> {
    let dim = metadata.dim;
    let capacity = OUTLIER_SAMPLE_BYTES / (dim * size_of::<f32>());
    if capacity == 0 {
        return Ok(Vec::new());
    }
    let mut rng = StdRng::seed_from_u64(42);
    let mut outliers = 0usize;
    let mut sample = Vec::new();
    #[cfg(feature = "cuda")]
    let cuda_mask = match options.device {
        BuildDevice::Cpu { .. } => None,
        BuildDevice::Cuda { ordinal } => {
            Some(crate::backend::cuda::codec::OutlierMask::new(ordinal)?)
        },
    };
    let mut norm_bytes = Vec::new();
    norms.rewind()?;
    let mut observe_batch = |values: &[f32]| -> Result<()> {
        let count = values.len() / dim;
        if count == 0 {
            return Ok(());
        }
        norm_bytes.resize(count * size_of::<f32>(), 0);
        norms.read_exact(&mut norm_bytes)?;
        let outlier_mask: Vec<u8> = match options.device {
            BuildDevice::Cpu { .. } => norm_bytes
                .chunks_exact(4)
                .map(|bytes| {
                    u8::from(!(f32::from_le_bytes(bytes.try_into().unwrap()) <= threshold))
                })
                .collect(),
            #[cfg(feature = "cuda")]
            BuildDevice::Cuda { .. } => cuda_mask
                .as_ref()
                .context("Missing CUDA outlier selector")?
                .select(&norm_bytes, threshold)?,
        };
        for (outlier, row) in outlier_mask.into_iter().zip(values.chunks_exact(dim)) {
            if outlier == 0 {
                continue;
            }
            outliers += 1;
            if outliers <= capacity {
                sample.extend_from_slice(row);
            } else {
                let position = rng.random_range(0..outliers);
                if position < capacity {
                    sample[position * dim..(position + 1) * dim].copy_from_slice(row);
                }
            }
        }
        Ok(())
    };
    for chunk in source.chunk_ranges(options.indexing_chunk_size, 0)? {
        for block in chunk? {
            if let Some((pole_u1, prune_cfg)) = polar_prune {
                let dtype = block.dtype();
                let mut block_row = 0usize;
                let mut kept_buf = Vec::new();
                for &len_i64 in &block.doclens {
                    let len = usize::try_from(len_i64)?;
                    if len == 0 {
                        continue;
                    }
                    let raw = block.read_rows(block_row, len)?;
                    block_row += len;
                    let doc_f32 = decode_f32(dtype, &raw);
                    if let Some(kept) = prune_document_tokens(&doc_f32, dim, pole_u1, prune_cfg) {
                        for j in kept {
                            kept_buf.extend_from_slice(&doc_f32[j * dim..(j + 1) * dim]);
                        }
                    } else {
                        kept_buf.extend_from_slice(&doc_f32);
                    }
                    if kept_buf.len() / dim >= options.compression_batch_size {
                        observe_batch(&kept_buf)?;
                        kept_buf.clear();
                    }
                }
                if !kept_buf.is_empty() {
                    observe_batch(&kept_buf)?;
                }
            } else {
                for rows in block.batches(options.compression_batch_size)? {
                    let rows = rows?;
                    let values = decode_f32(block.dtype(), &rows);
                    observe_batch(&values)?;
                }
            }
        }
    }
    if outliers < growth.min_outliers || sample.is_empty() {
        return Ok(Vec::new());
    }
    let max_new = ((metadata.num_centroids as f64 * growth.max_growth_rate) as usize).max(1);
    let count = outliers
        .div_ceil(growth.max_points_per_centroid)
        .min(max_new)
        .min(sample.len() / dim);
    let threads = match options.device {
        BuildDevice::Cpu { num_threads } => num_threads,
        #[cfg(feature = "cuda")]
        BuildDevice::Cuda { .. } => 1,
    };
    super::kmeans::cluster_on_device(
        options.device,
        &mut sample,
        dim,
        &LloydOptions {
            count,
            iterations: 4,
            data_tile: 32_768,
            centroid_tile: 8_192,
            threads,
        },
        &mut rng,
    )
}

fn read_threshold(root: &Path) -> Result<f64> {
    let mut previous = File::open(root.join("cluster_threshold.npy"))?;
    let header = NpyHeader::read(&mut previous)?;
    ensure!(
        header.data_len == header.dtype.element_size(),
        "Expected a single cluster threshold"
    );
    Ok(match header.dtype {
        Dtype::F16 => {
            let mut value = [0; 2];
            previous.read_exact(&mut value)?;
            half::f16::from_bits(u16::from_le_bytes(value)).to_f64()
        },
        Dtype::F32 => {
            let mut value = [0; 4];
            previous.read_exact(&mut value)?;
            f64::from(f32::from_le_bytes(value))
        },
        Dtype::F64 => {
            let mut value = [0; 8];
            previous.read_exact(&mut value)?;
            f64::from_le_bytes(value)
        },
        _ => anyhow::bail!("Expected a floating-point cluster threshold"),
    })
}

fn stage_threshold(
    stage: &Path,
    norms: &mut File,
    count: usize,
    old_count: i64,
    old: f64,
    device: BuildDevice,
) -> Result<bool> {
    if count == 0 {
        return Ok(false);
    }
    let last = count - 1;
    let lower = last / 4 * 3 + last % 4 * 3 / 4;
    let fraction = (last % 4 * 3 % 4) as f64 / 4.0;
    let ranks = [lower, lower + usize::from(fraction > 0.0)];
    let blended = match device {
        BuildDevice::Cpu { .. } => {
            let [a, b] = norm_order_statistics(norms, count, ranks)?;
            let delta = f64::from(b - a);
            let new = if fraction < 0.5 {
                f64::from(a) + delta * fraction
            } else {
                f64::from(b) - delta * (1.0 - fraction)
            };
            let old_count = old_count.max(0) as f64;
            ((old * old_count + new * count as f64) / (old_count + count as f64)) as f32
        },
        #[cfg(feature = "cuda")]
        BuildDevice::Cuda { ordinal } => crate::backend::cuda::codec::streamed_threshold(
            ordinal, norms, count, ranks, fraction, old, old_count,
        )?,
    };
    write_f32(stage, "cluster_threshold.npy", &[], &[blended])?;
    Ok(true)
}

// Norms are nonnegative, so their IEEE bits sort numerically as unsigned integers.
// Find both adjacent ranks with four scans and fixed-size histograms.
fn norm_order_statistics(file: &mut File, count: usize, mut ranks: [usize; 2]) -> Result<[f32; 2]> {
    let mut prefixes = [0u32; 2];
    let mut bytes = vec![0; BLOCK_BYTES];
    for shift in [24, 16, 8, 0] {
        let mut histogram = [[0usize; 256]; 2];
        let mask = !((0xffu32 << shift) | ((1u32 << shift) - 1));
        file.seek(SeekFrom::Start(0))?;
        for start in (0..count).step_by(BLOCK_BYTES / 4) {
            let len = (count - start).min(BLOCK_BYTES / 4) * 4;
            file.read_exact(&mut bytes[..len])?;
            for value in bytes[..len].chunks_exact(4) {
                let bits = u32::from_le_bytes(value.try_into().unwrap());
                if shift == 24 && f32::from_bits(bits).is_nan() {
                    return Ok([f32::NAN; 2]);
                }
                for rank in 0..2 {
                    if bits & mask == prefixes[rank] {
                        histogram[rank][((bits >> shift) & 0xff) as usize] += 1;
                    }
                }
            }
        }
        for rank in 0..2 {
            for (digit, &size) in histogram[rank].iter().enumerate() {
                if ranks[rank] < size {
                    prefixes[rank] |= (digit as u32) << shift;
                    break;
                }
                ranks[rank] -= size;
            }
        }
    }
    Ok(prefixes.map(f32::from_bits))
}
