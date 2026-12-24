//! Seekable, Torch-free reads of token rows from an NPY embedding source.

use super::npy::{Dtype, NpyHeader};
use anyhow::{bail, ensure, Context, Result};
use std::fs::{self, File};
use std::path::{Path, PathBuf};

const DOCLENS_BLOCK: i64 = 4096;

pub struct NpyEmbeddingSource {
    files: Vec<EmbeddingFile>,
    num_docs: usize,
    dim: i64,
}

struct EmbeddingFile {
    path: PathBuf,
    doclens_path: PathBuf,
    start_doc: usize,
    num_docs: i64,
    // Prefix sums at doclens block boundaries. Resume reads at most one
    // partial block of lengths before the first requested embedding row.
    row_checkpoints: Vec<i64>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub(crate) struct SourceFileStamp {
    path: PathBuf,
    bytes: u64,
    modified: std::time::SystemTime,
}

impl SourceFileStamp {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        let info = fs::metadata(path)?;
        Ok(Self {
            path: fs::canonicalize(path)?,
            bytes: info.len(),
            modified: info.modified()?,
        })
    }
}

pub struct EmbeddingRows {
    pub dtype: Dtype,
    pub shape: [i64; 2],
    pub bytes: Vec<u8>,
    pub doclens: Vec<i64>,
}

pub(crate) struct EmbeddingRange {
    path: PathBuf,
    header: NpyHeader,
    start_row: i64,
    pub(crate) shape: [i64; 2],
    pub(crate) doclens: Vec<i64>,
}

impl EmbeddingRange {
    pub(crate) fn dtype(&self) -> Dtype {
        self.header.dtype
    }

    /// The caller processes this range in order and owns at most one input
    /// batch at a time. A document can span any number of batches.
    pub(crate) fn batches(
        &self,
        batch_rows: usize,
    ) -> Result<impl Iterator<Item = Result<Vec<u8>>> + '_> {
        ensure!(batch_rows > 0, "Embedding batch size must be positive");
        let rows = usize::try_from(self.shape[0])?;
        let mut file = self.open()?;
        Ok((0..rows).step_by(batch_rows).map(move |start| {
            let count = batch_rows.min(rows - start);
            self.header.read_rows(
                &mut file,
                self.start_row + i64::try_from(start)?,
                i64::try_from(count)?,
            )
        }))
    }

    pub(crate) fn read_rows(&self, offset: usize, count: usize) -> Result<Vec<u8>> {
        let limit = usize::try_from(self.shape[0])?;
        ensure!(
            offset <= limit && count <= limit - offset,
            "Embedding range overrun"
        );
        self.header.read_rows(
            &mut self.open()?,
            self.start_row + i64::try_from(offset)?,
            i64::try_from(count)?,
        )
    }

    fn open(&self) -> Result<File> {
        let mut file =
            File::open(&self.path).with_context(|| format!("Opening {}", self.path.display()))?;
        ensure!(
            self.header == NpyHeader::read(&mut file)?,
            "Embedding source layout changed in {}",
            self.path.display()
        );
        Ok(file)
    }

    fn read_all(self) -> Result<EmbeddingRows> {
        let bytes = self
            .header
            .read_rows(&mut self.open()?, self.start_row, self.shape[0])?;

        Ok(EmbeddingRows {
            dtype: self.header.dtype,
            shape: self.shape,
            bytes,
            doclens: self.doclens,
        })
    }
}

impl NpyEmbeddingSource {
    pub fn open(path: &Path) -> Result<Self> {
        let paths = list_embedding_files(path)?;
        let mut num_docs = 0usize;
        let mut files = Vec::with_capacity(paths.len());
        let mut dimension = None;
        for path in paths {
            let doclens_path = doclens_sidecar_path(&path).with_context(|| {
                format!("Embeddings require a doclens sidecar: {}", path.display())
            })?;
            let rows = NpyHeader::open(&path)?;
            let [num_rows, dim] = rows.shape[..] else {
                bail!(
                    "Expected a two-dimensional embedding array in {}",
                    path.display()
                );
            };
            ensure!(dim > 0, "Invalid embedding dimension in {}", path.display());
            ensure!(
                *dimension.get_or_insert(dim) == dim,
                "Embedding dimension changed in {}",
                path.display()
            );

            let mut doclens = File::open(&doclens_path)?;
            let header = NpyHeader::read(&mut doclens)
                .with_context(|| format!("Reading {}", doclens_path.display()))?;
            let [count] = header.shape[..] else {
                bail!("Expected a doclens vector in {}", doclens_path.display());
            };
            ensure!(
                matches!(header.dtype, Dtype::I32 | Dtype::I64),
                "Expected integer doclens in {}",
                doclens_path.display()
            );
            let mut row_checkpoints = Vec::new();
            let mut start_row = 0;
            for start in (0..count).step_by(DOCLENS_BLOCK as usize) {
                row_checkpoints.push(start_row);
                let lengths = header.read_integer_rows(
                    &mut doclens,
                    start,
                    DOCLENS_BLOCK.min(count - start),
                )?;
                start_row = end_row(start_row, &lengths)
                    .with_context(|| format!("Validating {}", doclens_path.display()))?;
            }
            ensure!(
                start_row == num_rows,
                "doclens sum {start_row} does not match embeddings count {num_rows} for {}",
                path.display()
            );
            if count > 0 {
                files.push(EmbeddingFile {
                    path,
                    doclens_path,
                    start_doc: num_docs,
                    num_docs: count,
                    row_checkpoints,
                });
            }
            num_docs = num_docs
                .checked_add(usize::try_from(count)?)
                .context("Document count overflow")?;
        }
        let dim = dimension.context("Missing embedding dimension")?;
        Ok(Self {
            files,
            num_docs,
            dim,
        })
    }

    pub fn num_docs(&self) -> usize {
        self.num_docs
    }

    pub(crate) fn dim(&self) -> i64 {
        self.dim
    }

    pub(crate) fn file_stamps(&self) -> Result<Vec<SourceFileStamp>> {
        self.files
            .iter()
            .flat_map(|file| [&file.path, &file.doclens_path])
            .map(|path| SourceFileStamp::read(path))
            .collect()
    }

    pub(crate) fn visit_doc_lengths(
        &self,
        mut visit: impl FnMut(usize, usize) -> Result<()>,
    ) -> Result<()> {
        for source in &self.files {
            let mut file = File::open(&source.doclens_path)?;
            let header = NpyHeader::read(&mut file)?;
            ensure!(
                header.shape == [source.num_docs],
                "Embedding source document count changed"
            );
            for start in (0..source.num_docs).step_by(DOCLENS_BLOCK as usize) {
                let lengths = header.read_integer_rows(
                    &mut file,
                    start,
                    DOCLENS_BLOCK.min(source.num_docs - start),
                )?;
                let first = source.start_doc + usize::try_from(start)?;
                for (offset, len) in lengths.into_iter().enumerate() {
                    visit(
                        first + offset,
                        usize::try_from(len).context("Negative document length")?,
                    )?;
                }
            }
        }
        Ok(())
    }

    /// The yielded chunks retain the requested document boundaries even when
    /// a chunk spans files or starts inside a file. Each block owns just its
    /// requested rows and retains the source dtype.
    pub fn chunks(
        &self,
        chunk_size: usize,
        start_doc: usize,
    ) -> Result<impl Iterator<Item = Result<Vec<EmbeddingRows>>> + '_> {
        Ok(self
            .chunk_ranges(chunk_size, start_doc)?
            .map(|ranges| ranges?.into_iter().map(EmbeddingRange::read_all).collect()))
    }

    pub(crate) fn chunk_ranges(
        &self,
        chunk_size: usize,
        start_doc: usize,
    ) -> Result<impl Iterator<Item = Result<Vec<EmbeddingRange>>> + '_> {
        ensure!(start_doc <= self.num_docs, "start_doc is out of range");
        ensure!(chunk_size > 0, "chunk_size must be positive");
        let file_idx = self
            .files
            .partition_point(|file| file.start_doc <= start_doc)
            .saturating_sub(1);
        let mut next_doc = start_doc;
        let mut file_idx = file_idx;
        let mut open = None;
        let mut failed = false;

        Ok(std::iter::from_fn(move || {
            if failed || next_doc == self.num_docs {
                return None;
            }
            let mut read_chunk = || -> Result<Vec<EmbeddingRange>> {
                let mut blocks = Vec::new();
                let end = next_doc.saturating_add(chunk_size).min(self.num_docs);
                while next_doc < end {
                    let source = &self.files[file_idx];
                    let local_doc = i64::try_from(next_doc - source.start_doc)?;
                    let docs = (source.num_docs - local_doc).min(i64::try_from(end - next_doc)?);
                    if open.is_none() {
                        open = Some(OpenEmbeddingFile::open(source, local_doc)?);
                    }
                    let data = open
                        .as_mut()
                        .unwrap()
                        .range(local_doc, docs)
                        .with_context(|| format!("Planning rows from {}", source.path.display()))?;
                    blocks.push(data);
                    next_doc += usize::try_from(docs)?;
                    if local_doc + docs == source.num_docs {
                        open = None;
                        file_idx += 1;
                    }
                }
                Ok(blocks)
            };
            let result = read_chunk();
            failed = result.is_err();
            Some(result)
        }))
    }
}

struct OpenEmbeddingFile {
    path: PathBuf,
    header: NpyHeader,
    doclens: File,
    doclens_header: NpyHeader,
    row: i64,
}

impl OpenEmbeddingFile {
    fn open(source: &EmbeddingFile, doc: i64) -> Result<Self> {
        let header = NpyHeader::open(&source.path)?;
        ensure!(header.shape.len() == 2, "Embedding source rank changed");
        let mut doclens = File::open(&source.doclens_path)?;
        let doclens_header = NpyHeader::read(&mut doclens)
            .with_context(|| format!("Reading {}", source.doclens_path.display()))?;
        ensure!(
            doclens_header.shape == [source.num_docs],
            "Embedding source document count changed"
        );

        let block = doc / DOCLENS_BLOCK;
        let first = block * DOCLENS_BLOCK;
        let prefix = doclens_header.read_integer_rows(&mut doclens, first, doc - first)?;
        let row = end_row(source.row_checkpoints[usize::try_from(block)?], &prefix)?;
        Ok(Self {
            path: source.path.clone(),
            header,
            doclens,
            doclens_header,
            row,
        })
    }

    fn range(&mut self, doc: i64, docs: i64) -> Result<EmbeddingRange> {
        let doclens = self
            .doclens_header
            .read_integer_rows(&mut self.doclens, doc, docs)?;
        let start_row = self.row;
        let end = end_row(start_row, &doclens)?;
        let rows = end - start_row;
        self.header.row_range(start_row, rows)?;
        self.row = end;
        Ok(EmbeddingRange {
            path: self.path.clone(),
            header: self.header.clone(),
            start_row,
            shape: [rows, self.header.shape[1]],
            doclens,
        })
    }
}

fn end_row(start: i64, lengths: &[i64]) -> Result<i64> {
    lengths.iter().try_fold(start, |offset, &len| {
        ensure!(len >= 0, "Negative document length");
        offset.checked_add(len).context("Document lengths overflow")
    })
}

fn list_embedding_files(path: &Path) -> Result<Vec<PathBuf>> {
    if path.is_file() {
        if is_embeddings_file(path) {
            return Ok(vec![path.to_path_buf()]);
        }
        bail!("embeddings path is not a .npy file: {}", path.display());
    }

    if !path.is_dir() {
        bail!(
            "embeddings path is not a file or directory: {}",
            path.display()
        );
    }

    let mut files: Vec<PathBuf> = fs::read_dir(path)?
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .filter(|entry| is_embeddings_file(entry))
        .filter(|entry| !is_doclens_file(entry))
        .collect();

    files.sort_by(|a, b| match (numeric_suffix(a), numeric_suffix(b)) {
        (Some(ia), Some(ib)) => ia.cmp(&ib).then_with(|| a.cmp(b)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.cmp(b),
    });

    if files.is_empty() {
        bail!("no embedding .npy files found in {}", path.display());
    }

    Ok(files)
}

fn numeric_suffix(path: &Path) -> Option<u64> {
    let stem = path.file_stem()?.to_str()?;
    let mut parts = stem.rsplitn(2, '_');
    let suffix = parts.next()?;
    if parts.next().is_none() {
        return None;
    }
    suffix.parse::<u64>().ok()
}

fn is_doclens_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(|name| name.ends_with(".doclens.npy"))
        .unwrap_or(false)
}

fn is_embeddings_file(path: &Path) -> bool {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| ext.eq_ignore_ascii_case("npy"))
        .unwrap_or(false)
}

fn doclens_sidecar_path(emb_path: &Path) -> Option<PathBuf> {
    let stem = emb_path.file_stem()?.to_str()?;
    let parent = emb_path.parent().unwrap_or_else(|| Path::new(""));
    let npy_path = parent.join(format!("{stem}.doclens.npy"));
    if npy_path.exists() {
        return Some(npy_path);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::npy::write_header;
    use std::io::Write;

    fn write_lengths(path: &Path, lengths: &[i32]) -> Result<()> {
        let path = path.with_extension("doclens.npy");
        let mut file = File::create(path)?;
        write_header(&mut file, Dtype::I32, &[lengths.len()])?;
        for len in lengths {
            file.write_all(&len.to_le_bytes())?;
        }
        Ok(())
    }

    fn write_u8(path: &Path, data: &[u8]) -> Result<()> {
        let mut file = File::create(path)?;
        write_header(&mut file, Dtype::U8, &[data.len(), 1])?;
        file.write_all(data)?;
        Ok(())
    }

    #[test]
    fn seeks_inside_a_block_and_keeps_chunks_aligned_across_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let first = dir.path().join("embeddings_2.npy");
        let second = dir.path().join("embeddings_10.npy");
        let block = DOCLENS_BLOCK as usize;
        let mut lengths = vec![1; block + 1];
        lengths.extend([0, 2]);
        let mut data = vec![0; block + 1];
        data.extend([12, 14]);
        write_lengths(&first, &lengths)?;
        write_u8(&first, &data)?;
        write_lengths(&second, &[1, 0, 1])?;
        write_u8(&second, &[22, 24])?;

        let source = NpyEmbeddingSource::open(dir.path())?;
        assert_eq!(source.num_docs(), block + 6);
        let mut chunks = source.chunks(3, block + 1)?;
        let chunk = chunks.next().unwrap()?;
        assert_eq!(chunk.len(), 2);
        assert_eq!(chunk[0].doclens, [0, 2]);
        assert_eq!(chunk[0].bytes, [12, 14]);
        assert_eq!(chunk[1].doclens, [1]);
        assert_eq!(chunk[1].bytes, [22]);
        let chunk = chunks.next().unwrap()?;
        assert_eq!(chunk.len(), 1);
        assert_eq!(chunk[0].doclens, [0, 1]);
        assert_eq!(chunk[0].bytes, [24]);
        assert!(chunks.next().is_none());

        assert!(source.chunks(3, source.num_docs())?.next().is_none());
        assert!(source.chunks(0, 0).is_err());
        assert!(source.chunks(3, source.num_docs() + 1).is_err());
        write_lengths(&second, &[1, -1, 2])?;
        assert!(NpyEmbeddingSource::open(dir.path()).is_err());
        write_lengths(&second, &[1])?;
        assert!(NpyEmbeddingSource::open(dir.path()).is_err());
        Ok(())
    }

    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    #[test]
    fn reads_tail_of_sparse_128_gib_npy() -> Result<()> {
        use std::io::{Seek, SeekFrom};

        let dir = tempfile::tempdir()?;
        let path = dir.path().join("embeddings.npy");
        let mut file = File::create(&path)?;
        let rows_per_document = 1 << 29;
        let skipped = 8 * rows_per_document as usize;
        let dim = 8;
        write_header(&mut file, Dtype::F32, &[skipped + 1, dim])?;
        file.seek(SeekFrom::Current(i64::try_from(skipped * dim * 4)?))?;
        for value in 0..dim {
            file.write_all(&(value as f32).to_le_bytes())?;
        }
        let mut doclens = vec![rows_per_document; 8];
        doclens.push(1);
        write_lengths(&path, &doclens)?;

        let source = NpyEmbeddingSource::open(&path)?;
        let mut chunks = source.chunk_ranges(1, 0)?;
        let first = chunks.next().unwrap()?;
        assert_eq!(first[0].shape, [rows_per_document.into(), 8]);
        let mut batches = first[0].batches(4)?;
        assert_eq!(batches.next().unwrap()?, [0; 128]);
        assert_eq!(batches.next().unwrap()?, [0; 128]);

        let chunk = source.chunks(1, 8)?.next().unwrap()?;
        assert_eq!(chunk[0].shape, [1, 8]);
        assert_eq!(chunk[0].doclens, [1]);
        assert_eq!(chunk[0].bytes.len(), 32);
        assert_eq!(chunk[0].bytes[28..], 7f32.to_le_bytes());
        Ok(())
    }
}
