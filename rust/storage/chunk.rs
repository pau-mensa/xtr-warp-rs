use super::cap_codec::cap_scales_chunk_file;
use super::npy::{read_integer_vector, Dtype, NpyHeader};
use super::sync_dir;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File, OpenOptions};
use std::io::{BufReader, ErrorKind};
use std::path::{Path, PathBuf};

pub(crate) fn chunk_files(idx: usize) -> [String; 5] {
    [
        format!("{idx}.codes.npy"),
        format!("{idx}.residuals.npy"),
        format!("doclens.{idx}.npy"),
        format!("{idx}.passage_ids.npy"),
        format!("{idx}.metadata.json"),
    ]
}

#[derive(Deserialize, Serialize)]
pub(crate) struct ChunkMetadata {
    pub(crate) passage_offset: usize,
    pub(crate) num_passages: usize,
    pub(crate) num_embeddings: usize,
    pub(crate) embedding_offset: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) embedding_sum: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) unpruned_embeddings: Option<usize>,
}

impl ChunkMetadata {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
        serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("Reading {}", path.display()))
    }

    pub(crate) fn commit(&self, root: &Path, paths: &[PathBuf; 5], cap_scales: Option<&Path>) -> Result<()> {
        for path in &paths[..4] {
            OpenOptions::new().write(true).open(path)?.sync_all()?;
        }
        if let Some(cap_path) = cap_scales {
            OpenOptions::new().write(true).open(cap_path)?.sync_all()?;
        }
        let marker = tempfile::NamedTempFile::new_in(root)?;
        serde_json::to_writer(marker.as_file(), self)?;
        marker.as_file().sync_all()?;
        marker.persist(&paths[4])?;
        sync_dir(root)
    }

    pub(crate) fn verified(
        root: &Path,
        chunk: usize,
        expected_docs: usize,
        (doc_offset, row_offset): (usize, usize),
        packed_dim: i64,
        passage_ids: Option<&[i64]>,
        cap_codec: bool,
    ) -> Result<Option<Self>> {
        let paths = chunk_files(chunk).map(|name| root.join(name));
        let Ok(metadata) = Self::load(&paths[4]) else {
            return Ok(None);
        };
        ensure!(
            metadata.passage_offset == doc_offset
                && metadata.embedding_offset == row_offset
                && metadata.num_passages == expected_docs
                && expected_docs > 0,
            "chunk {chunk} is not a contiguous resume checkpoint"
        );
        if metadata.validate_payloads(&paths[..4], packed_dim).is_err() {
            return Ok(None);
        }
        if cap_codec {
            let cap_path = root.join(cap_scales_chunk_file(chunk));
            if metadata.validate_cap_scales(&cap_path).is_err() {
                return Ok(None);
            }
        }
        let end = doc_offset
            .checked_add(expected_docs)
            .context("Document offset overflow")?;
        let pids = read_integer_vector(&paths[3])?;
        let matches_pids = if let Some(passage_ids) = passage_ids {
            pids == passage_ids[doc_offset..end]
        } else {
            pids.iter()
                .copied()
                .eq(i64::try_from(doc_offset)?..i64::try_from(end)?)
        };
        Ok(matches_pids.then_some(metadata))
    }

    pub(crate) fn validate_payloads(&self, paths: &[PathBuf], packed_dim: i64) -> Result<()> {
        ensure!(paths.len() == 4, "Expected four chunk payloads");
        let rows = i64::try_from(self.num_embeddings)?;
        let docs = i64::try_from(self.num_passages)?;
        let integers = [Dtype::I32, Dtype::I64];
        let layouts: [(&[Dtype], &[i64]); 4] = [
            (&integers, &[rows]),
            (&[Dtype::U8], &[rows, packed_dim]),
            (&integers, &[docs]),
            (&integers, &[docs]),
        ];
        for (path, (dtypes, shape)) in paths.iter().zip(layouts) {
            let header = NpyHeader::open(path)?;
            ensure!(
                dtypes.contains(&header.dtype) && header.shape == shape,
                "Invalid chunk payload layout in {}",
                path.display()
            );
        }
        let doclens = read_integer_vector(&paths[2])?;
        let actual_rows = doclens.into_iter().try_fold(0i64, |sum, len| {
            ensure!(len >= 0, "Negative document length");
            sum.checked_add(len).context("Document lengths overflow")
        })?;
        ensure!(actual_rows == rows, "Document lengths do not cover chunk");
        Ok(())
    }

    pub(crate) fn validate_cap_scales(&self, path: &Path) -> Result<()> {
        let rows = i64::try_from(self.num_embeddings)?;
        let header = NpyHeader::open(path)?;
        ensure!(
            header.dtype == Dtype::U8 && header.shape == [rows, 2],
            "Invalid chunk cap_scales layout in {}",
            path.display()
        );
        Ok(())
    }
}

pub(crate) fn discard_chunk_markers(root: &Path, chunks: std::ops::Range<usize>) -> Result<()> {
    let mut removed = false;
    for chunk in chunks.rev() {
        let path = root.join(format!("{chunk}.metadata.json"));
        match fs::remove_file(path) {
            Ok(()) => removed = true,
            Err(err) if err.kind() == ErrorKind::NotFound => (),
            Err(err) => return Err(err.into()),
        }
    }
    if removed {
        sync_dir(root)?;
    }
    Ok(())
}
