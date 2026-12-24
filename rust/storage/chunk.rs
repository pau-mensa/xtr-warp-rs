use super::npy::{read_integer_vector, Dtype, NpyHeader};
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::BufReader;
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
}

impl ChunkMetadata {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("Opening {}", path.display()))?;
        serde_json::from_reader(BufReader::new(file))
            .with_context(|| format!("Reading {}", path.display()))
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
}
