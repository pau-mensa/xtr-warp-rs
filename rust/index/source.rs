use crate::storage::embedding_source::NpyEmbeddingSource;
use crate::utils::tensor_kind;
use anyhow::Result;
use std::path::Path;
use tch::Tensor;

/// Represents the source of embeddings
pub trait EmbeddingSource {
    fn num_docs(&self) -> usize;
    fn chunk_iter(
        &mut self,
        chunk_size: usize,
    ) -> Result<Box<dyn Iterator<Item = Result<DocChunk>> + '_>>;
    fn chunk_iter_from(
        &mut self,
        chunk_size: usize,
        start_doc: usize,
    ) -> Result<Box<dyn Iterator<Item = Result<DocChunk>> + '_>>;
    fn get_doc(&self, _idx: usize) -> Option<&Tensor> {
        None
    }
}

pub struct DocChunk {
    pub embeddings: Vec<Tensor>, // per-doc tensors in the chunk
    pub doclens: Vec<i64>,
}

pub struct InMemoryEmbeddingSource {
    embeddings: Vec<Tensor>,
}

impl InMemoryEmbeddingSource {
    pub fn new(embeddings: Vec<Tensor>) -> Self {
        Self { embeddings }
    }

    #[allow(dead_code)]
    pub fn embeddings(&self) -> &[Tensor] {
        &self.embeddings
    }
}

impl EmbeddingSource for InMemoryEmbeddingSource {
    fn num_docs(&self) -> usize {
        self.embeddings.len()
    }

    fn chunk_iter(
        &mut self,
        chunk_size: usize,
    ) -> Result<Box<dyn Iterator<Item = Result<DocChunk>> + '_>> {
        let embeddings = &self.embeddings;
        let total = embeddings.len();
        let iter = (0..total).step_by(chunk_size).map(move |offset| {
            let end = (offset + chunk_size).min(total);
            let chunk_embeddings: Vec<Tensor> = embeddings[offset..end]
                .iter()
                .map(|t| t.shallow_clone())
                .collect();
            let doclens: Vec<i64> = chunk_embeddings.iter().map(|e| e.size()[0]).collect();
            Ok(DocChunk {
                embeddings: chunk_embeddings,
                doclens,
            })
        });
        Ok(Box::new(iter))
    }

    fn chunk_iter_from(
        &mut self,
        chunk_size: usize,
        start_doc: usize,
    ) -> Result<Box<dyn Iterator<Item = Result<DocChunk>> + '_>> {
        anyhow::ensure!(
            start_doc <= self.embeddings.len(),
            "start_doc is out of range"
        );
        let embeddings = &self.embeddings;
        let total = embeddings.len();
        let iter = (start_doc..total).step_by(chunk_size).map(move |offset| {
            let end = (offset + chunk_size).min(total);
            let chunk_embeddings: Vec<Tensor> = embeddings[offset..end]
                .iter()
                .map(|tensor| tensor.shallow_clone())
                .collect();
            let doclens = chunk_embeddings
                .iter()
                .map(|embedding| embedding.size()[0])
                .collect();
            Ok(DocChunk {
                embeddings: chunk_embeddings,
                doclens,
            })
        });
        Ok(Box::new(iter))
    }

    fn get_doc(&self, idx: usize) -> Option<&Tensor> {
        self.embeddings.get(idx)
    }
}

impl From<Vec<Tensor>> for InMemoryEmbeddingSource {
    fn from(embeddings: Vec<Tensor>) -> Self {
        Self::new(embeddings)
    }
}

pub struct DiskEmbeddingSource {
    source: NpyEmbeddingSource,
}

impl DiskEmbeddingSource {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        Ok(Self {
            source: NpyEmbeddingSource::open(path.as_ref())?,
        })
    }
}

impl EmbeddingSource for DiskEmbeddingSource {
    fn num_docs(&self) -> usize {
        self.source.num_docs()
    }

    fn chunk_iter(
        &mut self,
        chunk_size: usize,
    ) -> Result<Box<dyn Iterator<Item = Result<DocChunk>> + '_>> {
        self.chunk_iter_from(chunk_size, 0)
    }

    fn chunk_iter_from(
        &mut self,
        chunk_size: usize,
        start_doc: usize,
    ) -> Result<Box<dyn Iterator<Item = Result<DocChunk>> + '_>> {
        let iter = self.source.chunks(chunk_size, start_doc)?.map(|result| {
            let mut embeddings = Vec::new();
            let mut doclens = Vec::new();
            for block in result? {
                let tensor =
                    Tensor::f_from_data_size(&block.bytes, &block.shape, tensor_kind(block.dtype))?;
                let mut row = 0;
                for &len in &block.doclens {
                    embeddings.push(tensor.narrow(0, row, len));
                    row += len;
                }
                doclens.extend(block.doclens);
            }
            Ok(DocChunk {
                embeddings,
                doclens,
            })
        });
        Ok(Box::new(iter))
    }
}
