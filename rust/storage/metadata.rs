use serde::{Deserialize, Serialize};

/// Canonical on-disk + in-memory representation of `metadata.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexMetadata {
    pub num_chunks: usize,
    pub nbits: u8,
    pub num_partitions: i64,
    pub num_embeddings: i64,
    pub avg_doclen: f64,
    pub num_passages: usize,
    /// Watermark for the next passage ID to assign.
    pub next_passage_id: i64,
    pub num_centroids: usize,
    pub dim: usize,
    pub created_at: String,
    /// L2 norm of the corpus mean embedding (`||mu_D||_2`), persisted alongside
    /// `pole_u1.npy`. Absent (`None`) on v3.0.0 and older indexes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub doc_mean_norm: Option<f32>,
}

impl IndexMetadata {
    /// Load metadata from `metadata.json` in the given index directory.
    pub fn load(index_path: &std::path::Path) -> anyhow::Result<Self> {
        let path = index_path.join("metadata.json");
        let file = std::fs::File::open(&path)
            .map_err(|e| anyhow::anyhow!("Failed to open {}: {}", path.display(), e))?;
        let meta: IndexMetadata = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|e| anyhow::anyhow!("Failed to parse {}: {}", path.display(), e))?;
        Ok(meta)
    }

    /// Persist metadata to `metadata.json` atomically (write tmp, rename).
    pub fn save(&self, index_path: &std::path::Path) -> anyhow::Result<()> {
        let path = index_path.join("metadata.json");
        let tmp_path = index_path.join("metadata.json.tmp");
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| anyhow::anyhow!("Failed to create {}: {}", tmp_path.display(), e))?;
        serde_json::to_writer_pretty(std::io::BufWriter::new(file), self)?;
        std::fs::rename(&tmp_path, &path).map_err(|e| {
            anyhow::anyhow!(
                "Failed to rename {} -> {}: {}",
                tmp_path.display(),
                path.display(),
                e
            )
        })?;
        Ok(())
    }
}
