use serde::{Deserialize, Serialize};

/// Current library version written into `metadata.json`.
pub const LIBRARY_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Persisted auto-range bounds for the Spherical-Cap residual codec (`CapCodec`).
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct CapCodecConfig {
    pub alpha_min: f32,
    pub alpha_max: f32,
    pub scale_min: f32,
    pub scale_max: f32,
}

impl PartialEq for CapCodecConfig {
    fn eq(&self, other: &Self) -> bool {
        self.alpha_min.to_bits() == other.alpha_min.to_bits()
            && self.alpha_max.to_bits() == other.alpha_max.to_bits()
            && self.scale_min.to_bits() == other.scale_min.to_bits()
            && self.scale_max.to_bits() == other.scale_max.to_bits()
    }
}

impl Eq for CapCodecConfig {}

#[inline]
fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

/// Canonical on-disk + in-memory representation of `metadata.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IndexMetadata {
    /// Library version that created or last saved this index.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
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
    /// `pole_u1.npy`.
    #[serde(default)]
    pub doc_mean_norm: f32,
    /// Whether Decoupled Angular Tangent K-Means was used to build this index.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub angular_kmeans: bool,
    /// Anisotropy-scaled intra-document epsilon-cover pruning knob `beta`
    /// (`0.0` = disabled; `(0.0, 1.0)` = enabled with
    /// `tau_sim = 1 - beta * (1 - ||mu_D||^2)`), persisted so incremental
    /// `add`/`update` matches initial build density.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub prune_beta: f32,
    /// Spherical-Cap codec quantization ranges. Present iff `nbits <= 2` and
    /// `cap_scales.compacted.npy` is stored.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap_codec: Option<CapCodecConfig>,
}

impl IndexMetadata {
    /// Load metadata from `metadata.json` in the given index directory.
    /// Emits a warning to stderr when the index was built with a different version.
    pub fn load(index_path: &std::path::Path) -> anyhow::Result<Self> {
        let path = index_path.join("metadata.json");
        let file = std::fs::File::open(&path)
            .map_err(|e| anyhow::anyhow!("Failed to open {}: {}", path.display(), e))?;
        let meta: IndexMetadata = serde_json::from_reader(std::io::BufReader::new(file))
            .map_err(|e| anyhow::anyhow!("Failed to parse {}: {}", path.display(), e))?;
        if meta.version.as_deref() != Some(LIBRARY_VERSION) {
            eprintln!(
                "Warning: index at {} was created with version {} (current: {}); \
                 recreate the index if loading fails.",
                index_path.display(),
                meta.version.as_deref().unwrap_or("unknown"),
                LIBRARY_VERSION,
            );
        }
        Ok(meta)
    }

    /// Persist metadata to `metadata.json` atomically (write tmp, rename).
    pub fn save(&self, index_path: &std::path::Path) -> anyhow::Result<()> {
        let mut tagged = self.clone();
        if tagged.version.is_none() {
            tagged.version = Some(LIBRARY_VERSION.to_owned());
        }
        let path = index_path.join("metadata.json");
        let tmp_path = index_path.join("metadata.json.tmp");
        let file = std::fs::File::create(&tmp_path)
            .map_err(|e| anyhow::anyhow!("Failed to create {}: {}", tmp_path.display(), e))?;
        serde_json::to_writer_pretty(std::io::BufWriter::new(file), &tagged)?;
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
