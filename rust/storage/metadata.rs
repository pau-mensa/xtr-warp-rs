use anyhow::bail;
use serde::{Deserialize, Serialize};
use std::str::FromStr;

/// Residual codec family selected at index creation time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum CodecMode {
    /// Automatically choose `Cap` for `nbits <= 2` and `Standard` for `nbits == 4`.
    #[default]
    Auto,
    /// Spherical-Cap residual codec (`Householder` pole alignment + signed `alpha_u8` + `s_u8`).
    Cap,
    /// Legacy element-wise residual codec.
    Standard,
}

impl CodecMode {
    pub fn uses_cap(self, nbits: u8) -> bool {
        match self {
            Self::Auto => nbits <= 2,
            Self::Cap => true,
            Self::Standard => false,
        }
    }
}

impl FromStr for CodecMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "cap" => Ok(Self::Cap),
            "standard" => Ok(Self::Standard),
            _ => bail!("codec must be 'auto', 'cap', or 'standard', got {value:?}"),
        }
    }
}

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

/// Mode for build-time Decoupled Angular Tangent K-Means.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum AngularKMeansMode {
    #[default]
    Auto,
    Always,
    Never,
}

impl FromStr for AngularKMeansMode {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "always" => Ok(Self::Always),
            "never" => Ok(Self::Never),
            _ => bail!("angular_kmeans must be 'auto', 'always', or 'never', got {value:?}"),
        }
    }
}

/// Configuration for self-controlling Polar-Core Document Token Pruning.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
pub struct PolarPruneConfig {
    pub alpha_thresh: f32,
    pub max_drop_frac: f32,
}

impl Default for PolarPruneConfig {
    fn default() -> Self {
        Self {
            alpha_thresh: 0.988,
            max_drop_frac: 0.25,
        }
    }
}

impl PartialEq for PolarPruneConfig {
    fn eq(&self, other: &Self) -> bool {
        self.alpha_thresh.to_bits() == other.alpha_thresh.to_bits()
            && self.max_drop_frac.to_bits() == other.max_drop_frac.to_bits()
    }
}

impl Eq for PolarPruneConfig {}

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
    /// Whether Decoupled Angular Tangent K-Means was used to build this index.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub angular_kmeans: bool,
    /// Optional Polar-Core Document Token Pruning settings persisted so
    /// incremental `add`/`update` matches initial build density.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polar_prune: Option<PolarPruneConfig>,
    /// Optional Spherical-Cap codec quantization ranges. Present iff the index
    /// stores `cap_scales.compacted.npy` and uses Householder pole alignment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cap_codec: Option<CapCodecConfig>,
    /// Whether `residual_dim_scales.npy` (`[f32; D]`) is stored and folded into
    /// residual encoding and query LUT construction.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub residual_dim_scales: bool,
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
