use super::runtime_error;
use crate::backend::cpu::{index::CpuIndex, search::CpuSearchOptions, CentroidLayout};
use crate::indexing::{
    self, anisotropy::validate_polar_prune_config, BuildDevice, CentroidGrowthOptions,
    CodecTrainingOptions, FrozenBuildOptions, KMeansOptions,
};
use crate::storage::metadata::{AngularKMeansMode, CodecMode, PolarPruneConfig};
use crate::storage::tombstones::delete_from_index;
use crate::storage::{
    compacted::CompactedLayout, embedding_source::NpyEmbeddingSource, npy::NpyHeader,
    pole::{validate_stage1_skip_frac, ProbeWeighting},
    posting_publish::read_guard, shard_memory::ShardMemory,
};
use numpy::{PyReadonlyArray2, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;

#[pyfunction]
pub(super) fn recover_compaction(index_path: PathBuf) -> PyResult<()> {
    let _publication = read_guard(&index_path).map_err(runtime_error)?;
    Ok(())
}

#[pyfunction]
pub(super) fn embedding_count(path: PathBuf) -> PyResult<usize> {
    NpyEmbeddingSource::open(&path)
        .map(|source| source.num_docs())
        .map_err(runtime_error)
}

#[pyfunction]
pub(super) fn estimate_index_memory(
    index_path: PathBuf,
) -> PyResult<std::collections::HashMap<&'static str, u64>> {
    let estimate = || -> anyhow::Result<_> {
        let _publication = read_guard(&index_path)?;
        let layout = CompactedLayout::open_locked(&index_path)?;
        let cells = u64::try_from(layout.metadata.num_centroids)?;
        let mut bytes = std::collections::HashMap::from([
            ("centroids", cells * u64::try_from(layout.metadata.dim)? * 4),
            ("bucket_weights", 4 << layout.metadata.nbits),
            ("pids", NpyHeader::open(&layout.codes_path)?.data_len),
            (
                "residuals",
                NpyHeader::open(&layout.residuals_path)?.data_len,
            ),
            ("sizes_and_offsets", (2 * cells + 1) * 8),
        ]);
        if let Some(cap_path) = &layout.cap_scales_path {
            bytes.insert("cap_scales", NpyHeader::open(cap_path)?.data_len);
        }
        if let Some(dim_path) = &layout.dim_scales_path {
            bytes.insert("residual_dim_scales", NpyHeader::open(dim_path)?.data_len);
        }
        bytes.insert("total", bytes.values().sum());
        Ok(bytes)
    };
    estimate().map_err(runtime_error)
}

#[pyfunction]
pub(super) fn plan_gpu_shards(
    py: Python<'_>,
    index_path: PathBuf,
    free_bytes: Vec<(String, u64)>,
) -> PyResult<Vec<(String, f64)>> {
    py.detach(move || -> anyhow::Result<_> {
        let devices = free_bytes
            .iter()
            .map(|(name, bytes)| Ok((name.parse()?, *bytes)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(ShardMemory::open(&index_path)?
            .plan(&devices)?
            .into_iter()
            .map(|(position, ratio)| (free_bytes[position].0.clone(), ratio))
            .collect())
    })
    .map_err(runtime_error)
}

#[pyfunction]
pub(super) fn estimate_gpu_shards(
    py: Python<'_>,
    index_path: PathBuf,
    placement: Vec<(String, f64)>,
) -> PyResult<Vec<(u64, u64)>> {
    py.detach(move || -> anyhow::Result<_> {
        let devices = placement
            .into_iter()
            .map(|(name, ratio)| Ok((name.parse()?, ratio)))
            .collect::<anyhow::Result<Vec<_>>>()?;
        ShardMemory::open(&index_path)?.estimate_map(&devices)
    })
    .map_err(runtime_error)
}

/// Build a new index from NPY rows and a saved residual codec.
#[pyfunction]
#[pyo3(signature = (embeddings_path, codec_index, index_path, device="cpu",
    num_threads=1, indexing_chunk_size=256, compression_batch_size=32768, resume=false))]
pub(super) fn build_from_codec(
    py: Python<'_>,
    embeddings_path: PathBuf,
    codec_index: PathBuf,
    index_path: PathBuf,
    device: &str,
    num_threads: usize,
    indexing_chunk_size: usize,
    compression_batch_size: usize,
    resume: bool,
) -> PyResult<()> {
    let device = build_device(device, num_threads)?;
    let options = FrozenBuildOptions {
        device,
        indexing_chunk_size,
        compression_batch_size,
        ..FrozenBuildOptions::default()
    };
    py.detach(move || {
        if resume {
            indexing::resume_build_from_codec(&embeddings_path, &codec_index, &index_path, &options)
        } else {
            indexing::build_from_codec(&embeddings_path, &codec_index, &index_path, &options)
        }
    })
    .map(|_| ())
    .map_err(runtime_error)
}

/// Train a codec from a centroid matrix and build an index from NPY rows.
#[pyfunction]
#[pyo3(signature = (embeddings_path, centroids_path, index_path, device="cpu",
    nbits=4, codec_sample_max_tokens=1000000, seed=None, num_threads=1,
    indexing_chunk_size=256, compression_batch_size=32768, resume=false,
    codec="auto", residual_dim_scales=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_from_centroids(
    py: Python<'_>,
    embeddings_path: PathBuf,
    centroids_path: PathBuf,
    index_path: PathBuf,
    device: &str,
    nbits: u8,
    codec_sample_max_tokens: usize,
    seed: Option<u64>,
    num_threads: usize,
    indexing_chunk_size: usize,
    compression_batch_size: usize,
    resume: bool,
    codec: &str,
    residual_dim_scales: bool,
) -> PyResult<()> {
    let codec = codec
        .parse::<CodecMode>()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let options = FrozenBuildOptions {
        device: build_device(device, num_threads)?,
        indexing_chunk_size,
        compression_batch_size,
        ..FrozenBuildOptions::default()
    };
    let training = CodecTrainingOptions {
        nbits,
        codec_sample_max_tokens,
        seed,
        codec,
        residual_dim_scales,
    };
    py.detach(move || {
        indexing::build_from_centroids(
            &embeddings_path,
            &centroids_path,
            &index_path,
            &options,
            training,
            resume,
        )
    })
    .map(|_| ())
    .map_err(runtime_error)
}

/// Train centroids, fit the codec, and build from NPY embeddings.
#[pyfunction]
#[pyo3(signature = (embeddings_path, index_path, device="cpu", nbits=4, seed=None,
    num_partitions=None, n_samples_kmeans=None, kmeans_niters=4,
    max_points_per_centroid=256, kmeans_sample_max_bytes=2147483648,
    kmeans_data_chunk_size=32768, kmeans_centroid_chunk_size=8192,
    codec_sample_max_tokens=1000000, num_threads=1, indexing_chunk_size=256,
    compression_batch_size=32768, resume=false, cuda_kmeans=false,
    angular_kmeans="auto", polar_prune=false, polar_alpha_thresh=0.988,
    polar_max_drop_frac=0.25, codec="auto", residual_dim_scales=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn build_index(
    py: Python<'_>,
    embeddings_path: PathBuf,
    index_path: PathBuf,
    device: &str,
    nbits: u8,
    seed: Option<u64>,
    num_partitions: Option<usize>,
    n_samples_kmeans: Option<usize>,
    kmeans_niters: usize,
    max_points_per_centroid: usize,
    kmeans_sample_max_bytes: usize,
    kmeans_data_chunk_size: usize,
    kmeans_centroid_chunk_size: usize,
    codec_sample_max_tokens: usize,
    num_threads: usize,
    indexing_chunk_size: usize,
    compression_batch_size: usize,
    resume: bool,
    cuda_kmeans: bool,
    angular_kmeans: &str,
    polar_prune: bool,
    polar_alpha_thresh: f32,
    polar_max_drop_frac: f32,
    codec: &str,
    residual_dim_scales: bool,
) -> PyResult<()> {
    let angular_kmeans = angular_kmeans
        .parse::<AngularKMeansMode>()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let codec = codec
        .parse::<CodecMode>()
        .map_err(|err| PyValueError::new_err(err.to_string()))?;
    let polar_prune = if polar_prune {
        let cfg = PolarPruneConfig {
            alpha_thresh: polar_alpha_thresh,
            max_drop_frac: polar_max_drop_frac,
        };
        validate_polar_prune_config(cfg)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        Some(cfg)
    } else {
        None
    };
    let options = FrozenBuildOptions {
        device: build_device(device, num_threads)?,
        indexing_chunk_size,
        compression_batch_size,
        polar_prune,
        ..FrozenBuildOptions::default()
    };
    let training = CodecTrainingOptions {
        nbits,
        codec_sample_max_tokens,
        seed,
        codec,
        residual_dim_scales,
    };
    let clustering = KMeansOptions {
        num_partitions,
        n_samples_kmeans,
        kmeans_niters,
        max_points_per_centroid,
        kmeans_sample_max_bytes,
        kmeans_data_chunk_size,
        kmeans_centroid_chunk_size,
        cuda_kmeans,
        angular_kmeans,
    };
    py.detach(move || {
        indexing::build_index(
            &embeddings_path,
            &index_path,
            &options,
            training,
            clustering,
            resume,
        )
    })
    .map(|_| ())
    .map_err(runtime_error)
}

fn build_device(device: &str, num_threads: usize) -> PyResult<BuildDevice> {
    Ok(match device {
        "cpu" => BuildDevice::Cpu { num_threads },
        #[cfg(feature = "cuda")]
        "cuda" => BuildDevice::Cuda { ordinal: 0 },
        #[cfg(feature = "cuda")]
        _ if device.starts_with("cuda:") => BuildDevice::Cuda {
            ordinal: device["cuda:".len()..]
                .parse()
                .map_err(|_| PyValueError::new_err("Invalid CUDA device ordinal"))?,
        },
        _ => return Err(PyValueError::new_err("Unsupported index build device")),
    })
}

/// Append NPY documents using the index's existing codec.
#[pyfunction]
#[pyo3(signature = (embeddings_path, index_path, device="cpu", num_threads=1,
    indexing_chunk_size=256, compression_batch_size=32768, growth=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn add_from_npy(
    py: Python<'_>,
    embeddings_path: PathBuf,
    index_path: PathBuf,
    device: &str,
    num_threads: usize,
    indexing_chunk_size: usize,
    compression_batch_size: usize,
    growth: Option<(usize, f64, usize)>,
) -> PyResult<Vec<i64>> {
    let options = FrozenBuildOptions {
        device: build_device(device, num_threads)?,
        indexing_chunk_size,
        compression_batch_size,
        ..FrozenBuildOptions::default()
    };
    py.detach(move || match growth {
        Some((min_outliers, max_growth_rate, max_points_per_centroid)) => {
            indexing::add_with_centroid_growth(
                &embeddings_path,
                &index_path,
                &options,
                CentroidGrowthOptions {
                    min_outliers,
                    max_growth_rate,
                    max_points_per_centroid,
                },
            )
        },
        None => indexing::add_from_npy(&embeddings_path, &index_path, &options),
    })
    .map_err(runtime_error)
}

/// Replace passages with NPY documents, retaining the supplied IDs.
#[pyfunction]
#[pyo3(signature = (embeddings_path, index_path, passage_ids, device="cpu", num_threads=1,
    indexing_chunk_size=256, compression_batch_size=32768))]
#[allow(clippy::too_many_arguments)]
pub(super) fn update_from_npy(
    py: Python<'_>,
    embeddings_path: PathBuf,
    index_path: PathBuf,
    passage_ids: Vec<i64>,
    device: &str,
    num_threads: usize,
    indexing_chunk_size: usize,
    compression_batch_size: usize,
) -> PyResult<()> {
    let options = FrozenBuildOptions {
        device: build_device(device, num_threads)?,
        indexing_chunk_size,
        compression_batch_size,
        ..FrozenBuildOptions::default()
    };
    py.detach(move || {
        indexing::update_from_npy(&embeddings_path, &index_path, &passage_ids, &options)
    })
    .map_err(runtime_error)
}

/// Physically reclaim tombstoned and superseded postings.
#[pyfunction]
#[pyo3(signature = (index_path, device="cpu"))]
pub(super) fn compact_index(py: Python<'_>, index_path: PathBuf, device: &str) -> PyResult<()> {
    let device = build_device(device, 1)?;
    py.detach(move || indexing::maintenance::compact_on_device(&index_path, device))
        .map_err(runtime_error)
}

/// Extend the saved codebook with unassigned centroids.
#[pyfunction]
pub(super) fn append_centroids(
    py: Python<'_>,
    index_path: PathBuf,
    centroids: PyReadonlyArray2<'_, f32>,
) -> PyResult<()> {
    let dim = centroids.shape()[1];
    let values = centroids.as_array().iter().copied().collect::<Vec<_>>();
    py.detach(move || indexing::append_centroids(&index_path, &values, dim))
        .map_err(runtime_error)
}

/// Persist a deletion without loading the index or any tensor runtime.
#[pyfunction]
pub(super) fn delete_passages(
    py: Python<'_>,
    index_path: PathBuf,
    passage_ids: Vec<i64>,
) -> PyResult<()> {
    py.detach(move || delete_from_index(&passage_ids, &index_path))
        .map_err(runtime_error)
}

/// native CPU search over the existing compacted index format.
#[pyclass]
pub(super) struct CpuSearcher {
    index: CpuIndex,
}

#[pymethods]
impl CpuSearcher {
    #[new]
    #[pyo3(signature = (index_path, centroid_layout="rows", mmap=false))]
    fn new(
        py: Python<'_>,
        index_path: PathBuf,
        centroid_layout: &str,
        mmap: bool,
    ) -> PyResult<Self> {
        let layout = match centroid_layout {
            "rows" => CentroidLayout::Rows,
            "panels" => CentroidLayout::Panels,
            _ => {
                return Err(PyValueError::new_err(
                    "centroid_layout must be rows or panels",
                ))
            },
        };
        let index = py
            .detach(move || CpuIndex::load_snapshot(&index_path, layout, mmap))
            .map_err(runtime_error)?;
        Ok(Self { index })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.index.metadata().dim
    }

    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(self.index.metadata()).map_err(|error| runtime_error(error.into()))
    }

    #[pyo3(signature = (queries, top_k, nprobe=4, bound=128, t_prime=None,
        centroid_score_threshold=0.4, max_candidates=256, num_threads=1, int8=true,
        subsets=None, refine_candidates=None, probe_weighting="uniform",
        stage1_skip_frac=0.0, nibble_lut=true))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        top_k: usize,
        nprobe: usize,
        bound: usize,
        t_prime: Option<usize>,
        centroid_score_threshold: f32,
        max_candidates: usize,
        num_threads: usize,
        int8: bool,
        subsets: Option<Vec<Vec<i64>>>,
        refine_candidates: Option<usize>,
        probe_weighting: &str,
        stage1_skip_frac: f32,
        nibble_lut: bool,
    ) -> PyResult<Vec<Vec<(i64, f32)>>> {
        let probe_weighting = probe_weighting
            .parse::<ProbeWeighting>()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        validate_stage1_skip_frac(stage1_skip_frac)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        let dlpack_array;
        let queries = match queries.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            Ok(array) => array,
            Err(_) => {
                // NumPy owns CPU DLPack consumption, including its capsule
                // deleter. The native search copies the values before
                // releasing the GIL, exactly as with a NumPy input.
                dlpack_array = py
                    .import("numpy")?
                    .call_method1("from_dlpack", (queries,))?;
                dlpack_array.extract::<PyReadonlyArrayDyn<'_, f32>>()?
            },
        };
        let (batch, tokens, dim) = match queries.shape() {
            &[tokens, dim] => (1, tokens, dim),
            &[batch, tokens, dim] => (batch, tokens, dim),
            _ => return Err(PyValueError::new_err("Expected a 2D or 3D query array")),
        };
        if dim != self.dim() || !queries.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "queries must be C-contiguous with the index dimension",
            ));
        }
        let options = CpuSearchOptions {
            k: top_k,
            nprobe,
            bound,
            t_prime,
            centroid_score_threshold,
            max_candidates,
            num_threads,
            int8,
            refine_candidates,
            probe_weighting,
            stage1_skip_frac,
            nibble_lut,
        };
        // Own the query values before releasing the GIL, so a concurrent
        // Python writer cannot mutate the buffer during Rayon processing.
        let values = queries.as_slice()?.to_vec();
        let results = py
            .detach(move || {
                self.index
                    .search(&values, batch, tokens, &options, subsets.as_deref())
            })
            .map_err(runtime_error)?;
        Ok(results
            .into_iter()
            .map(|r| r.passage_ids.into_iter().zip(r.scores).collect())
            .collect())
    }

    fn update_tombstones(&mut self, passage_ids: Vec<i64>) {
        self.index.update_tombstones(&passage_ids);
    }
}
