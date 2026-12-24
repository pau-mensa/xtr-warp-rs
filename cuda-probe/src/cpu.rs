use super::runtime_error;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;
use xtr_warp_rs::backend::cpu::{index::CpuIndex, search::CpuSearchOptions, CentroidLayout};
use xtr_warp_rs::indexing::{self, BuildDevice, CodecTrainingOptions, FrozenBuildOptions};
use xtr_warp_rs::storage::tombstones::delete_from_index;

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
    py.allow_threads(move || {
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
    indexing_chunk_size=256, compression_batch_size=32768, resume=false))]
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
) -> PyResult<()> {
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
    };
    py.allow_threads(move || {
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

/// Persist a deletion without loading the index or any tensor runtime.
#[pyfunction]
pub(super) fn delete_passages(
    py: Python<'_>,
    index_path: PathBuf,
    passage_ids: Vec<i64>,
) -> PyResult<()> {
    py.allow_threads(move || delete_from_index(&passage_ids, &index_path))
        .map_err(runtime_error)
}

/// Torch-independent CPU search over the existing compacted index format.
#[pyclass]
pub(super) struct CpuSearcher {
    index: CpuIndex,
}

#[pymethods]
impl CpuSearcher {
    #[new]
    #[pyo3(signature = (index_path, centroid_layout="rows"))]
    fn new(py: Python<'_>, index_path: PathBuf, centroid_layout: &str) -> PyResult<Self> {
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
            .allow_threads(move || CpuIndex::load_with_centroid_layout(&index_path, layout))
            .map_err(runtime_error)?;
        Ok(Self { index })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.index.metadata().dim
    }

    #[pyo3(signature = (queries, top_k, nprobe=4, bound=128, t_prime=None,
        centroid_score_threshold=0.4, max_candidates=256, num_threads=1, int8=true, subsets=None))]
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
    ) -> PyResult<Vec<Vec<(i64, f32)>>> {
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
        };
        // Own the query values before releasing the GIL, so a concurrent
        // Python writer cannot mutate the buffer during Rayon processing.
        let values = queries.as_slice()?.to_vec();
        let results = py
            .allow_threads(move || {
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
