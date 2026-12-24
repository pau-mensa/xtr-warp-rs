// XTR-WARP Rust Implementation with Python Bindings

use anyhow::{anyhow, Result};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_tch::PyTensor;
use std::collections::HashSet;
use std::ffi::CString;
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;
use tch::Device;

#[cfg(windows)]
use winapi::um::errhandlingapi::GetLastError;
#[cfg(windows)]
use winapi::um::libloaderapi::LoadLibraryA;

// Re-exports for convenience
use crate::index::create::create_index;
use crate::index::source::{DiskEmbeddingSource, EmbeddingSource, InMemoryEmbeddingSource};
use crate::indexing::{self, BuildDevice, FrozenBuildOptions};
use crate::search::{self, IndexLoader, ShardedScorer};
use crate::utils::{
    self,
    types::{IndexConfig, Query, SearchConfig, SearchResult, ShardedIndex},
};

/// Dynamically loads the native Torch shared library (e.g., `libtorch.so` or `torch.dll`).
///
/// This is a workaround to ensure Torch's symbols are available in memory,
/// which can prevent linking errors when `tch-rs` is used within a
/// Python extension module.
fn call_torch(torch_path: String) -> Result<(), anyhow::Error> {
    let torch_path_cstr = CString::new(torch_path.clone())
        .map_err(|e| anyhow!("Failed to create CString for libtorch path: {}", e))?;

    #[cfg(unix)]
    {
        let handle = unsafe { libc::dlopen(torch_path_cstr.as_ptr(), libc::RTLD_LAZY) };
        if handle.is_null() {
            return Err(anyhow!(
                "Failed to load Torch library '{}' via dlopen. Check the path and permissions.",
                torch_path
            ));
        }
    }

    #[cfg(windows)]
    {
        let handle = unsafe { LoadLibraryA(torch_path_cstr.as_ptr()) };
        if handle.is_null() {
            let error_code = unsafe { GetLastError() };
            return Err(anyhow!(
                "Failed to load Torch library '{}' via LoadLibraryA. Windows error code: {}",
                torch_path,
                error_code
            ));
        }
    }

    #[cfg(not(any(unix, windows)))]
    {
        return Err(anyhow!(
            "Dynamic library loading is not supported on this operating system."
        ));
    }

    Ok(())
}

fn get_device(device: &str) -> Result<Device, PyErr> {
    utils::types::parse_device(device).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Keep up to k live, finite results from the merger's sorted budget.
fn filter_tombstones(results: &mut [SearchResult], deleted_pids: &HashSet<i64>, k: usize) {
    for result in results {
        let mut kept = 0;
        for i in 0..result.passage_ids.len() {
            if kept == k {
                break;
            }
            let pid = result.passage_ids[i];
            let score = result.scores[i];
            if pid >= 0 && score.is_finite() && !deleted_pids.contains(&pid) {
                result.passage_ids[kept] = pid;
                result.scores[kept] = score;
                kept += 1;
            }
        }
        result.passage_ids.truncate(kept);
        result.scores.truncate(kept);
    }
}

/// Pre-loads the native Torch library from a specified path.
///
/// Call this function once at the start of a Python script if you encounter
/// linking issues with the Torch library, which can occur in complex deployment
/// environments.
///
/// Args:
///     torch_path (str): The file path to the Torch shared library,
///         e.g., `/path/to/libtorch_cuda.so`.
#[pyfunction]
fn initialize_torch(_py: Python<'_>, torch_path: String) -> PyResult<()> {
    call_torch(torch_path)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to initialize Torch: {}", e)))
}

enum EmbeddingsInput {
    Direct(Vec<PyTensor>),
    FromPath(String),
}

impl<'source> FromPyObject<'source> for EmbeddingsInput {
    fn extract_bound(ob: &Bound<'source, PyAny>) -> PyResult<Self> {
        if let Ok(path) = ob.extract::<String>() {
            return Ok(EmbeddingsInput::FromPath(path));
        }
        if let Ok(embeddings) = ob.extract::<Vec<PyTensor>>() {
            return Ok(EmbeddingsInput::Direct(embeddings));
        }
        Err(PyValueError::new_err(
            "embeddings must be a list of torch.Tensor or a string path",
        ))
    }
}

impl EmbeddingsInput {
    fn into_source(self) -> Result<Box<dyn EmbeddingSource>> {
        match self {
            EmbeddingsInput::Direct(embeddings) => {
                let embeddings: Vec<_> = embeddings.into_iter().map(|tensor| tensor.0).collect();
                Ok(Box::new(InMemoryEmbeddingSource::new(embeddings)))
            },
            EmbeddingsInput::FromPath(path) => {
                Ok(Box::new(DiskEmbeddingSource::new(Path::new(&path))?))
            },
        }
    }
}

/// Creates and saves a new xtr-warp index.
///
/// Args:
///     index (str): The directory path where the new index will be saved.
///     torch_path (str): Path to the Torch shared library (e.g., `libtorch.so`).
///     device (str): The compute device to use for index creation (e.g., "cpu", "cuda:0").
///     nbits (int): The number of bits to use for residual quantization.
///     embeddings (list[torch.Tensor] | str): List of 2D tensors, one per document,
///         or a path to batched embedding files.
///     centroids (torch.Tensor): A 2D tensor of shape `[num_centroids, embedding_dim]`.
///     embedding_dim (int): The dimensionality of the embeddings.
///     seed (int, optional): Optional seed for the random number generator.
#[pyfunction]
#[pyo3(signature = (
    index,
    torch_path,
    device,
    nbits,
    centroids,
    embeddings,
    embedding_dim=None,
    seed=None,
    indexing_chunk_size=256,
    compression_batch_size=32768,
    codec_sample_max_tokens=1000000,
    resume=false,
    show_progress=true,
))]
fn create(
    _py: Python<'_>,
    index: String,
    torch_path: String,
    device: String,
    nbits: i64,
    centroids: PyTensor,
    embeddings: EmbeddingsInput,
    embedding_dim: Option<u32>,
    seed: Option<u64>,
    indexing_chunk_size: usize,
    compression_batch_size: i64,
    codec_sample_max_tokens: usize,
    resume: bool,
    show_progress: bool,
) -> PyResult<()> {
    call_torch(torch_path)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to load Torch library: {}", e)))?;

    let device = get_device(&device)?;
    let nbits: u8 = nbits
        .try_into()
        .map_err(|_| PyValueError::new_err("nbits must be in 0..=255"))?;
    let centroids = centroids.to_device(device);
    if indexing_chunk_size == 0 {
        return Err(PyValueError::new_err(
            "indexing_chunk_size must be positive",
        ));
    }
    if compression_batch_size <= 0 {
        return Err(PyValueError::new_err(
            "compression_batch_size must be positive",
        ));
    }
    if codec_sample_max_tokens == 0 {
        return Err(PyValueError::new_err(
            "codec_sample_max_tokens must be positive",
        ));
    }

    let mut source = embeddings
        .into_source()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to read embeddings: {}", e)))?;

    create_index(
        &IndexConfig {
            index_path: Path::new(&index).to_path_buf(),
            device,
            nbits,
            embedding_dim: embedding_dim.unwrap_or(128),
            indexing_chunk_size,
            compression_batch_size,
            codec_sample_max_tokens,
        },
        source.as_mut(),
        centroids,
        seed,
        resume,
        show_progress,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("Failed to create index: {}", e)))
}

/// Delete passages by ID by publishing a tombstone snapshot.
/// Search automatically filters deleted passages.
#[pyfunction]
fn delete(py: Python<'_>, index: String, passage_ids: Vec<i64>) -> PyResult<()> {
    py.allow_threads(move || {
        crate::index::delete::delete_from_index(&passage_ids, Path::new(&index))
    })
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to delete: {}", e)))
}

/// Add new passages to an existing index. Encodes + incrementally merges.
/// Returns a dict with `new_passage_ids`, `residual_norms`, and `embedding_dim`.
#[pyfunction]
#[pyo3(signature = (index, torch_path, device, embeddings, show_progress=true))]
fn add(
    py: Python<'_>,
    index: String,
    torch_path: String,
    device: String,
    embeddings: EmbeddingsInput,
    show_progress: bool,
) -> PyResult<PyObject> {
    call_torch(torch_path)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to load Torch library: {}", e)))?;
    let device = get_device(&device)?;
    let mut source = embeddings
        .into_source()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to read embeddings: {}", e)))?;
    let result = crate::index::update::add_to_index(
        source.as_mut(),
        Path::new(&index),
        device,
        show_progress,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("Failed to add to index: {}", e)))?;

    let dict = pyo3::types::PyDict::new(py);
    dict.set_item("new_passage_ids", result.new_passage_ids)?;
    dict.set_item("residual_norms", result.residual_norms)?;
    dict.set_item("embedding_dim", result.embedding_dim)?;
    Ok(dict.into_any().unbind())
}

/// Append new centroids to the codebook (called after Python-side K-means).
#[pyfunction]
fn append_centroids_py(_py: Python<'_>, index: String, new_centroids: PyTensor) -> PyResult<()> {
    crate::index::update::append_centroids(Path::new(&index), &new_centroids)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to append centroids: {}", e)))
}

/// Update passages in-place: new embeddings, same IDs.
/// Reads embedding_dim from the existing index metadata.
#[pyfunction]
#[pyo3(signature = (index, torch_path, device, passage_ids, embeddings, show_progress=true))]
fn update(
    _py: Python<'_>,
    index: String,
    torch_path: String,
    device: String,
    passage_ids: Vec<i64>,
    embeddings: EmbeddingsInput,
    show_progress: bool,
) -> PyResult<()> {
    call_torch(torch_path)
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to load Torch library: {}", e)))?;
    let device = get_device(&device)?;
    let mut source = embeddings
        .into_source()
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to read embeddings: {}", e)))?;
    crate::index::update::update_in_index(
        &passage_ids,
        source.as_mut(),
        Path::new(&index),
        device,
        show_progress,
    )
    .map_err(|e| PyRuntimeError::new_err(format!("Failed to update index: {}", e)))
}

/// Rebuild index excluding deleted passages (compact without adding new data).
#[pyfunction]
#[pyo3(signature = (index, torch_path=None, device=None, show_progress=true))]
fn compact(
    py: Python<'_>,
    index: String,
    torch_path: Option<String>,
    device: Option<String>,
    show_progress: bool,
) -> PyResult<()> {
    // The historical keyword is still accepted by callers of the extension.
    drop(torch_path);
    let device = device
        .as_deref()
        .map(get_device)
        .transpose()?
        .unwrap_or(Device::Cpu);
    py.allow_threads(move || {
        crate::index::update::compact_standalone(Path::new(&index), device, show_progress)
    })
    .map_err(|e| PyRuntimeError::new_err(format!("Failed to compact index: {}", e)))
}

/// Append or replace NPY documents through the native index writer.
#[pyfunction]
#[pyo3(signature = (index, embeddings_path, device, passage_ids=None, show_progress=true))]
fn mutate_from_npy(
    py: Python<'_>,
    index: String,
    embeddings_path: String,
    device: &str,
    passage_ids: Option<Vec<i64>>,
    show_progress: bool,
) -> PyResult<Vec<i64>> {
    let device = match get_device(device)? {
        Device::Cpu => BuildDevice::Cpu {
            num_threads: std::thread::available_parallelism().map_or(1, usize::from),
        },
        #[cfg(feature = "cuda")]
        Device::Cuda(ordinal) => BuildDevice::Cuda { ordinal },
        _ => {
            return Err(PyValueError::new_err(
                "Unsupported native index mutation device",
            ))
        },
    };
    let options = FrozenBuildOptions {
        device,
        ..FrozenBuildOptions::default()
    };
    py.allow_threads(move || {
        let mut bar = None;
        let result = indexing::incremental::mutate(
            Path::new(&embeddings_path),
            Path::new(&index),
            &options,
            passage_ids.as_deref(),
            |chunks| {
                bar.get_or_insert_with(|| {
                    utils::maybe_progress(show_progress, chunks as u64, "Encoding")
                })
                .inc(1);
            },
        );
        if let Some(bar) = bar {
            bar.finish_and_clear();
        }
        result
    })
    .map_err(|e| PyRuntimeError::new_err(format!("Failed to mutate index: {e:#}")))
}

#[pyclass(unsendable)]
struct ShardedSearcher {
    sharded_index: Option<Arc<ShardedIndex>>,
    index_path: String,
    device_ratios: Vec<(Device, f64)>,
    scoring_device: Device,
    use_mmap: bool,
    deleted_pids: HashSet<i64>,
}

#[pymethods]
impl ShardedSearcher {
    #[new]
    #[pyo3(signature = (index_path, device_ratios, use_mmap=true))]
    fn new(
        index_path: String,
        device_ratios: Vec<(String, f64)>,
        use_mmap: bool,
    ) -> PyResult<Self> {
        let parsed: Vec<(Device, f64)> = device_ratios
            .iter()
            .map(|(d, r)| get_device(d).map(|dev| (dev, *r)))
            .collect::<Result<Vec<_>, _>>()?;

        let scoring_device = parsed
            .iter()
            .find(|(d, _)| d.is_cuda())
            .map(|(d, _)| *d)
            .or_else(|| parsed.first().map(|(d, _)| *d))
            .ok_or_else(|| PyValueError::new_err("At least one device is required"))?;

        Ok(Self {
            sharded_index: None,
            index_path,
            device_ratios: parsed,
            scoring_device,
            use_mmap,
            deleted_pids: HashSet::new(),
        })
    }

    #[getter]
    fn scoring_device(&self) -> PyResult<String> {
        match self.scoring_device {
            Device::Cpu => Ok("cpu".into()),
            Device::Cuda(ordinal) => Ok(format!("cuda:{ordinal}")),
            Device::Mps => Ok("mps".into()),
            _ => Err(PyValueError::new_err("Unsupported scoring device")),
        }
    }

    fn metadata_json(&self) -> PyResult<String> {
        let index = self.sharded_index.as_ref()
            .ok_or_else(|| PyRuntimeError::new_err("Index not loaded. Call load() first."))?;
        serde_json::to_string(&index.shared.metadata)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to serialize index metadata: {e}")))
    }

    fn load(&mut self) -> PyResult<()> {
        let _publication = crate::storage::posting_publish::read_guard(Path::new(&self.index_path))
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to open index snapshot: {e:#}")))?;
        let loader = IndexLoader::new(&self.index_path, self.use_mmap)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to create loader: {}", e)))?;

        let sharded_index = loader
            .load_sharded_locked(&self.device_ratios, self.scoring_device)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to load index: {}", e)))?;

        self.deleted_pids = crate::index::delete::load_tombstones(Path::new(&self.index_path))
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to load tombstones: {}", e)))?;

        self.sharded_index = Some(Arc::new(sharded_index));
        Ok(())
    }

    #[pyo3(signature = (torch_path, queries_embeddings, search_config, subsets=None, show_progress=true))]
    fn search(
        &self,
        torch_path: String,
        queries_embeddings: PyTensor,
        search_config: SearchConfig,
        subsets: Option<Vec<Vec<i64>>>,
        show_progress: bool,
    ) -> PyResult<Vec<SearchResult>> {
        call_torch(torch_path)
            .map_err(|e| PyRuntimeError::new_err(format!("Failed to load Torch: {}", e)))?;

        let shape = queries_embeddings.size();
        if shape.len() != 3 {
            return Err(PyRuntimeError::new_err(format!(
                "Expected 3D tensor, got {}D tensor with shape {:?}",
                shape.len(),
                shape
            )));
        }

        let scorer = ShardedScorer::new_for_request(
            self.sharded_index
                .as_ref()
                .ok_or_else(|| PyRuntimeError::new_err("Index not loaded. Call load() first."))?,
            search_config.clone(),
            shape[0],
            shape[1],
        )
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to create scorer: {}", e)))?;

        let k = search_config.k;

        let mut results = scorer
            .rank(
                &Query {
                    embeddings: queries_embeddings.deref().shallow_clone(),
                },
                subsets.as_deref(),
                show_progress,
            )
            .map_err(|e| PyRuntimeError::new_err(format!("Search failed: {}", e)))?;

        filter_tombstones(&mut results, &self.deleted_pids, k);
        Ok(results)
    }

    fn update_tombstones(&mut self, passage_ids: Vec<i64>) -> PyResult<()> {
        self.deleted_pids.extend(passage_ids);
        Ok(())
    }

    fn free(&mut self) {
        self.sharded_index = None;
        self.deleted_pids.clear();
    }
}

/// Estimate index memory usage by reading only metadata and NPY headers.
/// Returns a dict of component name → size in bytes.
#[pyfunction]
fn recover_compaction(index: &str) -> PyResult<()> {
    let _publication = crate::storage::posting_publish::read_guard(Path::new(index))
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to recover index: {e:#}")))?;
    Ok(())
}

#[pyfunction]
fn estimate_index_memory(
    _py: Python<'_>,
    index_path: String,
) -> PyResult<std::collections::HashMap<String, u64>> {
    search::loader::estimate_index_memory(Path::new(&index_path))
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to estimate memory: {}", e)))
}

#[pyfunction]
fn plan_gpu_shards(
    py: Python<'_>,
    index: &str,
    free_bytes: Vec<(String, u64)>,
) -> PyResult<Vec<(String, f64)>> {
    let devices = free_bytes
        .iter()
        .map(|(name, bytes)| get_device(name).map(|device| (device, *bytes)))
        .collect::<PyResult<Vec<_>>>()?;
    let plan = py
        .allow_threads(|| search::shard_memory::ShardMemory::open(Path::new(index))?.plan(&devices))
        .map_err(|e| PyRuntimeError::new_err(format!("Failed to plan shard placement: {e:#}")))?;
    Ok(plan
        .into_iter()
        .map(|(position, ratio)| (free_bytes[position].0.clone(), ratio))
        .collect())
}

#[pyfunction]
fn estimate_gpu_shards(
    py: Python<'_>,
    index: &str,
    device_ratios: Vec<(String, f64)>,
) -> PyResult<Vec<(u64, u64)>> {
    let ratios = device_ratios
        .iter()
        .map(|(name, ratio)| get_device(name).map(|device| (device, *ratio)))
        .collect::<PyResult<Vec<_>>>()?;
    py.allow_threads(|| {
        search::shard_memory::ShardMemory::open(Path::new(index))?.estimate_map(&ratios)
    })
    .map_err(|e| PyRuntimeError::new_err(format!("Failed to estimate shard memory: {e:#}")))
}

/// A high-performance document retrieval toolkit using a ColBERT-style late
/// interaction model, implemented in Rust with Python bindings.
///
/// This module provides functions for creating, updating, and searching indexes,
/// along with the necessary data classes `SearchParameters` and `QueryResult`
/// to interact with the library from Python.
#[pymodule]
#[pyo3(name = "xtr_warp_rs")]
fn python_module(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "native-python")]
    {
        let native = PyModule::new(_py, "native")?;
        crate::native_python::register(&native)?;
        m.add_submodule(&native)?;
    }

    m.add_class::<SearchConfig>()?;
    m.add_class::<SearchResult>()?;
    m.add_class::<ShardedSearcher>()?;

    m.add_function(wrap_pyfunction!(initialize_torch, m)?)?;
    m.add_function(wrap_pyfunction!(create, m)?)?;
    m.add_function(wrap_pyfunction!(delete, m)?)?;
    m.add_function(wrap_pyfunction!(add, m)?)?;
    m.add_function(wrap_pyfunction!(update, m)?)?;
    m.add_function(wrap_pyfunction!(compact, m)?)?;
    m.add_function(wrap_pyfunction!(mutate_from_npy, m)?)?;
    m.add_function(wrap_pyfunction!(append_centroids_py, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_index_memory, m)?)?;
    m.add_function(wrap_pyfunction!(plan_gpu_shards, m)?)?;
    m.add_function(wrap_pyfunction!(estimate_gpu_shards, m)?)?;
    m.add_function(wrap_pyfunction!(recover_compaction, m)?)?;
    Ok(())
}
