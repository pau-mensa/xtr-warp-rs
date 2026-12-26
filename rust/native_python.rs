//! PyO3 bindings shared by the main extension and the diagnostic wheel.

use crate::backend::cpu::residual;
#[cfg(feature = "cuda")]
use crate::backend::cuda;
#[cfg(feature = "cuda")]
use numpy::{PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
mod cpu;
#[cfg(feature = "cuda")]
mod cuda_search;
#[cfg(feature = "cuda")]
mod dlpack;

fn runtime_error(error: anyhow::Error) -> PyErr {
    PyRuntimeError::new_err(format!("{error:#}"))
}

#[pyfunction]
fn cuda_device_count() -> PyResult<usize> {
    #[cfg(feature = "cuda")]
    return cuda::cuda_device_count().map_err(runtime_error);
    #[cfg(not(feature = "cuda"))]
    Ok(0)
}

#[cfg(feature = "cuda")]
#[pyfunction]
fn cuda_free_bytes(ordinal: usize) -> PyResult<usize> {
    cuda::cuda_free_bytes(ordinal).map_err(runtime_error)
}

#[cfg(feature = "cuda")]
#[pyfunction]
fn cuda_device_name(ordinal: usize) -> PyResult<String> {
    cuda::cuda_device_name(ordinal).map_err(runtime_error)
}

#[cfg(feature = "cuda")]
#[pyfunction]
fn copy_cuda_array<'py>(
    producer: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, numpy::PyArrayDyn<f32>>> {
    dlpack::copy_cuda_to_numpy(producer)
}

enum DecoderBackend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(cuda::CudaRuntime),
}

#[pyclass(unsendable)]
struct PackedDecoder {
    backend: DecoderBackend,
}

/// A persistent GPU residual table for the isolated scoring experiment.
#[cfg(feature = "cuda")]
#[pyclass(unsendable)]
struct PackedScorer {
    runtime: cuda::CudaRuntime,
    index: cuda::CudaPackedIndex,
    dim: usize,
}

/// Persistent centroid table for FP32 CUDA dense scoring.
#[cfg(feature = "cuda")]
#[pyclass(unsendable)]
struct DenseScorer {
    runtime: cuda::CudaRuntime,
    index: cuda::CudaCentroidIndex,
    dim: usize,
    count: usize,
}

#[cfg(feature = "cuda")]
type ProbeArrays = (
    Py<PyArray1<i32>>,
    Py<PyArray1<f32>>,
    Py<PyArray1<u8>>,
    Py<PyArray1<f32>>,
);

#[cfg(feature = "cuda")]
#[pymethods]
impl DenseScorer {
    #[new]
    #[pyo3(signature = (centroids, ordinal = 0))]
    fn new(centroids: PyReadonlyArray2<'_, f32>, ordinal: usize) -> PyResult<Self> {
        let dim = centroids.shape()[1];
        let count = centroids.shape()[0];
        if dim == 0 || !centroids.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "centroids must be C-contiguous with nonzero dimension",
            ));
        }
        let mut runtime = cuda::CudaRuntime::new(ordinal).map_err(runtime_error)?;
        let index = runtime
            .upload_centroids(centroids.as_slice()?, dim)
            .map_err(runtime_error)?;
        Ok(Self {
            runtime,
            index,
            dim,
            count,
        })
    }

    /// Return the FP32 matrix and mean CUDA event time per multiply.
    #[pyo3(signature = (queries, variant = "32x64", repeats = 1))]
    fn score(
        &mut self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        variant: &str,
        repeats: u32,
    ) -> PyResult<(Py<PyArray2<f32>>, f32)> {
        let variant = match variant {
            "16x32" => cuda::DenseKernel::Tile16x32,
            "32x64" => cuda::DenseKernel::Tile32x64,
            _ => return Err(PyValueError::new_err("variant must be 16x32 or 32x64")),
        };
        let (rows, result) = if let Ok(array) = queries.extract::<PyReadonlyArray2<'_, f32>>() {
            if array.shape()[1] != self.dim || !array.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "queries must be C-contiguous with the centroid dimension",
                ));
            }
            (
                array.shape()[0],
                self.runtime
                    .score_centroids(&self.index, array.as_slice()?, variant, repeats),
            )
        } else {
            let input = dlpack::CudaQueries::from_producer(
                queries,
                self.runtime.ordinal(),
                self.runtime.compute_stream_handle(),
                self.dim,
            )?;
            let rows = input.rows;
            // SAFETY: the capsule is consumed exactly once, validates the FP32
            // device layout, and retains its manager until CUDA completion.
            // The producer has been given our consumption stream.
            let result = unsafe {
                self.runtime.score_centroids_from_device(
                    &self.index,
                    input.ptr,
                    rows,
                    variant,
                    repeats,
                    input,
                )
            };
            (rows, result)
        };
        let result = result.map_err(runtime_error)?;
        let scores = numpy::ndarray::Array2::from_shape_vec((rows, self.count), result.scores)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        Ok((
            PyArray2::from_owned_array(py, scores).unbind(),
            result.kernel_ms,
        ))
    }

    /// Return flat IDs, scores, validity and one missing similarity per token.
    #[pyo3(signature = (queries, sizes, bound, nprobe, t_prime, threshold = 0.4))]
    fn select(
        &mut self,
        py: Python<'_>,
        queries: PyReadonlyArray2<'_, f32>,
        sizes: PyReadonlyArray1<'_, i64>,
        bound: usize,
        nprobe: usize,
        t_prime: i64,
        threshold: f32,
    ) -> PyResult<ProbeArrays> {
        if queries.shape()[1] != self.dim || sizes.len() != self.count {
            return Err(PyValueError::new_err("Centroid or query shape mismatch"));
        }
        let sizes = self
            .runtime
            .upload_posting_sizes(sizes.as_slice()?)
            .map_err(runtime_error)?;
        let result = self
            .runtime
            .select_centroids(
                &self.index,
                &sizes,
                queries.as_slice()?,
                cuda::DenseKernel::Tile32x64,
                cuda::SelectionOptions {
                    bound,
                    nprobe,
                    t_prime,
                    threshold,
                },
            )
            .map_err(runtime_error)?;
        Ok((
            PyArray1::from_vec(py, result.ids).unbind(),
            PyArray1::from_vec(py, result.scores).unbind(),
            PyArray1::from_vec(py, result.valid).unbind(),
            PyArray1::from_vec(py, result.missing_similarity).unbind(),
        ))
    }
}

#[cfg(feature = "cuda")]
#[pymethods]
impl PackedScorer {
    #[new]
    #[pyo3(signature = (packed, nbits, ordinal = 0))]
    fn new(packed: PyReadonlyArray2<'_, u8>, nbits: u8, ordinal: usize) -> PyResult<Self> {
        if !matches!(nbits, 2 | 4) {
            return Err(PyValueError::new_err("nbits must be 2 or 4"));
        }
        if !packed.is_c_contiguous() {
            return Err(PyValueError::new_err("packed must be C-contiguous"));
        }
        let dim = packed.shape()[1]
            .checked_mul(8 / usize::from(nbits))
            .filter(|&dim| dim > 0)
            .ok_or_else(|| PyValueError::new_err("Invalid packed row width"))?;
        let mut runtime = cuda::CudaRuntime::new(ordinal).map_err(runtime_error)?;
        let index = runtime
            .upload_packed_index(packed.as_slice()?, dim, nbits)
            .map_err(runtime_error)?;
        Ok(Self {
            runtime,
            index,
            dim,
        })
    }

    /// Return (scores, cell offsets, device scratch bytes, scoring kernel ms).
    #[pyo3(signature = (queries, weights, cells, variant = "thread"))]
    fn score(
        &mut self,
        py: Python<'_>,
        queries: PyReadonlyArray2<'_, f32>,
        weights: PyReadonlyArray1<'_, f32>,
        cells: Vec<(usize, usize, usize, f32)>,
        variant: &str,
    ) -> PyResult<(Py<PyArray1<f32>>, Py<PyArray1<u64>>, usize, f32)> {
        if queries.shape()[1] != self.dim || !queries.is_c_contiguous() {
            return Err(PyValueError::new_err(
                "queries must be C-contiguous with the index dimension",
            ));
        }
        let variant = match variant {
            "thread" => cuda::ScoreKernel::Thread,
            "warp" => cuda::ScoreKernel::Warp,
            _ => return Err(PyValueError::new_err("variant must be thread or warp")),
        };
        let cells: Vec<_> = cells
            .into_iter()
            .map(|(start, count, token, centroid_score)| cuda::SelectedCell {
                start,
                count,
                token,
                centroid_score,
            })
            .collect();
        let result = self
            .runtime
            .score_cells(
                &self.index,
                queries.as_slice()?,
                weights.as_slice()?,
                &cells,
                variant,
            )
            .map_err(runtime_error)?;
        Ok((
            PyArray1::from_vec(py, result.scores).unbind(),
            PyArray1::from_vec(py, result.offsets).unbind(),
            result.scratch_bytes,
            result.kernel_ms,
        ))
    }
}

#[pymethods]
impl PackedDecoder {
    #[new]
    #[pyo3(signature = (device = "auto"))]
    fn new(device: &str) -> PyResult<Self> {
        let backend = match device {
            "cpu" => DecoderBackend::Cpu,
            #[cfg(feature = "cuda")]
            "auto" => (0..cuda::cuda_device_count().unwrap_or(0))
                .find_map(|ordinal| cuda::CudaRuntime::new(ordinal).ok())
                .map(DecoderBackend::Cuda)
                .unwrap_or(DecoderBackend::Cpu),
            #[cfg(not(feature = "cuda"))]
            "auto" => DecoderBackend::Cpu,
            _ => {
                let ordinal = if device == "cuda" {
                    0
                } else {
                    device
                        .strip_prefix("cuda:")
                        .and_then(|ordinal| ordinal.parse::<usize>().ok())
                        .ok_or_else(|| {
                            PyValueError::new_err("device must be cpu, auto, cuda, or cuda:N")
                        })?
                };
                #[cfg(feature = "cuda")]
                {
                    DecoderBackend::Cuda(cuda::CudaRuntime::new(ordinal).map_err(runtime_error)?)
                }
                #[cfg(not(feature = "cuda"))]
                {
                    return Err(PyRuntimeError::new_err(format!(
                        "cuda:{ordinal} requested from a CPU-only build"
                    )));
                }
            },
        };
        Ok(Self { backend })
    }

    #[getter]
    fn device(&self) -> String {
        match &self.backend {
            DecoderBackend::Cpu => "cpu".into(),
            #[cfg(feature = "cuda")]
            DecoderBackend::Cuda(runtime) => format!("cuda:{}", runtime.ordinal()),
        }
    }

    /// Decode bytes into bucket IDs, in dimension order.
    fn decode(
        &mut self,
        py: Python<'_>,
        packed: &Bound<'_, PyBytes>,
        nbits: u8,
    ) -> PyResult<Py<PyBytes>> {
        if !matches!(nbits, 2 | 4) {
            return Err(PyValueError::new_err("nbits must be 2 or 4"));
        }
        let decoded = match &mut self.backend {
            DecoderBackend::Cpu => residual::decode_packed_bytes(packed.as_bytes(), nbits),
            #[cfg(feature = "cuda")]
            DecoderBackend::Cuda(runtime) => runtime.decode_packed_bytes(packed.as_bytes(), nbits),
        }
        .map_err(runtime_error)?;
        Ok(PyBytes::new(py, &decoded).unbind())
    }
}

/// Install native bindings into an extension module.
pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PackedDecoder>()?;
    module.add_class::<cpu::CpuSearcher>()?;
    module.add_function(wrap_pyfunction!(cpu::build_from_codec, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::build_from_centroids, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::build_index, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::delete_passages, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::compact_index, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::append_centroids, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::add_from_npy, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::update_from_npy, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::recover_compaction, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::embedding_count, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::estimate_index_memory, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::plan_gpu_shards, module)?)?;
    module.add_function(wrap_pyfunction!(cpu::estimate_gpu_shards, module)?)?;
    #[cfg(feature = "cuda")]
    {
        module.add_class::<PackedScorer>()?;
        module.add_class::<DenseScorer>()?;
        module.add_class::<cuda_search::CudaSearcher>()?;
        module.add_class::<cuda_search::CudaReranker>()?;
        module.add_function(wrap_pyfunction!(cuda_free_bytes, module)?)?;
        module.add_function(wrap_pyfunction!(cuda_device_name, module)?)?;
        module.add_function(wrap_pyfunction!(copy_cuda_array, module)?)?;
    }
    module.add_function(wrap_pyfunction!(cuda_device_count, module)?)?;
    Ok(())
}
