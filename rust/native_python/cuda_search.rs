use super::{dlpack::CudaArray, runtime_error};
use crate::backend::cuda::{
    query::PreparedQueries, sharded::ShardedIndex, CudaIndex, CudaRuntime, CudaSearchOptions,
    SelectionOptions,
};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::path::PathBuf;

#[pyclass]
struct CudaQueryBatch {
    device: PreparedQueries,
    batch: usize,
    tokens: usize,
    dim: usize,
}

#[pymethods]
impl CudaQueryBatch {
    #[getter]
    fn shape(&self) -> (usize, usize, usize) {
        (self.batch, self.tokens, self.dim)
    }
}

enum QueryArray {
    Host(Vec<f32>, Vec<usize>),
    Device(CudaArray),
}

impl QueryArray {
    fn new(array: &Bound<'_, PyAny>, runtime: &CudaRuntime) -> PyResult<Self> {
        if let Ok(array) = array.extract::<PyReadonlyArrayDyn<'_, f32>>() {
            return Ok(Self::Host(
                array.as_slice()?.to_vec(),
                array.shape().to_vec(),
            ));
        }
        Ok(Self::Device(CudaArray::from_producer(array, runtime)?))
    }

    fn shape(&self) -> &[usize] {
        match self {
            Self::Host(_, shape) => shape,
            Self::Device(array) => &array.shape,
        }
    }

    fn copy(
        &self,
        runtime: &CudaRuntime,
        batch: &PreparedQueries,
        start: usize,
        len: usize,
        round_half: bool,
    ) -> anyhow::Result<()> {
        match self {
            Self::Host(values, _) => batch.append_host(runtime, start, values, round_half),
            Self::Device(array) => {
                // SAFETY: the capsule validates the source layout and
                // remains alive until the consumer stream has completed.
                unsafe {
                    batch.append_device(
                        runtime,
                        start,
                        array.ptr,
                        len,
                        array.format,
                        &array.stream,
                        round_half,
                    )
                }
            },
        }
    }
}

/// Standalone CUDA index search.
#[pyclass]
pub(super) struct CudaSearcher {
    index: CudaSearchIndex,
}

enum CudaSearchIndex {
    Single(Box<CudaIndex>),
    Sharded(ShardedIndex),
}

#[pymethods]
impl CudaSearcher {
    #[new]
    #[pyo3(signature = (index_path, ordinal = 0))]
    fn new(py: Python<'_>, index_path: PathBuf, ordinal: usize) -> PyResult<Self> {
        let index = py
            .detach(move || CudaIndex::load(&index_path, ordinal))
            .map_err(runtime_error)?;
        Ok(Self {
            index: CudaSearchIndex::Single(Box::new(index)),
        })
    }

    #[staticmethod]
    #[pyo3(signature = (index_path, placements, mmap=true))]
    fn sharded(
        py: Python<'_>,
        index_path: PathBuf,
        placements: Vec<(String, f64)>,
        mmap: bool,
    ) -> PyResult<Self> {
        let placements = placements
            .into_iter()
            .map(|(name, ratio)| Ok((name.parse()?, ratio)))
            .collect::<anyhow::Result<Vec<_>>>()
            .map_err(runtime_error)?;
        let index = py
            .detach(move || ShardedIndex::load(&index_path, &placements, mmap))
            .map_err(runtime_error)?;
        Ok(Self {
            index: CudaSearchIndex::Sharded(index),
        })
    }

    #[getter]
    fn dim(&self) -> usize {
        self.metadata().dim
    }

    fn metadata_json(&self) -> PyResult<String> {
        serde_json::to_string(self.metadata()).map_err(|error| runtime_error(error.into()))
    }

    #[getter]
    fn device(&self) -> String {
        self.scoring_device()
    }

    #[getter]
    fn scoring_device(&self) -> String {
        let ordinal = match &self.index {
            CudaSearchIndex::Single(index) => index.ordinal(),
            CudaSearchIndex::Sharded(index) => index.scoring_ordinal(),
        };
        format!("cuda:{ordinal}")
    }

    #[pyo3(signature = (queries, round_half=false))]
    fn prepare_queries(
        &self,
        queries: &Bound<'_, PyAny>,
        round_half: bool,
    ) -> PyResult<CudaQueryBatch> {
        let runtime = self.runtime();
        let dim = self.dim();
        let (arrays, batch, tokens, spans) = if let Ok(items) = queries.cast::<PyList>() {
            let arrays = items
                .iter()
                .map(|item| QueryArray::new(&item, runtime))
                .collect::<PyResult<Vec<_>>>()?;
            let spans = arrays
                .iter()
                .map(|array| match *array.shape() {
                    [tokens, width] | [1, tokens, width] if width == dim => Ok(tokens),
                    _ => Err(PyValueError::new_err(
                        "Expected a query matrix with the index dimension",
                    )),
                })
                .collect::<PyResult<Vec<_>>>()?;
            let tokens = spans.iter().copied().max().unwrap_or(0);
            let batch = arrays.len();
            (arrays, batch, tokens, spans)
        } else {
            let array = QueryArray::new(queries, runtime)?;
            let (batch, tokens) = match *array.shape() {
                [tokens, width] if width == dim => (1, tokens),
                [batch, tokens, width] if width == dim => (batch, tokens),
                _ => {
                    return Err(PyValueError::new_err(
                        "Expected a 2D or 3D query array with the index dimension",
                    ))
                },
            };
            let rows = batch
                .checked_mul(tokens)
                .ok_or_else(|| PyValueError::new_err("Query shape overflow"))?;
            (vec![array], batch, tokens, vec![rows])
        };
        let len = batch
            .checked_mul(tokens)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| PyValueError::new_err("Query shape overflow"))?;
        let device = PreparedQueries::new(runtime, len).map_err(runtime_error)?;
        let result = (|| {
            for (i, (array, rows)) in arrays.iter().zip(spans).enumerate() {
                array.copy(runtime, &device, i * tokens * dim, rows * dim, round_half)?;
            }
            device.check(runtime)
        })();
        if result.is_err() && runtime.synchronize_queries().is_err() {
            std::mem::forget(arrays);
        }
        result.map_err(runtime_error)?;
        Ok(CudaQueryBatch {
            device,
            batch,
            tokens,
            dim,
        })
    }

    #[pyo3(signature = (queries, top_k, nprobe=4, bound=128, t_prime=8000,
        centroid_score_threshold=0.4, max_candidates=256, batch_size=32,
        max_rows_per_query=4000000, subsets=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        queries: &Bound<'_, PyAny>,
        top_k: usize,
        nprobe: usize,
        bound: usize,
        t_prime: i64,
        centroid_score_threshold: f32,
        max_candidates: usize,
        batch_size: usize,
        max_rows_per_query: usize,
        subsets: Option<Vec<Vec<i64>>>,
    ) -> PyResult<Vec<Vec<(i64, f32)>>> {
        let options = CudaSearchOptions {
            selection: SelectionOptions {
                bound,
                nprobe,
                t_prime,
                threshold: centroid_score_threshold,
            },
            k: top_k,
            max_candidates,
            batch_size,
            max_rows_per_query,
        };
        let result = if let Ok(prepared) = queries.extract::<PyRef<'_, CudaQueryBatch>>() {
            if prepared.dim != self.dim() {
                return Err(PyValueError::new_err(
                    "Query dimension does not match the index",
                ));
            }
            let values = &prepared.device.values;
            let (batch, tokens) = (prepared.batch, prepared.tokens);
            py.detach(|| match &self.index {
                CudaSearchIndex::Single(index) => {
                    index.search_prepared(values, batch, tokens, &options, subsets.as_deref())
                },
                CudaSearchIndex::Sharded(index) => {
                    index.search_prepared(values, batch, tokens, &options, subsets.as_deref())
                },
            })
        } else {
            let queries = queries.extract::<PyReadonlyArrayDyn<'_, f32>>()?;
            let (batch, tokens, dim) = match *queries.shape() {
                [tokens, dim] => (1, tokens, dim),
                [batch, tokens, dim] => (batch, tokens, dim),
                _ => {
                    return Err(PyValueError::new_err(
                        "Expected [tokens, dim] or [batch, tokens, dim]",
                    ))
                },
            };
            if dim != self.dim() || !queries.is_c_contiguous() {
                return Err(PyValueError::new_err(
                    "queries must be C-contiguous with the index dimension",
                ));
            }
            let queries = queries.as_slice()?.to_vec();
            py.detach(|| match &self.index {
                CudaSearchIndex::Single(index) => {
                    index.search(&queries, batch, tokens, &options, subsets.as_deref())
                },
                CudaSearchIndex::Sharded(index) => {
                    index.search(&queries, batch, tokens, &options, subsets.as_deref())
                },
            })
        };
        result
            .map(|results| {
                results
                    .into_iter()
                    .map(|result| result.passage_ids.into_iter().zip(result.scores).collect())
                    .collect()
            })
            .map_err(runtime_error)
    }

    fn update_tombstones(&mut self, passage_ids: Vec<i64>) {
        match &mut self.index {
            CudaSearchIndex::Single(index) => index.update_tombstones(&passage_ids),
            CudaSearchIndex::Sharded(index) => index.update_tombstones(&passage_ids),
        }
    }
}

impl CudaSearcher {
    fn runtime(&self) -> &CudaRuntime {
        match &self.index {
            CudaSearchIndex::Single(index) => index.runtime(),
            CudaSearchIndex::Sharded(index) => index.runtime(),
        }
    }

    fn metadata(&self) -> &crate::storage::metadata::IndexMetadata {
        match &self.index {
            CudaSearchIndex::Single(index) => index.metadata(),
            CudaSearchIndex::Sharded(index) => index.metadata(),
        }
    }
}
