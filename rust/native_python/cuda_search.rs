use super::{dlpack::CudaArray, runtime_error};
use crate::backend::cuda::{
    query::PreparedQueries, rerank::RerankWorkspace, sharded::ShardedIndex, CudaIndex, CudaRuntime,
    CudaSearchOptions, SelectionOptions,
};
use crate::storage::pole::{validate_stage1_skip_frac, ProbeWeighting};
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

fn upload_arrays(
    runtime: &CudaRuntime,
    arrays: Vec<QueryArray>,
    segments: Vec<(usize, usize)>,
    len: usize,
    round_half: bool,
) -> PyResult<PreparedQueries> {
    let device = PreparedQueries::new(runtime, len).map_err(runtime_error)?;
    let result = (|| {
        for (array, (start, len)) in arrays.iter().zip(segments) {
            array.copy(runtime, &device, start, len, round_half)?;
        }
        device.check(runtime)
    })();
    if result.is_err() && runtime.synchronize_queries().is_err() {
        std::mem::forget(arrays);
    }
    result.map_err(runtime_error)?;
    Ok(device)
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
        let segments = spans
            .into_iter()
            .enumerate()
            .map(|(i, rows)| (i * tokens * dim, rows * dim))
            .collect();
        let device = upload_arrays(runtime, arrays, segments, len, round_half)?;
        Ok(CudaQueryBatch {
            device,
            batch,
            tokens,
            dim,
        })
    }

    #[pyo3(signature = (queries, top_k, nprobe=4, bound=128, t_prime=8000,
        centroid_score_threshold=0.4, max_candidates=256, batch_size=32,
        max_rows_per_query=4000000, subsets=None, cuda_workspace_bytes=None,
        refine_candidates=None, probe_weighting="uniform", stage1_skip_frac=0.0,
        nibble_lut=None))]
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
        cuda_workspace_bytes: Option<usize>,
        refine_candidates: Option<usize>,
        probe_weighting: &str,
        stage1_skip_frac: f32,
        nibble_lut: Option<bool>,
    ) -> PyResult<Vec<Vec<(i64, f32)>>> {
        let probe_weighting = probe_weighting
            .parse::<ProbeWeighting>()
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
        validate_stage1_skip_frac(stage1_skip_frac)
            .map_err(|err| PyValueError::new_err(err.to_string()))?;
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
            cuda_workspace_bytes,
            refine_candidates,
            probe_weighting,
            stage1_skip_frac,
            nibble_lut,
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

#[pyclass]
pub(super) struct CudaReranker {
    runtime: CudaRuntime,
}

#[pymethods]
impl CudaReranker {
    #[new]
    fn new(ordinal: usize) -> PyResult<Self> {
        Ok(Self {
            runtime: CudaRuntime::new(ordinal).map_err(runtime_error)?,
        })
    }

    fn prepare_queries(&self, queries: &Bound<'_, PyAny>) -> PyResult<CudaQueryBatch> {
        let input = QueryArray::new(queries, &self.runtime)?;
        let (batch, tokens, dim) = match *input.shape() {
            [tokens, dim] => (1, tokens, dim),
            [batch, tokens, dim] => (batch, tokens, dim),
            _ => return Err(PyValueError::new_err("Expected a 2D or 3D query array")),
        };
        let len = batch
            .checked_mul(tokens)
            .and_then(|n| n.checked_mul(dim))
            .ok_or_else(|| PyValueError::new_err("Query shape overflow"))?;
        let device = upload_arrays(&self.runtime, vec![input], vec![(0, len)], len, false)?;
        Ok(CudaQueryBatch {
            device,
            batch,
            tokens,
            dim,
        })
    }

    fn rerank(
        &self,
        queries: PyRef<'_, CudaQueryBatch>,
        query: usize,
        documents: &Bound<'_, PyList>,
        passage_ids: Vec<i64>,
        top_k: usize,
    ) -> PyResult<Vec<(i64, f32)>> {
        let dim = queries.dim;
        if query >= queries.batch || documents.len() != passage_ids.len() {
            return Err(PyValueError::new_err(
                "Invalid reranking query or candidate list",
            ));
        }
        if passage_ids.is_empty() || top_k == 0 {
            return Ok(Vec::new());
        }

        // Preserving passage ID order in slots makes tie ordering independent
        // of the order in which the caller supplies the candidates.
        let mut order = passage_ids.into_iter().enumerate().collect::<Vec<_>>();
        order.sort_unstable_by_key(|&(_, pid)| pid);
        let runtime = &self.runtime;
        let workspace = RerankWorkspace::new(runtime, order.len()).map_err(runtime_error)?;
        let limit = (64 * 1024 * 1024) / size_of::<f32>();
        let mut arrays = Vec::new();
        let mut segments = Vec::new();
        let mut offsets = vec![0];
        let mut elements = 0usize;
        let mut first = 0;
        let start_query = query * queries.tokens * dim;
        for (slot, &(i, _)) in order.iter().enumerate() {
            let item = documents.get_item(i)?;
            let array = QueryArray::new(&item, runtime)?;
            let [rows, width] = *array.shape() else {
                return Err(PyValueError::new_err("Expected a document matrix"));
            };
            if rows == 0 || width != dim {
                return Err(PyValueError::new_err(
                    "Expected a nonempty document matrix with the query dimension",
                ));
            }
            let len = rows
                .checked_mul(dim)
                .ok_or_else(|| PyValueError::new_err("Document shape overflow"))?;
            if !arrays.is_empty() && len > limit.saturating_sub(elements) {
                let packed = upload_arrays(
                    runtime,
                    std::mem::take(&mut arrays),
                    std::mem::take(&mut segments),
                    elements,
                    false,
                )?;
                workspace
                    .score(
                        &queries.device.values,
                        start_query,
                        queries.tokens,
                        dim,
                        &packed.values,
                        &offsets,
                        first,
                    )
                    .map_err(runtime_error)?;
                offsets.truncate(1);
                elements = 0;
                first = slot;
            }
            segments.push((elements, len));
            elements = elements
                .checked_add(len)
                .ok_or_else(|| PyValueError::new_err("Document batch size overflow"))?;
            let end = offsets
                .last()
                .copied()
                .unwrap_or(0u64)
                .checked_add(rows as u64)
                .ok_or_else(|| PyValueError::new_err("Document row count overflow"))?;
            offsets.push(end);
            arrays.push(array);
        }
        let packed = upload_arrays(runtime, arrays, segments, elements, false)?;
        workspace
            .score(
                &queries.device.values,
                start_query,
                queries.tokens,
                dim,
                &packed.values,
                &offsets,
                first,
            )
            .map_err(runtime_error)?;
        let pids = order.into_iter().map(|(_, pid)| pid).collect::<Vec<_>>();
        let ranked = workspace.finish(&pids, top_k).map_err(runtime_error)?;
        Ok(ranked.passage_ids.into_iter().zip(ranked.scores).collect())
    }
}
