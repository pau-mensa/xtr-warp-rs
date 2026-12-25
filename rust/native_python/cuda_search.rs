use super::runtime_error;
use crate::backend::cuda::{sharded::ShardedIndex, CudaIndex, CudaSearchOptions, SelectionOptions};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;

/// Standalone CUDA search with a host reference document reducer.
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

    #[pyo3(signature = (queries, top_k, nprobe=4, bound=128, t_prime=8000,
        centroid_score_threshold=0.4, max_candidates=256, batch_size=32,
        max_rows_per_query=4000000, subsets=None))]
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        py: Python<'_>,
        queries: PyReadonlyArrayDyn<'_, f32>,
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
        py.detach(|| match &self.index {
            CudaSearchIndex::Single(index) => {
                index.search(&queries, batch, tokens, &options, subsets.as_deref())
            },
            CudaSearchIndex::Sharded(index) => {
                index.search(&queries, batch, tokens, &options, subsets.as_deref())
            },
        })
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
    fn metadata(&self) -> &crate::storage::metadata::IndexMetadata {
        match &self.index {
            CudaSearchIndex::Single(index) => index.metadata(),
            CudaSearchIndex::Sharded(index) => index.metadata(),
        }
    }
}
