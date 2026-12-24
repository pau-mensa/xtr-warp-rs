use super::runtime_error;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::path::PathBuf;
use xtr_warp_rs::backend::cpu::{index::CpuIndex, search::CpuSearchOptions, CentroidLayout};
use xtr_warp_rs::storage::tombstones::delete_from_index;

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
