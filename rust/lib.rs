//! XTR-WARP search and indexing primitives.

pub mod backend;
pub mod indexing;
#[cfg(feature = "native-python")]
pub mod native_python;
pub mod storage;

#[cfg(feature = "native-python")]
#[pyo3::pymodule]
fn xtr_warp_rs(module: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    native_python::register(module)
}
