use pyo3::prelude::*;

#[pymodule]
fn xtr_warp_cuda_probe(module: &Bound<'_, PyModule>) -> PyResult<()> {
    xtr_warp_rs::native_python::register(module)
}
