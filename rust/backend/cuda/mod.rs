//! Native CUDA runtime and ahead-of-time compiled kernels.

mod runtime;

pub use runtime::{cuda_device_count, CudaRuntime};
