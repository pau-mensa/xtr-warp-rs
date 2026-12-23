//! Native CUDA runtime and ahead-of-time compiled kernels.

mod residual;
mod runtime;

pub use residual::{CudaPackedIndex, PackedScores, ScoreKernel, SelectedCell};
pub use runtime::{cuda_device_count, CudaRuntime};
