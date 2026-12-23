//! Native CUDA runtime and ahead-of-time compiled kernels.

mod residual;
mod runtime;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_merger;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_selector;

pub use residual::{CudaPackedIndex, PackedScores, ScoreKernel, SelectedCell};
pub use runtime::{cuda_device_count, CudaRuntime};
