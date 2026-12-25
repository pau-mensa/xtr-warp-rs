//! Native CUDA runtime and ahead-of-time compiled kernels.

mod assignment;
mod dense;
mod encoding;
mod index;
pub(crate) mod kmeans;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_assignment;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_dense;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_encoding;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_merger;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_runtime;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_selector;
#[cfg(all(feature = "legacy-torch", xtr_has_cuda_shim))]
pub(crate) mod legacy_transfer;
mod ranges;
mod residual;
mod runtime;
mod scoring;
mod search;
mod selector;
#[cfg(feature = "native-python")]
pub(crate) mod sharded;

pub use assignment::CudaCentroidAssigner;
pub use dense::{CudaCentroidIndex, DenseKernel, DenseScores};
pub use encoding::CudaResidualEncoder;
pub use index::CudaIndex;
pub use ranges::PreparedPostingRanges;
pub use residual::{CudaPackedIndex, PackedScores, ScoreKernel, SelectedCell};
pub use runtime::{cuda_device_count, cuda_free_bytes, CudaRuntime};
pub use scoring::ScoredPostingQuery;
pub use search::CudaSearchOptions;
pub use selector::{CentroidSelection, CudaPostingSizes, SelectionOptions};
