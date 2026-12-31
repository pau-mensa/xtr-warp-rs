//! Native CUDA runtime and ahead-of-time compiled kernels.

mod assignment;
pub(crate) mod codec;
mod dense;
mod encoding;
mod index;
pub(crate) mod kmeans;
pub(crate) mod query;
mod ranges;
mod refine;
#[cfg(feature = "native-python")]
pub(crate) mod rerank;
mod residual;
mod runtime;
mod scoring;
mod search;
mod selector;
#[cfg(feature = "native-python")]
pub(crate) mod sharded;
#[cfg(feature = "native-python")]
mod transfer;
mod workspace;

pub use assignment::CudaCentroidAssigner;
pub use dense::{CudaCentroidIndex, DenseKernel, DenseScores};
pub use encoding::CudaResidualEncoder;
pub use index::CudaIndex;
pub use ranges::PreparedPostingRanges;
pub use residual::{CudaPackedIndex, PackedScores, ScoreKernel, SelectedCell};
pub use runtime::{cuda_device_count, cuda_device_name, cuda_free_bytes, CudaRuntime};
pub use scoring::ScoredPostingQuery;
pub use search::CudaSearchOptions;
pub use selector::{CentroidSelection, CudaPostingSizes, SelectionOptions};
