pub mod assignment;
pub mod codec_stats;
mod dense;
pub use dense::CentroidLayout;
pub mod encoding;
pub mod index;
pub(crate) mod int8_simd;
pub mod residual;
pub mod search;
