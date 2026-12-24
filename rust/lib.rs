//! XTR-WARP search and indexing primitives.

pub mod backend;
pub mod indexing;
pub mod storage;

#[cfg(feature = "legacy-torch")]
pub mod index;
#[cfg(feature = "legacy-torch")]
pub mod search;
#[cfg(feature = "legacy-torch")]
pub mod utils;

#[cfg(feature = "legacy-torch")]
mod python;
