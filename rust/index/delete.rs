//! Legacy index maintenance uses the shared native tombstone format.

pub use crate::storage::tombstones::{
    clear_tombstones, delete_from_index, load_tombstones, save_tombstones,
};
