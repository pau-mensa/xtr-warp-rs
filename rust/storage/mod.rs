pub(crate) mod chunk;
pub mod compacted;
pub mod compaction;
pub mod compaction_merge;
pub mod embedding_source;
pub mod metadata;
pub mod npy;
pub(crate) mod posting_publish;
#[cfg(feature = "native-python")]
pub(crate) mod shard_memory;
pub mod sharding;
pub mod tombstones;

pub(crate) fn sync_dir(path: &std::path::Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    std::fs::File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}
