pub mod cap_codec;
pub(crate) mod chunk;
pub mod compacted;
pub mod compaction;
pub mod compaction_merge;
pub mod embedding_source;
pub mod metadata;
pub mod npy;
pub mod pole;
pub(crate) mod posting_map;
pub(crate) mod posting_publish;
#[cfg(feature = "native-python")]
pub(crate) mod shard_memory;
pub mod sharding;
pub mod tombstones;

pub(crate) fn sync_file(path: &std::path::Path) -> anyhow::Result<()> {
    use anyhow::Context;

    // FlushFileBuffers requires a handle with write access on Windows.
    let file = std::fs::File::options()
        .read(true)
        .write(cfg!(windows))
        .open(path)
        .with_context(|| format!("Opening {} for synchronization", path.display()))?;
    file.sync_all()
        .with_context(|| format!("Synchronizing {}", path.display()))
}

pub(crate) fn sync_dir(path: &std::path::Path) -> anyhow::Result<()> {
    #[cfg(unix)]
    std::fs::File::open(path)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = path;
    Ok(())
}
