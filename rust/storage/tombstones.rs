//! Atomic NPY deletion snapshots shared by the search and maintenance paths.

use super::npy::{read_integer_payload, write_header, Dtype};
use super::posting_publish::IndexWriter;
use anyhow::{Context, Result};
use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufWriter, ErrorKind, Write};
use std::path::Path;

const TOMBSTONES: &str = "deleted_pids.npy";

/// Read the index's tombstones, treating an absent file as an empty snapshot.
pub fn load_tombstones(index_path: &Path) -> Result<HashSet<i64>> {
    let path = index_path.join(TOMBSTONES);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(err) => return Err(err).with_context(|| format!("Opening {}", path.display())),
    };
    Ok(read_integer_payload(file)
        .with_context(|| format!("Reading {}", path.display()))?
        .into_iter()
        .collect())
}

/// Add a batch of passage IDs without rewriting index postings.
pub fn delete_from_index(passage_ids: &[i64], index_path: &Path) -> Result<()> {
    if passage_ids.is_empty() {
        return Ok(());
    }
    let _publication = IndexWriter::lock(index_path)?;
    let _lock = lock_writers(index_path)?;
    let mut tombstones = load_tombstones(index_path)?;
    let original = tombstones.len();
    tombstones.extend(passage_ids);
    if original != tombstones.len() {
        publish(&tombstones, index_path)?;
    }
    Ok(())
}

/// Remove specific tombstones after their rows have been replaced or pruned.
pub fn remove_tombstones(
    passage_ids: impl IntoIterator<Item = i64>,
    index_path: &Path,
) -> Result<()> {
    let _publication = IndexWriter::lock(index_path)?;
    remove_published_tombstones(passage_ids, index_path)
}

/// Called during publication or replay, with the index writer lock held.
pub(super) fn remove_published_tombstones(
    passage_ids: impl IntoIterator<Item = i64>,
    index_path: &Path,
) -> Result<()> {
    let mut passage_ids = passage_ids.into_iter().peekable();
    if passage_ids.peek().is_none() {
        return Ok(());
    }
    let _lock = lock_writers(index_path)?;
    let mut tombstones = load_tombstones(index_path)?;
    let original = tombstones.len();
    for pid in passage_ids {
        tombstones.remove(&pid);
    }
    if original != tombstones.len() {
        publish(&tombstones, index_path)?;
    }
    Ok(())
}

/// Publish a replacement snapshot, or remove the file if the snapshot is empty.
pub fn save_tombstones(tombstones: &HashSet<i64>, index_path: &Path) -> Result<()> {
    let _publication = IndexWriter::lock(index_path)?;
    let _lock = lock_writers(index_path)?;
    publish(tombstones, index_path)
}

/// Remove the current snapshot.
pub fn clear_tombstones(index_path: &Path) -> Result<()> {
    save_tombstones(&HashSet::new(), index_path)
}

fn lock_writers(index_path: &Path) -> Result<File> {
    // Writers lock a stable inode. The NPY snapshot inode changes each time
    // we publish so existing readers can continue reading a complete version.
    let path = index_path.join(".deleted_pids.lock");
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .with_context(|| format!("Opening {}", path.display()))?;
    file.lock()
        .with_context(|| format!("Locking {}", path.display()))?;
    Ok(file)
}

fn publish(tombstones: &HashSet<i64>, index_path: &Path) -> Result<()> {
    let target = index_path.join(TOMBSTONES);
    if tombstones.is_empty() {
        match fs::remove_file(&target) {
            Ok(()) => (),
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(()),
            Err(err) => return Err(err).with_context(|| format!("Removing {}", target.display())),
        }
    } else {
        let mut pids: Vec<i64> = tombstones.iter().copied().collect();
        pids.sort_unstable();
        let mut tmp = tempfile::Builder::new()
            .prefix(".deleted_pids.")
            .tempfile_in(index_path)?;
        {
            let mut writer = BufWriter::new(tmp.as_file_mut());
            write_header(&mut writer, Dtype::I64, &[pids.len()])?;
            for pid in pids {
                writer.write_all(&pid.to_le_bytes())?;
            }
            writer.flush()?;
        }
        tmp.as_file().sync_all()?;
        tmp.persist(&target)
            .with_context(|| format!("Publishing {}", target.display()))?;
    }
    #[cfg(unix)]
    File::open(index_path)?.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::storage::npy::{read_integer_vector, write_header};
    use std::sync::Barrier;

    #[test]
    fn old_int32_snapshots_and_concurrent_writers() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        assert!(load_tombstones(path)?.is_empty());
        let target = path.join(TOMBSTONES);
        let mut file = File::create(&target)?;
        write_header(&mut file, Dtype::I32, &[3])?;
        for pid in [17i32, 3, 17] {
            file.write_all(&pid.to_le_bytes())?;
        }
        drop(file);
        assert_eq!(load_tombstones(path)?, HashSet::from([3, 17]));

        let barrier = Barrier::new(4);
        let large_pid = 1i64 << 40;
        std::thread::scope(|scope| {
            let workers: Vec<_> = (0..4)
                .map(|i| {
                    let barrier = &barrier;
                    scope.spawn(move || {
                        barrier.wait();
                        delete_from_index(&[large_pid + i, 17], path)
                    })
                })
                .collect();
            for worker in workers {
                worker.join().unwrap()?;
            }
            Ok::<_, anyhow::Error>(())
        })?;
        let expected = vec![
            3,
            17,
            large_pid,
            large_pid + 1,
            large_pid + 2,
            large_pid + 3,
        ];
        assert_eq!(read_integer_vector(&target)?, expected);

        remove_tombstones([3, large_pid + 1, -1], path)?;
        assert_eq!(
            read_integer_vector(&target)?,
            [17, large_pid, large_pid + 2, large_pid + 3]
        );
        let pruned = load_tombstones(path)?;
        delete_from_index(&[32], path)?;
        remove_tombstones(pruned, path)?;
        assert_eq!(load_tombstones(path)?, HashSet::from([32]));
        clear_tombstones(path)?;
        assert!(load_tombstones(path)?.is_empty());
        assert!(!target.exists());
        Ok(())
    }
}
