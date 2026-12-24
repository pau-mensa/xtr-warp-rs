# Native compaction from encoded chunks

Full posting rebuilds now read the existing encoded NPY chunks through
buffered streams. The first pass counts centroid rows. The second pass
writes bounded disk partitions keyed by final ordinals, then scatters each
partition directly into the output order. Each partition validates its
record count and rejects out-of-range or duplicate ordinals. The four
output files are fully written and synced in a staging directory before
their individual renames replace the old inodes.

The legacy index creation and compaction entry points share this Rust
writer. They still resolve document versions, maintain chunk metadata and
publish index-level metadata. Recovery across an interrupted multi-file
publish is a separate step.

## Full saved indexes

Peak RSS includes process startup. The legacy driver links Torch. The
native comparison was built with `--no-default-features` and links neither
Torch nor CUDA. Both invoke only the full posting rebuild. The input
encoded chunks were symlinked into fresh scratch directories, and the
source indexes were read-only throughout the benchmark. Quora compares
two alternating rounds with an additional 32 MiB native partition
control. LoTTE compares one run per mode.

| Index | Embeddings | Variant | Seconds | Peak RSS (MiB) |
|---|---:|---|---:|---:|
| Quora D=96 | 8,140,872 | Legacy | 1.08 | 631.7 |
| Quora D=96 | 8,140,872 | Native, 256 MiB partitions | 0.57 | 231.5 |
| Quora D=96 | 8,140,872 | Native, 32 MiB partitions | 0.50 | 46.5 |
| LoTTE D=128 | 42,572,196 | Legacy | 6.20 | 1,189.0 |
| LoTTE D=128 | 42,572,196 | Native, 256 MiB partitions | 3.15 | 240.1 |

Both versions returned identical counts. All four NPY payload hashes and
layouts matched the saved indexes, including the small-partition run.
Timings include publishing the outputs. The native writer additionally
syncs their contents before publication.
