//! Load-time VRAM recommendations for a reference search workload.

use super::sharding::SearchDevice;
use crate::storage::{
    compacted::CompactedLayout, posting_publish::read_guard, sharding::shard_boundaries,
};
use anyhow::{ensure, Result};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;

const TOKENS: u64 = 64;
const PROBES: usize = 4;
const DENSE_BYTES: u64 = 128 * 1024 * 1024;

pub(crate) struct ShardMemory {
    layout: CompactedLayout,
    posting_row_bytes: u64,
}

impl ShardMemory {
    pub(crate) fn open(root: &Path) -> Result<Self> {
        let _publication = read_guard(root)?;
        let layout = CompactedLayout::open_locked(root)?;
        let cap_bytes = if layout.metadata.cap_codec.is_some() { 2 } else { 0 };
        let posting_row_bytes =
            layout.pid_dtype.element_size() + u64::try_from(layout.packed_dim)? + cap_bytes;
        Ok(Self {
            layout,
            posting_row_bytes,
        })
    }

    fn cells(&self) -> usize {
        self.layout.sizes.len()
    }

    fn rows(&self, cells: &Range<usize>) -> u64 {
        (self.layout.offsets[cells.end] - self.layout.offsets[cells.start]) as u64
    }

    fn estimate(&self, cells: Range<usize>) -> (u64, u64) {
        let count = self.cells() as u64;
        let dim = self.layout.metadata.dim as u64;
        let buckets = 1u64 << self.layout.metadata.nbits;
        let size_tables = if cells.len() == self.cells() { 1 } else { 2 };
        let resident = self
            .rows(&cells)
            .saturating_mul(self.posting_row_bytes)
            .saturating_add(count * dim * 4)
            .saturating_add(size_tables * (count * 16 + 8))
            .saturating_add(buckets * 4);
        let dense = (count * TOKENS * 32 * 4).min(DENSE_BYTES);
        let selector = dense.saturating_mul(2);
        let lut = TOKENS * dim * buckets * 4;
        let workspace = selected_rows(&self.layout.sizes[cells])
            .saturating_mul(TOKENS * 12)
            .saturating_add(selector)
            .saturating_add(lut);
        (resident, workspace)
    }

    pub(crate) fn estimate_map(&self, ratios: &[(SearchDevice, f64)]) -> Result<Vec<(u64, u64)>> {
        let weights: Vec<_> = ratios.iter().map(|(_, ratio)| *ratio).collect();
        let shards = shard_boundaries(&self.layout.offsets, &weights)?;
        Ok(shards
            .into_iter()
            .zip(ratios)
            .map(|(cells, (device, _))| {
                if device.is_cuda() {
                    self.estimate(cells)
                } else {
                    (0, 0)
                }
            })
            .collect())
    }

    /// Return the original input position and a placement weight for each
    /// device used by the greedy contiguous placement.
    pub(crate) fn plan(&self, devices: &[(SearchDevice, u64)]) -> Result<Vec<(usize, f64)>> {
        let unique: HashSet<_> = devices.iter().map(|(device, _)| *device).collect();
        ensure!(
            unique.len() == devices.len(),
            "Duplicate physical devices in shard map"
        );
        let cpu = devices
            .iter()
            .position(|(device, _)| *device == SearchDevice::Cpu);
        let fits = |cells, free| {
            let (resident, workspace) = self.estimate(cells);
            resident.saturating_add(workspace) <= free
        };
        let Some(scoring) = devices
            .iter()
            .position(|(device, free)| device.is_cuda() && fits(0..0, *free))
        else {
            return cpu
                .map(|i| vec![(i, 1.0)])
                .ok_or_else(|| anyhow::anyhow!("No CUDA device has room for shared search state"));
        };
        let total_rows = self.rows(&(0..self.cells()));
        if total_rows == 0 {
            return Ok(vec![(scoring, 1.0)]);
        }
        let offsets = &self.layout.offsets;
        let mut start = 0;
        let mut assigned = Vec::new();
        for (i, &(device, free)) in devices.iter().enumerate().skip(scoring) {
            if !device.is_cuda() || start == self.cells() {
                continue;
            }
            // Costs never decrease as a shard covers more adjacent cells.
            let mut end = start;
            let mut limit = self.cells();
            while end < limit {
                let middle = end + (limit - end).div_ceil(2);
                if fits(start..middle, free) {
                    end = middle;
                } else {
                    limit = middle - 1;
                }
            }
            if end < self.cells() {
                // A ratio ending at a repeated offset resolves to its first
                // occurrence, so leave those empty cells for the next shard.
                let offset = offsets[end];
                let fully_covered = offset == offsets[self.cells()];
                if fully_covered {
                    // The last positive ratio gets all trailing cells. Leave
                    // the last nonempty cell for another device if they do not fit.
                    end = offsets
                        .partition_point(|&value| value < offset)
                        .saturating_sub(1)
                        .max(start);
                } else {
                    end = offsets.partition_point(|&value| value < offset).max(start);
                }
            }
            let rows = self.rows(&(start..end));
            if rows > 0 || i == scoring {
                assigned.push((i, rows as f64 / total_rows as f64));
                if rows > 0 {
                    start = end;
                }
            }
        }
        if start < self.cells() {
            let cpu = cpu.ok_or_else(|| {
                anyhow::anyhow!(
                    "CUDA memory is insufficient for the remaining {} posting rows",
                    total_rows - offsets[start] as u64,
                )
            })?;
            assigned.push((
                cpu,
                (total_rows - offsets[start] as u64) as f64 / total_rows as f64,
            ));
        }

        let placement: Vec<_> = assigned
            .iter()
            .map(|&(i, ratio)| (devices[i].0, ratio))
            .collect();
        for ((resident, workspace), &(i, _)) in
            self.estimate_map(&placement)?.into_iter().zip(&assigned)
        {
            if devices[i].0.is_cuda() && resident.saturating_add(workspace) > devices[i].1 {
                return cpu
                    .map(|i| vec![(i, 1.0)])
                    .ok_or_else(|| anyhow::anyhow!("Rounded CUDA shard exceeds available memory"));
            }
        }
        Ok(assigned)
    }
}

/// Maximum posting visits per token for the reference number of probes.
fn selected_rows(sizes: &[i64]) -> u64 {
    let mut largest = [0; PROBES];
    for &size in sizes {
        if size > largest[0] {
            largest[0] = size;
            largest.sort_unstable();
        }
    }
    largest
        .into_iter()
        .fold(0u64, |sum, rows| sum.saturating_add(rows as u64))
}
