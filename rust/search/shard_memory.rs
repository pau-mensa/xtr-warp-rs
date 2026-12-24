//! Load-time VRAM recommendations for a reference search workload.

use crate::storage::{
    compacted::CompactedLayout, npy::NpyHeader, posting_publish::read_guard,
    sharding::shard_boundaries,
};
use anyhow::{ensure, Result};
use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;
use tch::Device;

// Account for two prepared batches, each with sixteen 64-token queries.
// Settings can differ at search time. This is a placement estimate, not an
// allocation limit for an arbitrary search request.
const TOKENS: u64 = 64;
const BATCH_QUERIES: u64 = 16;
const IN_FLIGHT_BATCHES: u64 = 2;
const PROBES: usize = 4;
const BOUND: u64 = 128;
const CANDIDATE_BYTES: u64 = 24;
const MERGER_BYTES_PER_ROW: u64 = 256;
const WAVE_ROWS: u64 = 4_000_000;

pub(crate) struct ShardMemory {
    layout: CompactedLayout,
    posting_row_bytes: u64,
    scoring_workspace: u64,
}

impl ShardMemory {
    pub(crate) fn open(root: &Path) -> Result<Self> {
        let _publication = read_guard(root)?;
        let layout = CompactedLayout::open_locked(root)?;
        let posting_row_bytes = NpyHeader::open(&layout.codes_path)?.dtype.element_size()
            + u64::try_from(layout.packed_dim)?;
        let centroids = layout.metadata.num_centroids as u64;
        let dim = layout.metadata.dim as u64;
        let selector = centroids
            .saturating_mul(4)
            .saturating_add(dim.saturating_mul(4))
            .saturating_add(BOUND.min(centroids) * 12)
            .saturating_add(PROBES as u64 * 32);
        let filter = (layout.metadata.next_passage_id.max(0) as u64).saturating_mul(8);
        let query_rows = selected_rows(&layout.sizes).saturating_mul(TOKENS);
        let wave_rows = query_rows
            .saturating_mul(BATCH_QUERIES)
            .min(WAVE_ROWS)
            .max(query_rows);
        let preparation = selector
            .saturating_mul(TOKENS)
            .saturating_add(filter)
            .saturating_mul(BATCH_QUERIES * IN_FLIGHT_BATCHES);
        let scoring_workspace =
            preparation.saturating_add(wave_rows.saturating_mul(MERGER_BYTES_PER_ROW));
        Ok(Self {
            layout,
            posting_row_bytes,
            scoring_workspace,
        })
    }

    fn cells(&self) -> usize {
        self.layout.sizes.len()
    }

    fn rows(&self, cells: &Range<usize>) -> u64 {
        (self.layout.offsets[cells.end] - self.layout.offsets[cells.start]) as u64
    }

    fn estimate(&self, cells: Range<usize>, scoring: bool) -> (u64, u64) {
        let weights = (1_u64 << self.layout.metadata.nbits) * 4;
        let local_boundaries = (cells.len() as u64).saturating_mul(16).saturating_add(8);
        let mut resident = self
            .rows(&cells)
            .saturating_mul(self.posting_row_bytes)
            .saturating_add(local_boundaries)
            .saturating_add(weights);
        let mut workspace = selected_rows(&self.layout.sizes[cells])
            .saturating_mul(TOKENS * BATCH_QUERIES * IN_FLIGHT_BATCHES * CANDIDATE_BYTES);
        if scoring {
            let centroids = self.cells() as u64;
            let shared = (self.layout.metadata.dim as u64)
                .saturating_mul(4)
                .saturating_add(8);
            resident = resident.saturating_add(centroids.saturating_mul(shared));
            workspace = workspace.saturating_add(self.scoring_workspace);
        }
        (resident, workspace)
    }

    pub(crate) fn estimate_map(&self, ratios: &[(Device, f64)]) -> Result<Vec<(u64, u64)>> {
        let weights: Vec<_> = ratios.iter().map(|(_, ratio)| *ratio).collect();
        let shards = shard_boundaries(&self.layout.offsets, &weights)?;
        let scoring = ratios.iter().position(|(device, _)| device.is_cuda());
        Ok(shards
            .into_iter()
            .zip(ratios)
            .enumerate()
            .map(|(i, (cells, (device, _)))| {
                if device.is_cuda() {
                    self.estimate(cells, scoring == Some(i))
                } else {
                    (0, 0)
                }
            })
            .collect())
    }

    /// Return the original input position and a placement weight for each
    /// device used by the greedy contiguous placement.
    pub(crate) fn plan(&self, devices: &[(Device, u64)]) -> Result<Vec<(usize, f64)>> {
        let unique: HashSet<_> = devices.iter().map(|(device, _)| *device).collect();
        ensure!(
            unique.len() == devices.len(),
            "Duplicate physical devices in shard map"
        );
        let cpu = devices
            .iter()
            .position(|(device, _)| *device == Device::Cpu);
        let fits = |cells, scoring, free| {
            let (resident, workspace) = self.estimate(cells, scoring);
            resident.saturating_add(workspace) <= free
        };
        let Some(scoring) = devices
            .iter()
            .position(|(device, free)| device.is_cuda() && fits(0..0, true, *free))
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
                if fits(start..middle, i == scoring, free) {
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
