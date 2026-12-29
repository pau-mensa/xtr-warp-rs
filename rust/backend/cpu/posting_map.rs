//! Host-owned shared posting map for CPU and hybrid Stage-2 exact refinement.

use super::index::CpuIndex;
use crate::storage::posting_map::{
    compute_inv_norm_scale, dequantize_inv_norm, quantize_inv_norm, reorder_weights, safe_inv_norm,
    sample_ref_indices, HostPostingLayout, BLOCK_SHIFT, LANE_MASK,
};
use anyhow::Result;
use std::collections::HashSet;

pub(crate) enum CpuDocSlots {
    Dense(usize),
    Sparse(Vec<i64>),
}

impl CpuDocSlots {
    fn build(index: &CpuIndex, total_rows: usize) -> Self {
        let dense_limit = index
            .metadata
            .num_passages
            .max(1024)
            .saturating_mul(2)
            .min(u32::MAX as usize) as i64;
        let mut max_pid = -1i64;
        for row in 0..total_rows {
            let pid = index.pids.get(row);
            if pid > max_pid {
                max_pid = pid;
                if max_pid >= dense_limit {
                    break;
                }
            }
        }
        if max_pid < dense_limit {
            return Self::Dense((max_pid + 1).max(0) as usize);
        }
        let mut distinct = HashSet::new();
        for row in 0..total_rows {
            let pid = index.pids.get(row);
            if pid >= 0 {
                distinct.insert(pid);
            }
        }
        let mut ids: Vec<i64> = distinct.into_iter().collect();
        ids.sort_unstable();
        Self::Sparse(ids)
    }

    pub(crate) fn count(&self) -> usize {
        match self {
            Self::Dense(count) => *count,
            Self::Sparse(ids) => ids.len(),
        }
    }

    #[inline]
    pub(crate) fn slot_of(&self, pid: i64) -> Option<usize> {
        if pid < 0 {
            return None;
        }
        match self {
            Self::Dense(count) => {
                let slot = usize::try_from(pid).ok()?;
                (slot < *count).then_some(slot)
            },
            Self::Sparse(ids) => ids.binary_search(&pid).ok(),
        }
    }
}

pub(crate) struct CpuPostingMap {
    pub(crate) block_directory: Vec<[u32; 2]>,
    pub(crate) doc_offsets: Vec<u32>,
    pub(crate) refs: Vec<u32>,
    pub(crate) inv_norm_scales: Vec<u8>,
    pub(crate) scale_min: f32,
    pub(crate) scale_step: f32,
    pub(crate) doc_slots: CpuDocSlots,
}

impl CpuPostingMap {
    #[cfg(all(feature = "cuda", feature = "native-python"))]
    pub(crate) fn sample_inv_norms(index: &CpuIndex) -> Result<Vec<f32>> {
        if index.metadata.cap_codec.is_some() {
            return Ok(Vec::new());
        }
        let cell_sizes: Vec<i64> = index
            .offsets
            .windows(2)
            .map(|w| i64::try_from(w[1] - w[0]))
            .collect::<std::result::Result<_, _>>()?;
        let total_rows = *index.offsets.last().unwrap_or(&0);
        let doc_slots = CpuDocSlots::build(index, total_rows);
        let layout = HostPostingLayout::build(&cell_sizes, doc_slots.count(), |row| {
            doc_slots.slot_of(index.pids.get(row))
        })?;
        let reordered = reorder_weights(&index.weights, index.metadata.nbits)?;
        let mut centroid_buf = vec![0.0f32; index.metadata.dim];
        Ok(sample_ref_indices(layout.refs.len())
            .into_iter()
            .map(|idx| {
                row_inv_norm(
                    index,
                    &layout.block_directory,
                    &reordered,
                    layout.refs[idx as usize],
                    &mut centroid_buf,
                )
            })
            .collect())
    }

    pub(crate) fn build_with_scale(
        index: &CpuIndex,
        scale_override: Option<(f32, f32)>,
    ) -> Result<Self> {
        let cell_sizes: Vec<i64> = index
            .offsets
            .windows(2)
            .map(|w| i64::try_from(w[1] - w[0]))
            .collect::<std::result::Result<_, _>>()?;
        let total_rows = *index.offsets.last().unwrap_or(&0);
        let doc_slots = CpuDocSlots::build(index, total_rows);
        let layout = HostPostingLayout::build(&cell_sizes, doc_slots.count(), |row| {
            doc_slots.slot_of(index.pids.get(row))
        })?;

        if index.metadata.cap_codec.is_some() {
            // CapCodec reconstructed vectors already have exact unit norm, so
            // PostingMap omits inv_norm_scales (saving 1N bytes).
            return Ok(Self {
                block_directory: layout.block_directory,
                doc_offsets: layout.doc_offsets,
                refs: layout.refs,
                inv_norm_scales: Vec::new(),
                scale_min: 1.0,
                scale_step: 0.0,
                doc_slots,
            });
        }

        let reordered = reorder_weights(&index.weights, index.metadata.nbits)?;
        let mut centroid_buf = vec![0.0f32; index.metadata.dim];

        let (scale_min, scale_step) = match scale_override {
            Some(pair) => pair,
            None => {
                let sample: Vec<f32> = sample_ref_indices(layout.refs.len())
                    .into_iter()
                    .map(|idx| {
                        row_inv_norm(
                            index,
                            &layout.block_directory,
                            &reordered,
                            layout.refs[idx as usize],
                            &mut centroid_buf,
                        )
                    })
                    .collect();
                compute_inv_norm_scale(&sample)
            },
        };

        let inv_norm_scales: Vec<u8> = layout
            .refs
            .iter()
            .map(|&r| {
                let inv = row_inv_norm(
                    index,
                    &layout.block_directory,
                    &reordered,
                    r,
                    &mut centroid_buf,
                );
                quantize_inv_norm(inv, scale_min, scale_step)
            })
            .collect();

        Ok(Self {
            block_directory: layout.block_directory,
            doc_offsets: layout.doc_offsets,
            refs: layout.refs,
            inv_norm_scales,
            scale_min,
            scale_step,
            doc_slots,
        })
    }

    #[inline]
    pub(crate) fn scale_at(&self, pos: usize) -> f32 {
        dequantize_inv_norm(self.inv_norm_scales[pos], self.scale_min, self.scale_step)
    }
}

fn row_inv_norm(
    index: &CpuIndex,
    block_directory: &[[u32; 2]],
    reordered: &[f32],
    r: u32,
    centroid_buf: &mut [f32],
) -> f32 {
    let block = (r >> BLOCK_SHIFT) as usize;
    let lane = (r & LANE_MASK) as usize;
    let [phys_base, cell] = block_directory[block];
    let phys_row = phys_base as usize + lane;
    let packed_dim = index.packed_dim;
    index.centroids.copy_centroid(cell as usize, centroid_buf);
    let packed = &index.residuals[phys_row * packed_dim..(phys_row + 1) * packed_dim];
    let dim_scales = index.dim_scales.as_deref();
    let scale_at = |d: usize| dim_scales.map_or(1.0, |s| s[d]);
    let mut norm_sq = 0.0f32;
    if index.metadata.nbits == 4 {
        for (i, &byte) in packed.iter().enumerate() {
            let d = 2 * i;
            let v0 = centroid_buf[d] + scale_at(d) * reordered[(byte >> 4) as usize];
            let v1 = centroid_buf[d + 1] + scale_at(d + 1) * reordered[(byte & 0x0f) as usize];
            norm_sq += v0 * v0 + v1 * v1;
        }
    } else if index.metadata.nbits == 2 {
        for (i, &byte) in packed.iter().enumerate() {
            let d = 4 * i;
            let v0 = centroid_buf[d] + scale_at(d) * reordered[(byte >> 6) as usize];
            let v1 = centroid_buf[d + 1] + scale_at(d + 1) * reordered[((byte >> 4) & 3) as usize];
            let v2 = centroid_buf[d + 2] + scale_at(d + 2) * reordered[((byte >> 2) & 3) as usize];
            let v3 = centroid_buf[d + 3] + scale_at(d + 3) * reordered[(byte & 3) as usize];
            norm_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }
    } else {
        for (i, &byte) in packed.iter().enumerate() {
            let d = 8 * i;
            for bit in 0..8 {
                let code = ((byte >> (7 - bit)) & 1) as usize;
                let v = centroid_buf[d + bit] + scale_at(d + bit) * reordered[code];
                norm_sq += v * v;
            }
        }
    }
    safe_inv_norm(norm_sq)
}
