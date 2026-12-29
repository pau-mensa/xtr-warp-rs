//! Shared logical-block posting map layout and inverse-norm quantization helpers.
//!
//! Keeps residuals in their existing centroid-ordered layout without duplication
//! or padding. Each centroid posting list is partitioned into logical 128-row
//! blocks (`ref = (block << 7) | lane`), grouped by internal document slot via an
//! O(N) counting scatter.

use crate::backend::cpu::residual::reverse_code;
use anyhow::{ensure, Context, Result};

pub const BLOCK_SIZE: usize = 128;
pub const BLOCK_SHIFT: u32 = 7;
pub const LANE_MASK: u32 = (BLOCK_SIZE as u32) - 1;
/// 32-bit `(block << 7) | lane` refs address up to `2^25` logical blocks.
pub const MAX_BLOCKS_32: usize = 1 << 25;
pub const INV_NORM_MIN_NORM: f32 = 1e-6;
pub const INV_NORM_SAMPLE_CAP: usize = 65_536;

/// Effective Stage-2 shortlist depth. `None` or `Some(0)` disables refinement;
/// positive values enforce `depth >= k`.
pub(crate) fn effective_refine_depth(refine_candidates: Option<usize>, k: usize) -> usize {
    match refine_candidates {
        None | Some(0) => 0,
        Some(depth) => depth.max(k),
    }
}

/// Host-side logical-block directory and document-grouped token references.
pub(crate) struct HostPostingLayout {
    /// `[phys_row_base, global_cell_id]` per logical 128-row block.
    pub(crate) block_directory: Vec<[u32; 2]>,
    /// Exclusive prefix sums of token counts per internal document slot (`len == num_docs + 1`).
    pub(crate) doc_offsets: Vec<u32>,
    /// 32-bit `(block << 7) | lane` references grouped by document slot.
    pub(crate) refs: Vec<u32>,
}

impl HostPostingLayout {
    /// Build logical 128-row blocks and group row references by document slot
    /// in O(N) time without sorting.
    pub(crate) fn build(
        cell_sizes: &[i64],
        num_docs: usize,
        row_slot: impl Fn(usize) -> Option<usize>,
    ) -> Result<Self> {
        let mut total_rows = 0usize;
        let mut num_blocks = 0usize;
        for &size in cell_sizes {
            ensure!(size >= 0, "Negative centroid posting count in posting map");
            let count = usize::try_from(size)?;
            total_rows = total_rows
                .checked_add(count)
                .context("Posting map row count overflow")?;
            num_blocks = num_blocks
                .checked_add(count.div_ceil(BLOCK_SIZE))
                .context("Posting map block count overflow")?;
        }
        ensure!(
            total_rows <= u32::MAX as usize,
            "Posting map exceeds 32-bit physical row addressing ({total_rows} rows)"
        );
        ensure!(
            num_blocks <= MAX_BLOCKS_32,
            "Posting map exceeds 32-bit logical block budget ({num_blocks} > {MAX_BLOCKS_32})"
        );

        let mut block_directory = Vec::with_capacity(num_blocks);
        let mut phys_base = 0usize;
        for (cell, &size) in cell_sizes.iter().enumerate() {
            let count = size as usize;
            let cell_u32 = u32::try_from(cell).context("Centroid ID exceeds u32")?;
            let mut offset = 0usize;
            while offset < count {
                block_directory.push([(phys_base + offset) as u32, cell_u32]);
                offset += BLOCK_SIZE;
            }
            phys_base += count;
        }
        debug_assert_eq!(block_directory.len(), num_blocks);
        debug_assert_eq!(phys_base, total_rows);

        // Pass 1: count rows per internal document slot.
        let mut counts = vec![0u32; num_docs];
        for row in 0..total_rows {
            if let Some(slot) = row_slot(row) {
                if slot < num_docs {
                    counts[slot] = counts[slot]
                        .checked_add(1)
                        .context("Document token count overflow in posting map")?;
                }
            }
        }

        let mut doc_offsets = Vec::with_capacity(num_docs + 1);
        doc_offsets.push(0u32);
        for &count in &counts {
            let next = doc_offsets
                .last()
                .unwrap()
                .checked_add(count)
                .context("Posting map reference count overflow")?;
            doc_offsets.push(next);
        }
        let total_refs = *doc_offsets.last().unwrap() as usize;
        let mut cursor = doc_offsets[..num_docs].to_vec();
        let mut refs = vec![0u32; total_refs];

        // Pass 2: scatter `(block << 7) | lane` into per-document ranges.
        let mut row = 0usize;
        let mut block_idx = 0usize;
        for &size in cell_sizes {
            let count = size as usize;
            let mut in_cell = 0usize;
            while in_cell < count {
                let block_len = BLOCK_SIZE.min(count - in_cell);
                let block_prefix = (block_idx as u32) << BLOCK_SHIFT;
                for lane in 0..block_len {
                    if let Some(slot) = row_slot(row) {
                        if slot < num_docs {
                            let pos = cursor[slot] as usize;
                            cursor[slot] += 1;
                            refs[pos] = block_prefix | (lane as u32);
                        }
                    }
                    row += 1;
                }
                in_cell += block_len;
                block_idx += 1;
            }
        }
        debug_assert_eq!(row, total_rows);
        debug_assert_eq!(block_idx, num_blocks);
        debug_assert_eq!(cursor, doc_offsets[1..]);

        Ok(Self {
            block_directory,
            doc_offsets,
            refs,
        })
    }
}

/// Reorder bucket weights into the raw packed code order stored in `residuals.compacted.npy`.
pub(crate) fn reorder_weights(weights: &[f32], nbits: u8) -> Result<Vec<f32>> {
    ensure!(matches!(nbits, 1 | 2 | 4), "Unsupported residual width");
    let buckets = 1usize << nbits;
    ensure!(weights.len() == buckets, "Invalid bucket weight length");
    Ok((0..buckets)
        .map(|raw| weights[reverse_code(raw, nbits)])
        .collect())
}

/// Deterministic strided sample indices shared by CPU and CUDA auto-ranging.
pub(crate) fn sample_ref_indices(len: usize) -> Vec<u32> {
    if len <= INV_NORM_SAMPLE_CAP {
        (0..len as u32).collect()
    } else {
        (0..INV_NORM_SAMPLE_CAP)
            .map(|i| ((i as u64 * len as u64) / INV_NORM_SAMPLE_CAP as u64) as u32)
            .collect()
    }
}

/// Compute auto-ranged `(scale_min, scale_step)` for 8-bit inverse-norm quantization.
/// Falls back cleanly to `[0.9, 1.1]` if the sample is empty or non-finite.
pub(crate) fn compute_inv_norm_scale(sample: &[f32]) -> (f32, f32) {
    let mut valid: Vec<f32> = sample
        .iter()
        .copied()
        .filter(|&v| v.is_finite() && v > 0.0)
        .collect();
    if valid.is_empty() {
        return (0.9, 0.2 / 255.0);
    }
    valid.sort_unstable_by(f32::total_cmp);
    let (lo, hi) = if valid.len() <= 2048 {
        (valid[0], valid[valid.len() - 1])
    } else {
        let trim = valid.len() * 5 / 10_000;
        (valid[trim], valid[valid.len() - 1 - trim])
    };
    if !lo.is_finite() || !hi.is_finite() || hi < lo {
        return (0.9, 0.2 / 255.0);
    }
    let span = hi - lo;
    let step = if span > 1e-7 { span / 255.0 } else { 0.0 };
    (lo, step)
}

#[inline(always)]
pub(crate) fn safe_inv_norm(norm_sq: f32) -> f32 {
    let norm = norm_sq.sqrt();
    if norm < INV_NORM_MIN_NORM || !norm.is_finite() {
        1.0
    } else {
        1.0 / norm
    }
}

#[inline(always)]
pub(crate) fn quantize_inv_norm(inv_norm: f32, scale_min: f32, scale_step: f32) -> u8 {
    if scale_step <= 0.0 || !inv_norm.is_finite() {
        0
    } else {
        ((inv_norm - scale_min) / scale_step)
            .round()
            .clamp(0.0, 255.0) as u8
    }
}

#[inline(always)]
pub(crate) fn dequantize_inv_norm(code: u8, scale_min: f32, scale_step: f32) -> f32 {
    scale_min + f32::from(code) * scale_step
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn logical_blocks_cover_edge_geometries_without_crossing_centroids() -> Result<()> {
        // Test empty, 1, 127, 128, 129, and multi-block skewed posting lists.
        let sizes = [0i64, 1, 127, 128, 129, 300, 0];
        let total: usize = sizes.iter().map(|&s| s as usize).sum();
        let pids: Vec<usize> = (0..total).map(|row| row % 7).collect();

        let layout = HostPostingLayout::build(&sizes, 9, |row| Some(pids[row]))?;
        // Expected block counts: 0 + 1 + 1 + 1 + 2 + 3 + 0 = 8 blocks.
        assert_eq!(layout.block_directory.len(), 8);
        assert_eq!(layout.doc_offsets.len(), 10);
        assert_eq!(*layout.doc_offsets.last().unwrap() as usize, total);
        // Empty documents 7 and 8 have empty ranges.
        assert_eq!(layout.doc_offsets[7], layout.doc_offsets[8]);
        assert_eq!(layout.doc_offsets[8], layout.doc_offsets[9]);

        // Verify every physical row appears once in its document's range with exact cell ID.
        let mut expected_cell = Vec::with_capacity(total);
        for (cell, &size) in sizes.iter().enumerate() {
            for _ in 0..size {
                expected_cell.push(cell as u32);
            }
        }
        let mut seen = vec![false; total];
        for slot in 0..9 {
            let start = layout.doc_offsets[slot] as usize;
            let end = layout.doc_offsets[slot + 1] as usize;
            for &r in &layout.refs[start..end] {
                let block = (r >> BLOCK_SHIFT) as usize;
                let lane = (r & LANE_MASK) as usize;
                let [base, cell] = layout.block_directory[block];
                let phys_row = base as usize + lane;
                assert!(!seen[phys_row]);
                seen[phys_row] = true;
                assert_eq!(pids[phys_row], slot);
                assert_eq!(expected_cell[phys_row], cell);
            }
        }
        assert!(seen.into_iter().all(|v| v));
        Ok(())
    }

    #[test]
    fn inv_norm_auto_range_and_zero_guard() {
        assert_eq!(safe_inv_norm(0.0), 1.0);
        assert_eq!(safe_inv_norm(1e-14), 1.0);
        assert!((safe_inv_norm(4.0) - 0.5).abs() < 1e-6);

        let (lo, step) = compute_inv_norm_scale(&[]);
        assert!((lo - 0.9).abs() < 1e-6);
        assert!((step - 0.2 / 255.0).abs() < 1e-6);

        let (lo, step) = compute_inv_norm_scale(&[0.5, 1.0, 2.0]);
        assert_eq!(lo, 0.5);
        assert!((step - 1.5 / 255.0).abs() < 1e-6);
        for v in [0.5f32, 1.0, 2.0] {
            let q = quantize_inv_norm(v, lo, step);
            let recon = dequantize_inv_norm(q, lo, step);
            assert!((recon - v).abs() <= step * 0.51);
        }

        // Constant norms have step == 0 and exact reconstruction.
        let (lo, step) = compute_inv_norm_scale(&[1.0, 1.0, 1.0]);
        assert_eq!(lo, 1.0);
        assert_eq!(step, 0.0);
        assert_eq!(
            dequantize_inv_norm(quantize_inv_norm(1.0, lo, step), lo, step),
            1.0
        );
    }
}
