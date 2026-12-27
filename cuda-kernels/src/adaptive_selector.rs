//! Deterministic centroid prefixes with an on-device weighted-rank fallback.

use cuda_device::thread;

const BLOCK_SIZE: usize = 128;

#[inline(always)]
pub(super) fn score_order(score: f32) -> i32 {
    if score.is_nan() {
        return i32::MAX;
    }
    let bits = if score == 0.0 {
        0
    } else {
        score.to_bits() as i32
    };
    if bits < 0 { bits ^ 0x7fff_ffff } else { bits }
}

#[inline(always)]
fn decode_score(order: i32) -> f32 {
    f32::from_bits(
        (if order < 0 {
            order ^ 0x7fff_ffff
        } else {
            order
        }) as u32,
    )
}

#[inline(always)]
pub(super) fn key_score(key: i64) -> f32 {
    decode_score((key >> 32) as i32)
}

// Find the score at the first rank reaching either limit. Radix selection of
// score bits avoids sorting the full row. Within a tied score group the MSE
// is identical for every ordering, so centroid ID bits are unnecessary here.
#[inline(always)]
pub(super) unsafe fn weighted_rank(
    scores: *const f32,
    sizes: *const i64,
    centroids: usize,
    mut ranks: u32,
    mut target: i64,
    shared_counts: *mut u32,
    shared_sizes: *mut i64,
) -> f32 {
    let tid = thread::threadIdx_x() as usize;
    let mut prefix = 0u32;
    let mut mask = 0u32;
    for bit in (0..32).rev() {
        let test = 1u32 << bit;
        mask |= test;
        let upper = prefix | test;
        let mut count = 0u32;
        let mut size = 0i64;
        let mut centroid = tid;
        while centroid < centroids {
            let order = score_order(unsafe { *scores.add(centroid) }) as u32 ^ 0x8000_0000;
            if order & mask == upper {
                count += 1;
                size += unsafe { *sizes.add(centroid) };
            }
            centroid += BLOCK_SIZE;
        }
        unsafe {
            *shared_counts.add(tid) = count;
            *shared_sizes.add(tid) = size;
        }
        thread::sync_threads();
        let mut stride = BLOCK_SIZE / 2;
        while stride > 0 {
            if tid < stride {
                unsafe {
                    *shared_counts.add(tid) += *shared_counts.add(tid + stride);
                    *shared_sizes.add(tid) += *shared_sizes.add(tid + stride);
                }
            }
            thread::sync_threads();
            stride /= 2;
        }
        let count = unsafe { *shared_counts };
        let size = unsafe { *shared_sizes };
        if count >= ranks || size >= target {
            prefix = upper;
        } else {
            ranks -= count;
            target -= size;
        }
        // Every lane must read the totals before the next iteration reuses them.
        thread::sync_threads();
    }
    decode_score((prefix ^ 0x8000_0000) as i32)
}
