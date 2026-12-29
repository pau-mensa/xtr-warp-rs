//! Deterministic centroid prefixes with an on-device weighted-rank fallback.

use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32, BlockAtomicU64};
use cuda_device::thread;

const BLOCK_SIZE: usize = 256;
pub(super) const RADIX: usize = 256;
const RADIX_MASK: u32 = (RADIX as u32) - 1;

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

// Find the score at the first rank reaching either limit.
// Stage 0 probes a narrow top-score window anchored at `ceiling_order` (the
// 128th sorted prefix score):
//   - Attempt 0: 18-bit (`order >> 14`, 32 bins = ~8 bf16 ULPs), skipping >90%
//     of centroids (zero `sizes` loads, zero atomics) while catching >92% of
//     fallback tokens in 1 pass + 1 sparse pass (`shift = 6`).
//   - Attempt 1 (rare tail blocks only): 16-bit (`order >> 16`, 64 bins = 63
//     bf16 ULPs), catching remaining real-world misses without triggering a
//     contention-heavy full Pass 0.
// Any token whose target lies outside both windows (e.g. arbitrary-range inputs
// or `t_prime` near total corpus size) falls through to exact 4-pass 8-bit MSB
// radix selection over all 32 bits. Within a tied score group the MSE is
// identical for every ordering, so centroid ID bits are unnecessary here.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn weighted_rank(
    scores: *const f32,
    sizes: *const i64,
    centroids: usize,
    bound: u32,
    t_prime: i64,
    ceiling_order: u32,
    shared_counts: *mut u32,
    shared_sizes: *mut u64,
    shared_sample: *mut u32,
    shared_state: *mut u32,
) -> f32 {
    let tid = thread::threadIdx_x() as usize;

    let mut ranks = bound;
    let mut target = t_prime;
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut shift = 24u32;

    // --- Stage 0: two-tier anchored top-score window ---
    for attempt in 0..2u32 {
        let (w_shift, w_len): (u32, usize) = if attempt == 0 { (14, 32) } else { (16, 64) };
        let hi_ceil = ceiling_order >> w_shift;

        if tid < w_len {
            unsafe {
                *shared_counts.add(tid) = 0;
                *shared_sizes.add(tid) = 0;
            }
        }
        thread::sync_threads();

        let mut centroid = tid;
        while centroid < centroids {
            let order = score_order(unsafe { *scores.add(centroid) }) as u32 ^ 0x8000_0000;
            let hi = order >> w_shift;
            let bin = if hi > hi_ceil {
                0usize
            } else {
                let delta = hi_ceil - hi;
                if delta < (w_len as u32 - 1) {
                    (1 + delta) as usize
                } else {
                    w_len
                }
            };
            if bin < w_len {
                let size = unsafe { *sizes.add(centroid) } as u64;
                unsafe {
                    let prev = BlockAtomicU32::from_ptr(shared_counts.add(bin))
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    if size != 0 {
                        BlockAtomicU64::from_ptr(shared_sizes.add(bin))
                            .fetch_add(size, AtomicOrdering::Relaxed);
                    }
                    if prev == 0 {
                        *shared_sample.add(bin) = order;
                    }
                }
            }
            centroid += BLOCK_SIZE;
        }
        thread::sync_threads();

        if tid == 0 {
            let mut chosen = 0u32;
            // mode: 0 = window miss, 1 = window hit (continue radix), 2 = single-element done
            let mut mode = 0u32;
            let mut rem_ranks = bound;
            let mut rem_target = t_prime;
            let mut b = 0usize;
            while b < w_len {
                let c = unsafe { *shared_counts.add(b) };
                if c != 0 {
                    let s = unsafe { *shared_sizes.add(b) } as i64;
                    if c >= rem_ranks || s >= rem_target {
                        if b == 0 {
                            mode = 0;
                        } else if c == 1 {
                            chosen = unsafe { *shared_sample.add(b) };
                            mode = 2;
                        } else {
                            chosen = (hi_ceil - (b as u32 - 1)) << w_shift;
                            ranks = rem_ranks;
                            target = rem_target;
                            mode = 1;
                        }
                        break;
                    }
                    rem_ranks -= c;
                    rem_target -= s;
                }
                b += 1;
            }
            unsafe {
                *shared_state.add(0) = chosen;
                *shared_state.add(1) = mode;
            }
        }
        thread::sync_threads();

        let mode = unsafe { *shared_state.add(1) };
        if mode == 2 {
            let done_order = unsafe { *shared_state.add(0) };
            return decode_score((done_order ^ 0x8000_0000) as i32);
        }
        if mode == 1 {
            prefix = unsafe { *shared_state.add(0) };
            mask = !((1u32 << w_shift) - 1);
            shift = w_shift - 8;
            break;
        }
    }

    // --- Stage 1: exact 8-bit MSB radix over remaining bits ---
    loop {
        let mut bin = tid;
        while bin < RADIX {
            unsafe {
                *shared_counts.add(bin) = 0;
                *shared_sizes.add(bin) = 0;
            }
            bin += BLOCK_SIZE;
        }
        thread::sync_threads();

        let mut centroid = tid;
        while centroid < centroids {
            let order = score_order(unsafe { *scores.add(centroid) }) as u32 ^ 0x8000_0000;
            if mask == 0 || (order & mask == prefix) {
                let digit = ((order >> shift) & RADIX_MASK) as usize;
                let size = unsafe { *sizes.add(centroid) } as u64;
                unsafe {
                    let prev = BlockAtomicU32::from_ptr(shared_counts.add(digit))
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    if size != 0 {
                        BlockAtomicU64::from_ptr(shared_sizes.add(digit))
                            .fetch_add(size, AtomicOrdering::Relaxed);
                    }
                    if shift > 0 && prev == 0 {
                        *shared_sample.add(digit) = order;
                    }
                }
            }
            centroid += BLOCK_SIZE;
        }
        thread::sync_threads();

        if tid == 0 {
            let mut chosen = 0u32;
            let mut done = 0u32;
            let mut d = RADIX;
            while d > 0 {
                d -= 1;
                let c = unsafe { *shared_counts.add(d) };
                if c == 0 {
                    continue;
                }
                let s = unsafe { *shared_sizes.add(d) } as i64;
                if c >= ranks || s >= target {
                    if shift > 0 && c == 1 {
                        chosen = unsafe { *shared_sample.add(d) };
                        done = 1;
                    } else {
                        chosen = (prefix & !(RADIX_MASK << shift)) | ((d as u32) << shift);
                    }
                    break;
                }
                ranks -= c;
                target -= s;
            }
            unsafe {
                *shared_state.add(0) = chosen;
                *shared_state.add(1) = done;
            }
        }
        thread::sync_threads();

        prefix = unsafe { *shared_state.add(0) };
        if shift == 0 || unsafe { *shared_state.add(1) } != 0 {
            break;
        }
        mask |= RADIX_MASK << shift;
        shift = shift.saturating_sub(8);
    }
    decode_score((prefix ^ 0x8000_0000) as i32)
}
