//! Bounded, stable per-token centroid selection without a host top-k.

use crate::adaptive_selector::{RADIX, key_score, score_order, weighted_rank};
use cuda_device::atomic::{AtomicOrdering, BlockAtomicU32};
use cuda_device::{SharedArray, kernel, thread, warp};

const TILE: usize = 256;
const RANK_BLOCK: usize = 256;
pub(crate) const TOPK_BUF: usize = 512;

#[inline(always)]
fn compare(key: i64, other: i64, lane: usize, width: usize, stride: usize) -> i64 {
    if (lane & width == 0) == (lane & stride == 0) {
        key.max(other)
    } else {
        key.min(other)
    }
}

#[inline(always)]
fn warp_step(key: i64, lane: usize, width: usize, stride: usize) -> i64 {
    let hi = warp::shuffle_xor((key >> 32) as u32, stride as u32);
    let lo = warp::shuffle_xor(key as u32, stride as u32);
    compare(key, ((hi as i64) << 32) | lo as i64, lane, width, stride)
}

#[inline(always)]
pub(crate) fn pack_score_key(score: f32, id: u32) -> i64 {
    ((score_order(score) as i64) << 32) | (u32::MAX - id) as i64
}

/// In-place descending bitonic sort of 256 `i64` keys in shared memory using 256 threads.
#[inline(always)]
pub(crate) unsafe fn bitonic_sort_256(shared: *mut i64, lane: usize) {
    let mut key = unsafe { *shared.add(lane) };
    let mut width = 2;
    while width <= TILE {
        let mut stride = width / 2;
        while stride >= 32 {
            unsafe { *shared.add(lane) = key };
            thread::sync_threads();
            let partner = unsafe { *shared.add(lane ^ stride) };
            thread::sync_threads();
            key = compare(key, partner, lane, width, stride);
            stride /= 2;
        }
        if width >= 32 {
            key = warp_step(key, lane, width, 16);
        }
        if width >= 16 {
            key = warp_step(key, lane, width, 8);
        }
        if width >= 8 {
            key = warp_step(key, lane, width, 4);
        }
        if width >= 4 {
            key = warp_step(key, lane, width, 2);
        }
        key = warp_step(key, lane, width, 1);
        width *= 2;
    }
    unsafe { *shared.add(lane) = key };
    thread::sync_threads();
}

/// In-place descending bitonic sort of 512 `i64` keys in shared memory using 256 threads.
#[inline(always)]
pub(crate) unsafe fn bitonic_sort_512(shared: *mut i64, lane: usize) {
    let mut width = 2usize;
    while width <= TOPK_BUF {
        let mut stride = width / 2;
        while stride >= 1 {
            let group = lane / stride;
            let offset = lane - group * stride;
            let lo = group * (2 * stride) + offset;
            let hi = lo + stride;
            let a = unsafe { *shared.add(lo) };
            let b = unsafe { *shared.add(hi) };
            let (first, second) = if (lo & width) == 0 {
                (a.max(b), a.min(b))
            } else {
                (a.min(b), a.max(b))
            };
            unsafe {
                *shared.add(lo) = first;
                *shared.add(hi) = second;
            }
            thread::sync_threads();
            stride /= 2;
        }
        width *= 2;
    }
}

/// Exact descending top-`keep` (`keep <= 256`) over `scores[0..count]` using 256 threads.
/// When `FINITE_ONLY` is true, non-finite scores are treated as absent (`i64::MIN`).
/// Output: sorted keys in `buf[0..keep]` (padded with `i64::MIN` if fewer than `keep`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn block_topk_scores<const FINITE_ONLY: bool>(
    scores: *const f32,
    count: usize,
    base_id: u32,
    keep: usize,
    buf: *mut i64,
    counts: *mut u32,
    sample: *mut u32,
    state: *mut u32,
) {
    let lane = thread::threadIdx_x() as usize;
    if count == 0 || keep == 0 {
        if lane < keep {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        thread::sync_threads();
        return;
    }

    if count <= TILE {
        let key = if lane < count {
            let s = unsafe { *scores.add(lane) };
            if FINITE_ONLY && !s.is_finite() {
                i64::MIN
            } else {
                pack_score_key(s, base_id + lane as u32)
            }
        } else {
            i64::MIN
        };
        unsafe { *buf.add(lane) = key };
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        return;
    }

    // Pass 1: per-thread top-1 (keep <= 128) or top-2 (128 < keep <= 256) lower bound.
    let lb_key = if keep <= 128 {
        let mut best = i64::MIN;
        let mut idx = lane;
        while idx < count {
            let s = unsafe { *scores.add(idx) };
            if !FINITE_ONLY || s.is_finite() {
                let k = pack_score_key(s, base_id + idx as u32);
                if k > best {
                    best = k;
                }
            }
            idx += TILE;
        }
        unsafe { *buf.add(lane) = best };
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        let lb = unsafe { *buf.add(keep - 1) };
        thread::sync_threads();
        lb
    } else {
        let mut best1 = i64::MIN;
        let mut best2 = i64::MIN;
        let mut idx = lane;
        while idx < count {
            let s = unsafe { *scores.add(idx) };
            if !FINITE_ONLY || s.is_finite() {
                let k = pack_score_key(s, base_id + idx as u32);
                if k > best1 {
                    best2 = best1;
                    best1 = k;
                } else if k > best2 {
                    best2 = k;
                }
            }
            idx += TILE;
        }
        unsafe {
            *buf.add(lane) = best1;
            *buf.add(lane + TILE) = best2;
        }
        thread::sync_threads();
        unsafe { bitonic_sort_512(buf, lane) };
        let lb = unsafe { *buf.add(keep - 1) };
        thread::sync_threads();
        lb
    };

    // Pass 2: collect all valid keys >= lb_key into buf[0..512].
    if lane == 0 {
        unsafe { *state = 0 };
    }
    thread::sync_threads();

    let mut idx = lane;
    while idx < count {
        let s = unsafe { *scores.add(idx) };
        if !FINITE_ONLY || s.is_finite() {
            let k = pack_score_key(s, base_id + idx as u32);
            if k >= lb_key && k != i64::MIN {
                let pos = unsafe {
                    BlockAtomicU32::from_ptr(state).fetch_add(1, AtomicOrdering::Relaxed)
                } as usize;
                if pos < TOPK_BUF {
                    unsafe { *buf.add(pos) = k };
                }
            }
        }
        idx += TILE;
    }
    thread::sync_threads();

    let pushed = unsafe { *state } as usize;
    if pushed <= TILE {
        if lane >= pushed {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        return;
    }
    if pushed <= TOPK_BUF {
        if lane >= pushed {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        if lane + TILE >= pushed {
            unsafe { *buf.add(lane + TILE) = i64::MIN };
        }
        thread::sync_threads();
        unsafe { bitonic_sort_512(buf, lane) };
        return;
    }

    // Rare adversarial fallback (>512 keys >= lb_key): exact 8-bit MSB radix select.
    let mut ranks = keep as u32;
    let mut prefix = 0u32;
    let mut mask = 0u32;
    let mut shift = 24u32;
    loop {
        unsafe { *counts.add(lane) = 0 };
        thread::sync_threads();

        let mut i = lane;
        while i < count {
            let s = unsafe { *scores.add(i) };
            if !FINITE_ONLY || s.is_finite() {
                let order = score_order(s) as u32 ^ 0x8000_0000;
                if mask == 0 || (order & mask) == prefix {
                    let digit = ((order >> shift) & 0xff) as usize;
                    let prev = unsafe {
                        BlockAtomicU32::from_ptr(counts.add(digit))
                            .fetch_add(1, AtomicOrdering::Relaxed)
                    };
                    if shift > 0 && prev == 0 {
                        unsafe { *sample.add(digit) = order };
                    }
                }
            }
            i += TILE;
        }
        thread::sync_threads();

        if lane == 0 {
            let mut chosen = 0u32;
            let mut done = 0u32;
            let mut rem = ranks;
            let mut d = RADIX;
            while d > 0 {
                d -= 1;
                let c = unsafe { *counts.add(d) };
                if c == 0 {
                    continue;
                }
                if c >= rem {
                    if shift > 0 && c == 1 {
                        chosen = unsafe { *sample.add(d) };
                        done = 1;
                    } else {
                        chosen = (prefix & !(0xffu32 << shift)) | ((d as u32) << shift);
                    }
                    break;
                }
                rem -= c;
            }
            unsafe {
                *state = chosen;
                *state.add(1) = done;
                *state.add(2) = rem;
            }
        }
        thread::sync_threads();

        prefix = unsafe { *state };
        ranks = unsafe { *state.add(2) };
        if shift == 0 || unsafe { *state.add(1) } != 0 {
            break;
        }
        mask |= 0xffu32 << shift;
        shift = shift.saturating_sub(8);
    }

    let pivot_order = prefix;
    if lane == 0 {
        unsafe {
            *state = 0;
            *state.add(1) = 0;
        }
    }
    thread::sync_threads();

    // Collect strictly greater scores (guaranteed n_gt < keep <= 256).
    let mut i = lane;
    while i < count {
        let s = unsafe { *scores.add(i) };
        if !FINITE_ONLY || s.is_finite() {
            let order = score_order(s) as u32 ^ 0x8000_0000;
            if order > pivot_order {
                let pos = unsafe {
                    BlockAtomicU32::from_ptr(state).fetch_add(1, AtomicOrdering::Relaxed)
                } as usize;
                if pos < keep {
                    unsafe { *buf.add(pos) = pack_score_key(s, base_id + i as u32) };
                }
            }
        }
        i += TILE;
    }
    thread::sync_threads();

    let n_gt = (unsafe { *state } as usize).min(keep);
    let need = keep - n_gt;
    let mut base = 0usize;
    while base < count {
        let got = unsafe { *state.add(1) } as usize;
        if got >= need {
            break;
        }
        thread::sync_threads();
        if lane == 0 {
            unsafe { *state = 0 };
        }
        thread::sync_threads();
        let pos = base + lane;
        let is_eq = if pos < count {
            let s = unsafe { *scores.add(pos) };
            (!FINITE_ONLY || s.is_finite())
                && (score_order(s) as u32 ^ 0x8000_0000) == pivot_order
        } else {
            false
        };
        unsafe { *counts.add(lane) = u32::from(is_eq) };
        if is_eq {
            unsafe { BlockAtomicU32::from_ptr(state).fetch_add(1, AtomicOrdering::Relaxed) };
        }
        thread::sync_threads();
        if unsafe { *state } != 0 && lane == 0 {
            let mut cur = unsafe { *state.add(1) } as usize;
            for t in 0..TILE {
                if cur == need {
                    break;
                }
                if unsafe { *counts.add(t) } != 0 {
                    let s = unsafe { *scores.add(base + t) };
                    unsafe {
                        *buf.add(n_gt + cur) = pack_score_key(s, base_id + (base + t) as u32);
                    }
                    cur += 1;
                }
            }
            unsafe { *state.add(1) = cur as u32 };
        }
        thread::sync_threads();
        base += TILE;
    }

    let total = n_gt + (unsafe { *state.add(1) } as usize);
    if lane >= total {
        unsafe { *buf.add(lane) = i64::MIN };
    }
    thread::sync_threads();
    unsafe { bitonic_sort_256(buf, lane) };
}

/// Exact descending top-`keep` (`keep <= 256`) over pre-packed unique `i64` keys
/// (ignoring `i64::MIN` padding entries).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn block_topk_keys(
    keys: *const i64,
    count: usize,
    keep: usize,
    buf: *mut i64,
    counts: *mut u32,
    sample: *mut u32,
    state: *mut u32,
) {
    let lane = thread::threadIdx_x() as usize;
    if count == 0 || keep == 0 {
        if lane < keep {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        thread::sync_threads();
        return;
    }
    if count <= TILE {
        let key = if lane < count {
            unsafe { *keys.add(lane) }
        } else {
            i64::MIN
        };
        unsafe { *buf.add(lane) = key };
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        return;
    }

    let lb_key = if keep <= 128 {
        let mut best = i64::MIN;
        let mut idx = lane;
        while idx < count {
            let k = unsafe { *keys.add(idx) };
            if k > best {
                best = k;
            }
            idx += TILE;
        }
        unsafe { *buf.add(lane) = best };
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        let lb = unsafe { *buf.add(keep - 1) };
        thread::sync_threads();
        lb
    } else {
        let mut best1 = i64::MIN;
        let mut best2 = i64::MIN;
        let mut idx = lane;
        while idx < count {
            let k = unsafe { *keys.add(idx) };
            if k > best1 {
                best2 = best1;
                best1 = k;
            } else if k > best2 {
                best2 = k;
            }
            idx += TILE;
        }
        unsafe {
            *buf.add(lane) = best1;
            *buf.add(lane + TILE) = best2;
        }
        thread::sync_threads();
        unsafe { bitonic_sort_512(buf, lane) };
        let lb = unsafe { *buf.add(keep - 1) };
        thread::sync_threads();
        lb
    };

    if lane == 0 {
        unsafe { *state = 0 };
    }
    thread::sync_threads();

    let mut idx = lane;
    while idx < count {
        let k = unsafe { *keys.add(idx) };
        if k != i64::MIN && k >= lb_key {
            let pos = unsafe {
                BlockAtomicU32::from_ptr(state).fetch_add(1, AtomicOrdering::Relaxed)
            } as usize;
            if pos < TOPK_BUF {
                unsafe { *buf.add(pos) = k };
            }
        }
        idx += TILE;
    }
    thread::sync_threads();

    let pushed = unsafe { *state } as usize;
    if pushed <= TILE {
        if lane >= pushed {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        return;
    }
    if pushed <= TOPK_BUF {
        if lane >= pushed {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        if lane + TILE >= pushed {
            unsafe { *buf.add(lane + TILE) = i64::MIN };
        }
        thread::sync_threads();
        unsafe { bitonic_sort_512(buf, lane) };
        return;
    }

    // Rare adversarial fallback on unique i64 keys: 32-bit MSB radix on hi, then lo.
    let mut ranks = keep as u32;
    let mut hi_prefix = 0u32;
    let mut mask = 0u32;
    let mut shift = 24u32;
    loop {
        unsafe { *counts.add(lane) = 0 };
        thread::sync_threads();
        let mut i = lane;
        while i < count {
            let k = unsafe { *keys.add(i) };
            if k != i64::MIN {
                let hi = ((k >> 32) as u32) ^ 0x8000_0000;
                if mask == 0 || (hi & mask) == hi_prefix {
                    let digit = ((hi >> shift) & 0xff) as usize;
                    let prev = unsafe {
                        BlockAtomicU32::from_ptr(counts.add(digit))
                            .fetch_add(1, AtomicOrdering::Relaxed)
                    };
                    if shift > 0 && prev == 0 {
                        unsafe { *sample.add(digit) = hi };
                    }
                }
            }
            i += TILE;
        }
        thread::sync_threads();
        if lane == 0 {
            let mut chosen = 0u32;
            let mut done = 0u32;
            let mut rem = ranks;
            let mut d = RADIX;
            while d > 0 {
                d -= 1;
                let c = unsafe { *counts.add(d) };
                if c == 0 {
                    continue;
                }
                if c >= rem {
                    if shift > 0 && c == 1 {
                        chosen = unsafe { *sample.add(d) };
                        done = 1;
                    } else {
                        chosen = (hi_prefix & !(0xffu32 << shift)) | ((d as u32) << shift);
                    }
                    break;
                }
                rem -= c;
            }
            unsafe {
                *state = chosen;
                *state.add(1) = done;
                *state.add(2) = rem;
            }
        }
        thread::sync_threads();
        hi_prefix = unsafe { *state };
        ranks = unsafe { *state.add(2) };
        if shift == 0 || unsafe { *state.add(1) } != 0 {
            break;
        }
        mask |= 0xffu32 << shift;
        shift = shift.saturating_sub(8);
    }

    let pivot_hi = hi_prefix;
    if lane == 0 {
        unsafe { *state = 0 };
    }
    thread::sync_threads();
    let mut i = lane;
    while i < count {
        let k = unsafe { *keys.add(i) };
        if k != i64::MIN {
            let hi = ((k >> 32) as u32) ^ 0x8000_0000;
            if hi > pivot_hi {
                let pos = unsafe {
                    BlockAtomicU32::from_ptr(state).fetch_add(1, AtomicOrdering::Relaxed)
                } as usize;
                if pos < keep {
                    unsafe { *buf.add(pos) = k };
                }
            }
        }
        i += TILE;
    }
    thread::sync_threads();
    let n_gt = (unsafe { *state } as usize).min(keep);
    let need = keep - n_gt;
    if need > 0 {
        // Radix on lower 32 bits among keys with hi == pivot_hi (unique !slot).
        let mut lo_ranks = need as u32;
        let mut lo_prefix = 0u32;
        let mut lo_mask = 0u32;
        let mut lo_shift = 24u32;
        loop {
            unsafe { *counts.add(lane) = 0 };
            thread::sync_threads();
            let mut i = lane;
            while i < count {
                let k = unsafe { *keys.add(i) };
                if k != i64::MIN && (((k >> 32) as u32) ^ 0x8000_0000) == pivot_hi {
                    let lo = k as u32;
                    if lo_mask == 0 || (lo & lo_mask) == lo_prefix {
                        let digit = ((lo >> lo_shift) & 0xff) as usize;
                        let prev = unsafe {
                            BlockAtomicU32::from_ptr(counts.add(digit))
                                .fetch_add(1, AtomicOrdering::Relaxed)
                        };
                        if lo_shift > 0 && prev == 0 {
                            unsafe { *sample.add(digit) = lo };
                        }
                    }
                }
                i += TILE;
            }
            thread::sync_threads();
            if lane == 0 {
                let mut chosen = 0u32;
                let mut done = 0u32;
                let mut rem = lo_ranks;
                let mut d = RADIX;
                while d > 0 {
                    d -= 1;
                    let c = unsafe { *counts.add(d) };
                    if c == 0 {
                        continue;
                    }
                    if c >= rem {
                        if lo_shift > 0 && c == 1 {
                            chosen = unsafe { *sample.add(d) };
                            done = 1;
                        } else {
                            chosen = (lo_prefix & !(0xffu32 << lo_shift)) | ((d as u32) << lo_shift);
                        }
                        break;
                    }
                    rem -= c;
                }
                unsafe {
                    *state = chosen;
                    *state.add(1) = done;
                    *state.add(2) = rem;
                }
            }
            thread::sync_threads();
            lo_prefix = unsafe { *state };
            lo_ranks = unsafe { *state.add(2) };
            if lo_shift == 0 || unsafe { *state.add(1) } != 0 {
                break;
            }
            lo_mask |= 0xffu32 << lo_shift;
            lo_shift = lo_shift.saturating_sub(8);
        }
        let pivot_lo = lo_prefix;
        if lane == 0 {
            unsafe { *state = n_gt as u32 };
        }
        thread::sync_threads();
        let mut i = lane;
        while i < count {
            let k = unsafe { *keys.add(i) };
            if k != i64::MIN
                && (((k >> 32) as u32) ^ 0x8000_0000) == pivot_hi
                && (k as u32) >= pivot_lo
            {
                let pos = unsafe {
                    BlockAtomicU32::from_ptr(state).fetch_add(1, AtomicOrdering::Relaxed)
                } as usize;
                if pos < keep {
                    unsafe { *buf.add(pos) = k };
                }
            }
            i += TILE;
        }
        thread::sync_threads();
    }
    let total = if need > 0 {
        (unsafe { *state } as usize).min(keep)
    } else {
        n_gt
    };
    if lane >= total {
        unsafe { *buf.add(lane) = i64::MIN };
    }
    thread::sync_threads();
    unsafe { bitonic_sort_256(buf, lane) };
}

/// Fused single-launch per-token centroid top-`prefix` (`prefix <= 256`) + MSE selection.
/// Eliminates intermediate key scratch, tile sorting, and multi-pass prefix merging,
/// and skips zero-padded inactive tokens before reading `all_scores`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn xtr_select_centroids_fused(
    all_scores: *const f32,
    sizes: *const i64,
    query_mask: *const u8,
    output_ids: *mut i32,
    output_scores: *mut f32,
    output_valid: *mut u8,
    output_mse: *mut f32,
    centroids: u32,
    bound: u32,
    prefix: u32,
    nprobe: u32,
    t_prime: i64,
    threshold: f32,
    token_nprobes: *const u32,
    probe_offsets: *const u32,
    probe_offset_base: u32,
) {
    static mut BUF: SharedArray<i64, TOPK_BUF> = SharedArray::UNINIT;
    static mut COUNTS: SharedArray<u32, RADIX> = SharedArray::UNINIT;
    static mut SIZES: SharedArray<u64, RADIX> = SharedArray::UNINIT;
    static mut SAMPLE: SharedArray<u32, RADIX> = SharedArray::UNINIT;
    static mut STATE: SharedArray<u32, 4> = SharedArray::UNINIT;

    let buf = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BUF) };
    let counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let weights = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SIZES) };
    let sample = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SAMPLE) };
    let state = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STATE) };

    let token = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let adaptive = !token_nprobes.is_null();
    let tok_probe = if adaptive {
        unsafe { *token_nprobes.add(token) as usize }
    } else {
        nprobe as usize
    };
    let out_base = if adaptive {
        (unsafe { *probe_offsets.add(token) } - probe_offset_base) as usize
    } else {
        token * nprobe as usize
    };

    // Early exit for padded or zero-probe query tokens without touching dense scores.
    let token_enabled = (!adaptive || tok_probe > 0) && unsafe { *query_mask.add(token) != 0 };
    if !token_enabled {
        let mut i = lane;
        while i < tok_probe {
            let pos = out_base + i;
            unsafe {
                *output_ids.add(pos) = 0;
                *output_scores.add(pos) = 0.0;
                *output_valid.add(pos) = 0;
            }
            i += RANK_BLOCK;
        }
        if lane == 0 {
            unsafe { *output_mse.add(token) = 0.0 };
        }
        return;
    }

    let row_scores = unsafe { all_scores.add(token * centroids as usize) };
    unsafe {
        block_topk_scores::<false>(
            row_scores,
            centroids as usize,
            0,
            prefix as usize,
            buf,
            counts,
            sample,
            state,
        );
    }

    let active = key_score(unsafe { *buf }) >= threshold;
    let mut i = lane;
    while i < tok_probe {
        let pos = out_base + i;
        unsafe {
            if active {
                let key = *buf.add(i);
                *output_ids.add(pos) = (u32::MAX - key as u32) as i32;
                *output_scores.add(pos) = key_score(key);
                *output_valid.add(pos) = 1;
            } else {
                *output_ids.add(pos) = 0;
                *output_scores.add(pos) = 0.0;
                *output_valid.add(pos) = 0;
            }
        }
        i += RANK_BLOCK;
    }
    if !active {
        if lane == 0 {
            unsafe { *output_mse.add(token) = 0.0 };
        }
        return;
    }

    if lane == 0 {
        let mut cumulative = 0;
        let mut rank = 0;
        while rank < prefix {
            let id = (u32::MAX - unsafe { *buf.add(rank as usize) } as u32) as usize;
            cumulative += unsafe { *sizes.add(id) };
            if cumulative >= t_prime || rank + 1 == bound {
                break;
            }
            rank += 1;
        }
        unsafe { *state = rank };
    }
    thread::sync_threads();
    let rank = unsafe { *state };
    if rank < prefix {
        if lane == 0 {
            unsafe { *output_mse.add(token) = key_score(*buf.add(rank as usize)) };
        }
    } else {
        let ceiling_order =
            ((unsafe { *buf.add((prefix - 1) as usize) } >> 32) as u32) ^ 0x8000_0000;
        thread::sync_threads();
        let mse = unsafe {
            weighted_rank(
                row_scores,
                sizes,
                centroids as usize,
                bound,
                t_prime,
                ceiling_order,
                counts,
                weights,
                sample,
                state,
            )
        };
        if lane == 0 {
            unsafe { *output_mse.add(token) = mse };
        }
    }
}

#[kernel]
pub unsafe fn xtr_sort_centroid_tiles(
    scores: *const f32,
    output: *mut i64,
    centroids: u32,
    tiles_per_token: u32,
    keep: u32,
) {
    static mut KEYS: SharedArray<i64, TILE> = SharedArray::UNINIT;
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    let block = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let token = block / tiles_per_token as usize;
    let centroid = (block % tiles_per_token as usize) * TILE + lane;
    let mut key = if centroid < centroids as usize {
        let score = unsafe { *scores.add(token * centroids as usize + centroid) };
        pack_score_key(score, centroid as u32)
    } else {
        i64::MIN
    };

    let mut width = 2;
    while width <= TILE {
        let mut stride = width / 2;
        while stride >= 32 {
            unsafe { *shared.add(lane) = key };
            thread::sync_threads();
            let partner = unsafe { *shared.add(lane ^ stride) };
            thread::sync_threads();
            key = compare(key, partner, lane, width, stride);
            stride /= 2;
        }
        if width >= 32 {
            key = warp_step(key, lane, width, 16);
        }
        if width >= 16 {
            key = warp_step(key, lane, width, 8);
        }
        if width >= 8 {
            key = warp_step(key, lane, width, 4);
        }
        if width >= 4 {
            key = warp_step(key, lane, width, 2);
        }
        key = warp_step(key, lane, width, 1);
        width *= 2;
    }
    if lane < keep as usize {
        unsafe { *output.add(block * keep as usize + lane) = key };
    }
}

#[kernel]
pub unsafe fn xtr_merge_centroid_prefixes(
    input: *const i64,
    output: *mut i64,
    count: u64,
    runs: u32,
    width: u32,
    keep: u32,
) {
    let pos = thread::index_1d().get();
    if pos as u64 >= count {
        return;
    }
    let width = width as usize;
    let runs = runs as usize;
    let group = pos / width;
    let token = group / runs;
    let run = group % runs;
    let rank = pos % width;
    let other = run ^ 1;
    let key = unsafe { *input.add(pos) };
    let mut lower = 0;
    if other < runs {
        let mut upper = width;
        let partner = unsafe { input.add((token * runs + other) * width) };
        while lower < upper {
            let middle = lower + (upper - lower) / 2;
            let value = unsafe { *partner.add(middle) };
            if value > key || (value == key && run & 1 == 1) {
                lower = middle + 1;
            } else {
                upper = middle;
            }
        }
    }
    let next_runs = (runs + 1) / 2;
    let next = (token * next_runs + run / 2) * keep as usize;
    if rank + lower < keep as usize {
        unsafe { *output.add(next + rank + lower) = key };
    }
    if other >= runs && width + rank < keep as usize {
        unsafe { *output.add(next + width + rank) = i64::MIN };
    }
}

#[kernel]
pub unsafe fn xtr_finish_native_selection(
    all_scores: *const f32,
    top_keys: *const i64,
    sizes: *const i64,
    query_mask: *const u8,
    output_ids: *mut i32,
    output_scores: *mut f32,
    output_valid: *mut u8,
    output_mse: *mut f32,
    centroids: u32,
    bound: u32,
    prefix: u32,
    nprobe: u32,
    t_prime: i64,
    threshold: f32,
    token_nprobes: *const u32,
    probe_offsets: *const u32,
    probe_offset_base: u32,
) {
    static mut COUNTS: SharedArray<u32, RADIX> = SharedArray::UNINIT;
    static mut SIZES: SharedArray<u64, RADIX> = SharedArray::UNINIT;
    static mut SAMPLE: SharedArray<u32, RADIX> = SharedArray::UNINIT;
    static mut STATE: SharedArray<u32, 2> = SharedArray::UNINIT;
    let counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let weights = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SIZES) };
    let sample = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SAMPLE) };
    let state = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STATE) };
    let token = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let keys = unsafe { top_keys.add(token * prefix as usize) };
    let adaptive = !token_nprobes.is_null();
    let tok_probe = if adaptive {
        unsafe { *token_nprobes.add(token) as usize }
    } else {
        nprobe as usize
    };
    let active = (!adaptive || tok_probe > 0)
        && unsafe { *query_mask.add(token) != 0 && key_score(*keys) >= threshold };
    let out_base = if adaptive {
        (unsafe { *probe_offsets.add(token) } - probe_offset_base) as usize
    } else {
        token * nprobe as usize
    };
    let mut i = lane;
    while i < tok_probe {
        let pos = out_base + i;
        unsafe {
            if active {
                let key = *keys.add(i);
                *output_ids.add(pos) = (u32::MAX - key as u32) as i32;
                *output_scores.add(pos) = key_score(key);
                *output_valid.add(pos) = 1;
            } else {
                *output_ids.add(pos) = 0;
                *output_scores.add(pos) = 0.0;
                *output_valid.add(pos) = 0;
            }
        }
        i += RANK_BLOCK;
    }
    if !active {
        if lane == 0 {
            unsafe { *output_mse.add(token) = 0.0 };
        }
        return;
    }

    if lane == 0 {
        let mut cumulative = 0;
        let mut rank = 0;
        while rank < prefix {
            let id = (u32::MAX - unsafe { *keys.add(rank as usize) } as u32) as usize;
            cumulative += unsafe { *sizes.add(id) };
            if cumulative >= t_prime || rank + 1 == bound {
                break;
            }
            rank += 1;
        }
        unsafe { *counts = rank };
    }
    thread::sync_threads();
    let rank = unsafe { *counts };
    if rank < prefix {
        if lane == 0 {
            unsafe { *output_mse.add(token) = key_score(*keys.add(rank as usize)) };
        }
    } else {
        thread::sync_threads();
        let ceiling_order =
            ((unsafe { *keys.add((prefix - 1) as usize) } >> 32) as u32) ^ 0x8000_0000;
        let mse = unsafe {
            weighted_rank(
                all_scores.add(token * centroids as usize),
                sizes,
                centroids as usize,
                bound,
                t_prime,
                ceiling_order,
                counts,
                weights,
                sample,
                state,
            )
        };
        if lane == 0 {
            unsafe { *output_mse.add(token) = mse };
        }
    }
}
