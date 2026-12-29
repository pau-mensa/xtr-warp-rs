//! Bounded, stable per-token centroid selection without a host top-k.

use crate::adaptive_selector::{RADIX, key_score, score_order, weighted_rank};
use cuda_device::{SharedArray, kernel, thread, warp};

const TILE: usize = 256;
const RANK_BLOCK: usize = 256;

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
        ((score_order(score) as i64) << 32) | (u32::MAX - centroid as u32) as i64
    } else {
        i64::MIN
    };

    // Bitonic network. Each lane keeps its own key. Only comparisons
    // spanning warps need shared memory and block-wide barriers.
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
        // Fixed shuffle distances let the compiler use immediate operands.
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

// Assign each key its rank in the union of two sorted runs. Only the leading
// keys can participate in another merge. Padding keys sort after all real IDs.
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

// The final sorted prefix retains IDs as part of the key. An unresolved
// MSE rank rescans the original score row, without building a full key matrix.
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
