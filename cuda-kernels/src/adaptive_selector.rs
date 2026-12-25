//! Deterministic centroid prefixes with an on-device weighted-rank fallback.

use cuda_device::{SharedArray, kernel, thread};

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

#[kernel]
pub unsafe fn xtr_centroid_rank_keys(
    scores: *const f32,
    keys: *mut i64,
    count: u64,
    centroids: u32,
) {
    let pos = thread::index_1d().get();
    if (pos as u64) < count {
        let centroid = (pos % centroids as usize) as u32;
        let score = unsafe { *scores.add(pos) };
        unsafe {
            *keys.add(pos) = ((score_order(score) as i64) << 32) | (u32::MAX - centroid) as i64;
        }
    }
}

// Find the score at the first rank reaching either limit. Radix selection of
// score bits avoids sorting the full row. Within a tied score group the MSE
// is identical for every ordering, so centroid ID bits are unnecessary here.
#[inline(always)]
pub(super) unsafe fn weighted_rank<const RAW_SCORES: bool>(
    scores: *const u8,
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
            let order = if RAW_SCORES {
                score_order(unsafe { *scores.cast::<f32>().add(centroid) })
            } else {
                (unsafe { *scores.cast::<i64>().add(centroid) } >> 32) as i32
            } as u32
                ^ 0x8000_0000;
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

#[kernel]
pub unsafe fn xtr_select_prefix(
    all_keys: *const i64,
    top_keys: *const i64,
    top_indices: *const i64,
    sizes: *const i64,
    query_mask: *const u8,
    output_ids: *mut i32,
    output_scores: *mut f32,
    output_valid: *mut u8,
    output_mse: *mut f32,
    centroids: u32,
    bound: u32,
    prefix_len: u32,
    nprobe: u32,
    t_prime: i64,
    threshold: f32,
) {
    static mut COUNTS: SharedArray<u32, BLOCK_SIZE> = SharedArray::UNINIT;
    static mut SIZES: SharedArray<i64, BLOCK_SIZE> = SharedArray::UNINIT;
    let shared_counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let shared_sizes = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SIZES) };
    let token = thread::blockIdx_x() as usize;
    let tid = thread::threadIdx_x() as usize;
    let start = token * prefix_len as usize;
    let out = token * nprobe as usize;
    let active =
        unsafe { *query_mask.add(token) != 0 && key_score(*top_keys.add(start)) >= threshold };
    let mut i = tid;
    while i < nprobe as usize {
        unsafe {
            *output_ids.add(out + i) = if active {
                *top_indices.add(start + i) as i32
            } else {
                0
            };
            *output_scores.add(out + i) = if active {
                key_score(*top_keys.add(start + i))
            } else {
                0.0
            };
            *output_valid.add(out + i) = u8::from(active);
        }
        i += BLOCK_SIZE;
    }
    if !active {
        if tid == 0 {
            unsafe { *output_mse.add(token) = 0.0 };
        }
        return;
    }

    if tid == 0 {
        let mut cumulative = 0i64;
        let mut rank = 0u32;
        while rank < prefix_len {
            let centroid = unsafe { *top_indices.add(start + rank as usize) } as usize;
            cumulative += unsafe { *sizes.add(centroid) };
            if cumulative >= t_prime || rank + 1 == bound {
                break;
            }
            rank += 1;
        }
        unsafe { *shared_counts = rank };
    }
    thread::sync_threads();
    let rank = unsafe { *shared_counts };
    if rank < prefix_len {
        if tid == 0 {
            unsafe { *output_mse.add(token) = key_score(*top_keys.add(start + rank as usize)) };
        }
        return;
    }

    // Only unresolved token blocks execute the fallback; no host retry count
    // or dynamic allocation is required. All lanes select the same radix path.
    thread::sync_threads();
    let mse = unsafe {
        weighted_rank::<false>(
            all_keys.add(token * centroids as usize).cast(),
            sizes,
            centroids as usize,
            bound,
            t_prime,
            shared_counts,
            shared_sizes,
        )
    };
    if tid == 0 {
        unsafe { *output_mse.add(token) = mse };
    }
}
