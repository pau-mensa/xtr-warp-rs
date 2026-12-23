//! Select probes and the missing-similarity rank from sorted centroid scores.

use cuda_device::{kernel, thread};

#[kernel]
pub unsafe fn xtr_select_centroids(
    top_values: *const f32,
    top_indices: *const i64,
    sizes: *const i64,
    query_mask: *const u8,
    output_ids: *mut i32,
    output_scores: *mut f32,
    output_valid: *mut u8,
    output_mse: *mut f32,
    tokens: u32,
    bound: u32,
    nprobe: u32,
    t_prime: i64,
    threshold: f32,
) {
    let token = thread::index_1d().get();
    if token >= tokens as usize {
        return;
    }
    let start = token * bound as usize;
    let out = token * nprobe as usize;
    let active = unsafe { *query_mask.add(token) != 0 && *top_values.add(start) >= threshold };
    if !active {
        unsafe {
            *output_mse.add(token) = 0.0;
            for i in 0..nprobe as usize {
                *output_ids.add(out + i) = 0;
                *output_scores.add(out + i) = 0.0;
                *output_valid.add(out + i) = 0;
            }
        }
        return;
    }

    // Nonnegative global posting sizes make the inclusive prefix monotonic.
    // Stop at the first qualifying rank, or the final rank if bound is exhausted.
    let mut rank = 0usize;
    let mut cumulative = 0i64;
    unsafe {
        while rank + 1 < bound as usize {
            let centroid = *top_indices.add(start + rank) as usize;
            cumulative += *sizes.add(centroid);
            if cumulative >= t_prime {
                break;
            }
            rank += 1;
        }
        *output_mse.add(token) = *top_values.add(start + rank);
        for i in 0..nprobe as usize {
            *output_ids.add(out + i) = *top_indices.add(start + i) as i32;
            *output_scores.add(out + i) = *top_values.add(start + i);
            *output_valid.add(out + i) = 1;
        }
    }
}
