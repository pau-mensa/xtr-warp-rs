//! Subtract, quantize and pack the residual from each assigned FP16 row.

use crate::{reverse_2bit, reverse_4bit};
use cuda_device::{float::sqrt_rn_f32, kernel, thread, warp};

const WARP: usize = 32;

#[inline(always)]
unsafe fn bucket<const NBITS: u8>(value: f32, cutoffs: *const f32) -> u8 {
    let mut lower = 0usize;
    let mut upper = (1 << NBITS) - 1;
    while lower < upper {
        let middle = (lower + upper) / 2;
        if value <= unsafe { *cutoffs.add(middle) } {
            upper = middle;
        } else {
            lower = middle + 1;
        }
    }
    lower as u8
}

// A warp owns a row, with each lane responsible for strided packed bytes.
// Keep reduction optional for callers that only need the posting payload.
#[inline(always)]
unsafe fn encode<const NBITS: u8>(
    embeddings: *const u16,
    centroids: *const u16,
    assignments: *const i64,
    cutoffs: *const f32,
    packed: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * (thread::blockDim_x() as usize / WARP) + tid / WARP;
    if row >= rows as usize {
        return;
    }
    let code = unsafe { *assignments.add(row) } as u64;
    if code >= centroid_count as u64 {
        return;
    }
    let lane = tid % WARP;
    let dim = dim as usize;
    let per_byte = 8 / NBITS as usize;
    let packed_dim = dim / per_byte;
    let embedding = unsafe { embeddings.add(row * dim) };
    let centroid = unsafe { centroids.add(code as usize * dim) };
    let output = unsafe { packed.add(row * packed_dim) };
    let with_norms = !norms.is_null();
    let mut sum = 0.0;
    let mut byte_index = lane;
    while byte_index < packed_dim {
        let start = byte_index * per_byte;
        let mut byte = 0u8;
        for offset in 0..per_byte {
            let input = unsafe { f16::from_bits(*embedding.add(start + offset)) };
            let center = unsafe { f16::from_bits(*centroid.add(start + offset)) };
            let residual = (input - center) as f32;
            let code = unsafe { bucket::<NBITS>(residual, cutoffs) };
            let reversed = if NBITS == 1 {
                code
            } else if NBITS == 2 {
                reverse_2bit(code)
            } else {
                reverse_4bit(code)
            };
            byte = (byte << NBITS) | reversed;
            if with_norms {
                sum += residual * residual;
            }
        }
        unsafe { *output.add(byte_index) = byte };
        byte_index += WARP;
    }
    if with_norms {
        sum += warp::shuffle_down_f32(sum, 16);
        sum += warp::shuffle_down_f32(sum, 8);
        sum += warp::shuffle_down_f32(sum, 4);
        sum += warp::shuffle_down_f32(sum, 2);
        sum += warp::shuffle_down_f32(sum, 1);
        if lane == 0 {
            unsafe { *norms.add(row) = sqrt_rn_f32(sum) };
        }
    }
}

#[kernel]
pub unsafe fn xtr_encode_assigned_1bit(
    embeddings: *const u16,
    centroids: *const u16,
    assignments: *const i64,
    cutoffs: *const f32,
    packed: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
) {
    unsafe {
        encode::<1>(
            embeddings,
            centroids,
            assignments,
            cutoffs,
            packed,
            norms,
            rows,
            dim,
            centroid_count,
        )
    }
}

#[kernel]
pub unsafe fn xtr_encode_assigned_2bit(
    embeddings: *const u16,
    centroids: *const u16,
    assignments: *const i64,
    cutoffs: *const f32,
    packed: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
) {
    unsafe {
        encode::<2>(
            embeddings,
            centroids,
            assignments,
            cutoffs,
            packed,
            norms,
            rows,
            dim,
            centroid_count,
        )
    }
}

#[kernel]
pub unsafe fn xtr_encode_assigned_4bit(
    embeddings: *const u16,
    centroids: *const u16,
    assignments: *const i64,
    cutoffs: *const f32,
    packed: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
) {
    unsafe {
        encode::<4>(
            embeddings,
            centroids,
            assignments,
            cutoffs,
            packed,
            norms,
            rows,
            dim,
            centroid_count,
        )
    }
}
