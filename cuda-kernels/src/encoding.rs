//! Subtract, quantize and pack the residual from each assigned FP16 row.

use crate::{reverse_2bit, reverse_4bit};
use cuda_device::{float::sqrt_rn_f32, kernel, thread, warp};

const WARP: usize = 32;
const CAP_TAN_MIN_NORM: f32 = 1e-6;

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

#[inline(always)]
fn quantize_u8(value: f32, min: f32, step: f32) -> u8 {
    if step <= 0.0 || !value.is_finite() {
        return 0;
    }
    let scaled = (value - min) / step;
    if scaled <= 0.0 {
        0
    } else if scaled >= 255.0 {
        255
    } else {
        let floored = (scaled + 0.5) as u32;
        if floored > 255 { 255 } else { floored as u8 }
    }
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

/// Native CUDA Spherical-Cap (`CapCodec`) encoder: applies Householder pole
/// alignment `H v`, quantizes signed `alpha_u8`, packs `(D-1)` tangent
/// residuals, and computes exact unit-norm tangent rescaling `s_u8` on device.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn encode_cap<const NBITS: u8>(
    embeddings: *const u16,
    centroids_tilde: *const f32,
    assignments: *const i64,
    cutoffs: *const f32,
    weights: *const f32,
    cap_w: *const f32,
    packed: *mut u8,
    cap_scales: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
    cap_sign: f32,
    alpha_min: f32,
    alpha_step: f32,
    scale_min: f32,
    scale_step: f32,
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
    let d = dim as usize;
    let per_byte = 8 / NBITS as usize;
    let packed_dim = d / per_byte;
    let embedding = unsafe { embeddings.add(row * d) };
    let c_tilde = unsafe { centroids_tilde.add(code as usize * d) };
    let output = unsafe { packed.add(row * packed_dim) };
    let with_norms = !norms.is_null();

    // Step 1: warp-wide dot product `w^T v` for Householder reflection `H v`.
    let mut dot = 0.0f32;
    let mut idx = lane;
    while idx < d {
        let v = unsafe { f16::from_bits(*embedding.add(idx)) } as f32;
        dot += v * unsafe { *cap_w.add(idx) };
        idx += WARP;
    }
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 16));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 8));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 4));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 2));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 1));
    let two_dot = 2.0f32 * dot;

    // Step 2: quantize signed pole coordinate `alpha_u8` and quantize tangent coords `1..D`.
    let mut tan_norm_sq = 0.0f32;
    let mut full_res_sq = 0.0f32;
    let mut alpha_u8 = 0u8;
    let mut r_j = 0.0f32;
    if lane == 0 {
        let v0 = unsafe { f16::from_bits(*embedding) } as f32;
        let alpha = cap_sign * (v0 - two_dot * unsafe { *cap_w });
        alpha_u8 = quantize_u8(alpha, alpha_min, alpha_step);
        let alpha_hat = alpha_min + (alpha_u8 as f32) * alpha_step;
        r_j = sqrt_rn_f32((1.0f32 - alpha_hat * alpha_hat).max(0.0f32));
        if with_norms {
            let d0 = alpha - unsafe { *c_tilde };
            full_res_sq = d0 * d0;
        }
    }

    let mut byte_index = lane;
    while byte_index < packed_dim {
        let start = byte_index * per_byte;
        let mut byte = 0u8;
        for offset in 0..per_byte {
            let coord = start + offset;
            if coord == 0 {
                byte <<= NBITS;
                continue;
            }
            let raw = unsafe { f16::from_bits(*embedding.add(coord)) } as f32;
            let v_t = cap_sign * (raw - two_dot * unsafe { *cap_w.add(coord) });
            let c_t = unsafe { *c_tilde.add(coord) };
            let res = v_t - c_t;
            if with_norms {
                full_res_sq += res * res;
            }
            let b = unsafe { bucket::<NBITS>(res, cutoffs) };
            let rev = if NBITS == 1 { b } else { reverse_2bit(b) };
            byte = (byte << NBITS) | rev;
            let v_hat = c_t + unsafe { *weights.add(b as usize) };
            tan_norm_sq += v_hat * v_hat;
        }
        unsafe { *output.add(byte_index) = byte };
        byte_index += WARP;
    }

    // Step 3: reduce tangent norm (and optional residual norm) to lane 0 and write scales.
    tan_norm_sq += warp::shuffle_down_f32(tan_norm_sq, 16);
    tan_norm_sq += warp::shuffle_down_f32(tan_norm_sq, 8);
    tan_norm_sq += warp::shuffle_down_f32(tan_norm_sq, 4);
    tan_norm_sq += warp::shuffle_down_f32(tan_norm_sq, 2);
    tan_norm_sq += warp::shuffle_down_f32(tan_norm_sq, 1);
    if with_norms {
        full_res_sq += warp::shuffle_down_f32(full_res_sq, 16);
        full_res_sq += warp::shuffle_down_f32(full_res_sq, 8);
        full_res_sq += warp::shuffle_down_f32(full_res_sq, 4);
        full_res_sq += warp::shuffle_down_f32(full_res_sq, 2);
        full_res_sq += warp::shuffle_down_f32(full_res_sq, 1);
    }
    if lane == 0 {
        let tan_norm = sqrt_rn_f32(tan_norm_sq);
        let s_j = if tan_norm >= CAP_TAN_MIN_NORM && tan_norm.is_finite() {
            r_j / tan_norm
        } else {
            0.0f32
        };
        unsafe {
            *cap_scales.add(row * 2) = alpha_u8;
            *cap_scales.add(row * 2 + 1) = quantize_u8(s_j, scale_min, scale_step);
            if with_norms {
                *norms.add(row) = sqrt_rn_f32(full_res_sq);
            }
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

#[kernel]
pub unsafe fn xtr_encode_cap_1bit(
    embeddings: *const u16,
    centroids_tilde: *const f32,
    assignments: *const i64,
    cutoffs: *const f32,
    weights: *const f32,
    cap_w: *const f32,
    packed: *mut u8,
    cap_scales: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
    cap_sign: f32,
    alpha_min: f32,
    alpha_step: f32,
    scale_min: f32,
    scale_step: f32,
) {
    unsafe {
        encode_cap::<1>(
            embeddings,
            centroids_tilde,
            assignments,
            cutoffs,
            weights,
            cap_w,
            packed,
            cap_scales,
            norms,
            rows,
            dim,
            centroid_count,
            cap_sign,
            alpha_min,
            alpha_step,
            scale_min,
            scale_step,
        )
    }
}

#[kernel]
pub unsafe fn xtr_encode_cap_2bit(
    embeddings: *const u16,
    centroids_tilde: *const f32,
    assignments: *const i64,
    cutoffs: *const f32,
    weights: *const f32,
    cap_w: *const f32,
    packed: *mut u8,
    cap_scales: *mut u8,
    norms: *mut f32,
    rows: u32,
    dim: u32,
    centroid_count: u32,
    cap_sign: f32,
    alpha_min: f32,
    alpha_step: f32,
    scale_min: f32,
    scale_step: f32,
) {
    unsafe {
        encode_cap::<2>(
            embeddings,
            centroids_tilde,
            assignments,
            cutoffs,
            weights,
            cap_w,
            packed,
            cap_scales,
            norms,
            rows,
            dim,
            centroid_count,
            cap_sign,
            alpha_min,
            alpha_step,
            scale_min,
            scale_step,
        )
    }
}
