//! Input conversion and token masking for CUDA retrieval.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{float::sqrt_rn_f32, kernel, thread, warp};

#[kernel]
pub unsafe fn xtr_convert_query(
    input: *const u8,
    output: *mut f32,
    invalid: *mut u32,
    count: u64,
    format: u32,
    round_half: u32,
) {
    let i = thread::index_1d().get();
    if (i as u64) < count {
        let value = unsafe {
            match format {
                0 => *input.cast::<f32>().add(i),
                1 => f16::from_bits(*input.cast::<u16>().add(i)) as f32,
                2 => *input.cast::<f64>().add(i) as f32,
                _ => f32::from_bits(u32::from(*input.cast::<u16>().add(i)) << 16),
            }
        };
        let value = if round_half != 0 {
            value as f16 as f32
        } else {
            value
        };
        if !value.is_finite() {
            unsafe { DeviceAtomicU32::from_ptr(invalid) }.store(1, AtomicOrdering::Relaxed);
        }
        unsafe { *output.add(i) = value };
    }
}

#[kernel]
pub unsafe fn xtr_mask_query_tokens(input: *const f32, output: *mut u8, dim: u32) {
    let token = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let mut nonzero = false;
    let mut i = lane;
    while i < dim as usize {
        nonzero |= unsafe { *input.add(token * dim as usize + i) } != 0.0;
        i += 32;
    }
    let valid = warp::any(nonzero);
    if lane == 0 {
        unsafe { *output.add(token) = u8::from(valid) };
    }
}

/// Compute per-token `r_q = sqrt(max(0, 1 - cos(q, u1)^2))` into `out_rq`.
/// Inactive (all-zero) tokens write `-1.0f32` as a sentinel so a single D2H
/// readback conveys both `r_q` and the activity mask.
#[kernel]
pub unsafe fn xtr_query_pole_stats(
    input: *const f32,
    pole: *const f32,
    out_rq: *mut f32,
    dim: u32,
) {
    let token = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let row = unsafe { input.add(token * dim as usize) };
    let mut nonzero = false;
    let mut dot = 0.0f32;
    let mut norm2 = 0.0f32;
    let mut i = lane;
    while i < dim as usize {
        let q = unsafe { *row.add(i) };
        let u = unsafe { *pole.add(i) };
        nonzero |= q != 0.0;
        dot += q * u;
        norm2 += q * q;
        i += 32;
    }
    let active = warp::any(nonzero);
    dot += warp::shuffle_down_f32(dot, 16);
    dot += warp::shuffle_down_f32(dot, 8);
    dot += warp::shuffle_down_f32(dot, 4);
    dot += warp::shuffle_down_f32(dot, 2);
    dot += warp::shuffle_down_f32(dot, 1);
    norm2 += warp::shuffle_down_f32(norm2, 16);
    norm2 += warp::shuffle_down_f32(norm2, 8);
    norm2 += warp::shuffle_down_f32(norm2, 4);
    norm2 += warp::shuffle_down_f32(norm2, 2);
    norm2 += warp::shuffle_down_f32(norm2, 1);
    if lane == 0 {
        let r_q = if active && norm2 > 0.0 {
            let cos = (dot / sqrt_rn_f32(norm2)).clamp(-1.0, 1.0);
            let sin2 = (1.0 - cos * cos).max(0.0);
            sqrt_rn_f32(sin2)
        } else {
            -1.0f32
        };
        unsafe { *out_rq.add(token) = r_q };
    }
}

/// Apply the Householder pole-alignment reflection `H q = sign * (q - 2 (w^T q) w)`
/// to every query token, storing `out_alpha[token] = (H q)[0]` and the tangent
/// query `out_tan[token, 0] = 0.0`, `out_tan[token, 1..dim] = (H q)[1..dim]`.
#[kernel]
pub unsafe fn xtr_householder_query(
    input: *const f32,
    w: *const f32,
    out_tan: *mut f32,
    out_alpha: *mut f32,
    dim: u32,
    sign: f32,
) {
    let token = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let d = dim as usize;
    let src = unsafe { input.add(token * d) };
    let dst = unsafe { out_tan.add(token * d) };
    let mut dot = 0.0f32;
    let mut i = lane;
    while i < d {
        dot += unsafe { *src.add(i) * *w.add(i) };
        i += 32;
    }
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 16));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 8));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 4));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 2));
    dot += f32::from_bits(warp::shuffle_xor(dot.to_bits(), 1));
    let two_dot = 2.0f32 * dot;
    let mut i = lane;
    while i < d {
        let val = sign * (unsafe { *src.add(i) - two_dot * *w.add(i) });
        if i == 0 {
            unsafe {
                *out_alpha.add(token) = val;
                *dst = 0.0f32;
            }
        } else {
            unsafe { *dst.add(i) = val };
        }
        i += 32;
    }
}
