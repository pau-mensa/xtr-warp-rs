//! Input conversion and token masking for CUDA retrieval.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{kernel, thread, warp};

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
