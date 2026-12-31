//! CUDA residual statistics and order statistics for codec training.

use cuda_device::atomic::{
    AtomicOrdering, BlockAtomicU32, DeviceAtomicF64, DeviceAtomicU32, DeviceAtomicU64,
};
use cuda_device::{SharedArray, float::sqrt_rn_f32, kernel, thread};

const LANES: usize = 128;
const RADIX: usize = 256;
const HALF_VALUES: usize = 1 << 16;

#[inline(always)]
fn half_key(bits: u16) -> usize {
    if bits & 0x8000 != 0 {
        !bits as usize
    } else {
        (bits ^ 0x8000) as usize
    }
}

#[inline(always)]
fn half_value(key: usize) -> f32 {
    let bits = key as u16;
    f16::from_bits(if bits & 0x8000 == 0 {
        !bits
    } else {
        bits ^ 0x8000
    }) as f32
}

#[kernel]
pub unsafe fn xtr_codec_observe(
    data: *const f16,
    centroids: *const f16,
    codes: *const i64,
    histogram: *mut u32,
    absolute_sums: *mut f64,
    norms: *mut f32,
    invalid: *mut u32,
    dim: u32,
) {
    static mut SQUARES: SharedArray<f32, LANES> = SharedArray::UNINIT;
    let squares = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SQUARES) };
    let row = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let dim = dim as usize;
    let center = unsafe { *codes.add(row) } as usize;
    let mut norm = 0.0;
    for start in (0..dim).step_by(LANES) {
        let i = start + lane;
        if i < dim {
            let input = unsafe { *data.add(row * dim + i) } as f32;
            let center = unsafe { *centroids.add(center * dim + i) } as f32;
            let packed = (input - center) as f16;
            let residual = packed as f32;
            unsafe {
                *squares.add(lane) = residual * residual;
                if residual.is_finite() {
                    DeviceAtomicU32::from_ptr(histogram.add(half_key(packed.to_bits())))
                        .fetch_add(1, AtomicOrdering::Relaxed);
                    DeviceAtomicF64::from_ptr(absolute_sums.add(i))
                        .fetch_add(residual.abs() as f64, AtomicOrdering::Relaxed);
                } else {
                    DeviceAtomicU32::from_ptr(invalid).store(1, AtomicOrdering::Relaxed);
                }
            }
        }
        thread::sync_threads();
        if lane == 0 {
            for i in 0..LANES.min(dim - start) {
                norm += unsafe { *squares.add(i) };
            }
        }
        thread::sync_threads();
    }
    if lane == 0 {
        unsafe { *norms.add(row) = sqrt_rn_f32(norm) };
    }
}

#[kernel]
pub unsafe fn xtr_codec_quantiles(
    histogram: *const u32,
    output: *mut f32,
    elements: u32,
    buckets: u32,
) {
    let slot = thread::threadIdx_x() as usize;
    if slot + 1 >= 2 * buckets as usize {
        return;
    }
    let q = (slot + 1) as f32 / (2 * buckets) as f32;
    // At large sizes use a wider rank, so its integer part can still select
    // adjacent histogram elements. Small samples retain the FP32 convention.
    let rank = if elements <= (1 << 24) {
        (q * (elements - 1) as f32) as f64
    } else {
        f64::from(q) * (elements - 1) as f64
    };
    let lo = rank as u32;
    let fraction = (rank - lo as f64) as f32;
    let hi = lo + u32::from(fraction != 0.0);
    let mut total = 0;
    let mut lower = 0.0;
    for key in 0..HALF_VALUES {
        let next = total + unsafe { *histogram.add(key) };
        if total <= lo && lo < next {
            lower = half_value(key);
        }
        if hi < next {
            let upper = half_value(key);
            let delta = upper - lower;
            let value = if fraction < 0.5 {
                lower + fraction * delta
            } else {
                upper + (fraction - 1.0) * delta
            };
            unsafe { *output.add(slot) = value };
            return;
        }
        total = next;
    }
    unsafe { *output.add(slot) = f32::NAN };
}

#[kernel]
pub unsafe fn xtr_codec_means(sums: *const f64, output: *mut f32, dim: u32, rows: u32) {
    let i = thread::index_1d().get();
    if i < dim as usize {
        unsafe { *output.add(i) = (*sums.add(i) / f64::from(rows)) as f32 };
    }
}

#[kernel]
pub unsafe fn xtr_norm_histogram(
    norms: *const u32,
    prefixes: *const u32,
    bins: *mut u64,
    invalid: *mut u32,
    count: u64,
    shift: u32,
) {
    static mut HISTOGRAM: SharedArray<u32, { 2 * RADIX }> = SharedArray::UNINIT;
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut HISTOGRAM) };
    let lane = thread::threadIdx_x() as usize;
    for bin in (lane..2 * RADIX).step_by(LANES) {
        unsafe { *shared.add(bin) = 0 };
    }
    thread::sync_threads();
    let i = thread::index_1d().get();
    if (i as u64) < count {
        let bits = unsafe { *norms.add(i) };
        if f32::from_bits(bits).is_nan() {
            unsafe { DeviceAtomicU32::from_ptr(invalid).store(1, AtomicOrdering::Relaxed) };
        } else {
            let mask = !((0xffu32 << shift) | ((1u32 << shift) - 1));
            let high = bits & mask;
            let digit = ((bits >> shift) & 0xff) as usize;
            for rank in 0..2 {
                if high == unsafe { *prefixes.add(rank) } {
                    unsafe { BlockAtomicU32::from_ptr(shared.add(rank * RADIX + digit)) }
                        .fetch_add(1, AtomicOrdering::Relaxed);
                }
            }
        }
    }
    thread::sync_threads();
    for bin in (lane..2 * RADIX).step_by(LANES) {
        let value = unsafe { *shared.add(bin) };
        if value != 0 {
            unsafe { DeviceAtomicU64::from_ptr(bins.add(bin)) }
                .fetch_add(u64::from(value), AtomicOrdering::Relaxed);
        }
    }
}

#[kernel]
pub unsafe fn xtr_norm_keep_digit(
    bins: *const u64,
    prefixes: *mut u32,
    ranks: *mut u64,
    shift: u32,
) {
    let i = thread::threadIdx_x() as usize;
    let mut rank = unsafe { *ranks.add(i) };
    for digit in 0..RADIX {
        let count = unsafe { *bins.add(i * RADIX + digit) };
        if rank < count {
            unsafe {
                *ranks.add(i) = rank;
                *prefixes.add(i) |= (digit as u32) << shift;
            }
            return;
        }
        rank -= count;
    }
}

#[kernel]
pub unsafe fn xtr_norm_threshold(
    prefixes: *const u32,
    invalid: *const u32,
    output: *mut f32,
    fraction: f64,
    old: f64,
    old_count: u64,
    count: u64,
) {
    if unsafe { *invalid } != 0 {
        unsafe { *output = f32::NAN };
        return;
    }
    let a = f32::from_bits(unsafe { *prefixes });
    let b = f32::from_bits(unsafe { *prefixes.add(1) });
    if fraction < 0.0 {
        unsafe { *output = a };
        return;
    }
    let delta = f64::from(b - a);
    let new = if fraction < 0.5 {
        f64::from(a) + delta * fraction
    } else {
        f64::from(b) - delta * (1.0 - fraction)
    };
    unsafe {
        *output = ((old * old_count as f64 + new * count as f64)
            / (old_count as f64 + count as f64)) as f32;
    }
}

#[kernel]
pub unsafe fn xtr_compacted_residual_statistics(
    packed: *const u8,
    weights: *const f32,
    sums: *mut f64,
    norms: *mut f32,
    dim: u32,
    nbits: u32,
) {
    static mut SQUARES: SharedArray<f32, LANES> = SharedArray::UNINIT;
    let squares = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SQUARES) };
    let row = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let dim = dim as usize;
    let per_byte = 8 / nbits as usize;
    let bytes = unsafe { packed.add(row * (dim / per_byte)) };
    let mask = ((1 << nbits) - 1) as u8;
    let mut norm = 0.0;
    for start in (0..dim).step_by(LANES) {
        let i = start + lane;
        if i < dim {
            let byte = unsafe { *bytes.add(i / per_byte) };
            let code = (byte >> ((per_byte - 1 - i % per_byte) * nbits as usize)) & mask;
            let bucket = if nbits == 1 {
                code
            } else if nbits == 2 {
                crate::reverse_2bit(code)
            } else {
                crate::reverse_4bit(code)
            };
            let residual = unsafe { *weights.add(bucket as usize) };
            unsafe {
                *squares.add(lane) = residual * residual;
                DeviceAtomicF64::from_ptr(sums.add(i))
                    .fetch_add(residual.abs() as f64, AtomicOrdering::Relaxed);
            }
        }
        thread::sync_threads();
        if lane == 0 {
            for i in 0..LANES.min(dim - start) {
                norm += unsafe { *squares.add(i) };
            }
        }
        thread::sync_threads();
    }
    if lane == 0 {
        unsafe { *norms.add(row) = sqrt_rn_f32(norm) };
    }
}

#[kernel]
pub unsafe fn xtr_select_outliers(norms: *const f32, output: *mut u8, count: u64, threshold: f32) {
    let i = thread::index_1d().get();
    if (i as u64) < count {
        unsafe { *output.add(i) = u8::from(!(*norms.add(i) <= threshold)) };
    }
}
