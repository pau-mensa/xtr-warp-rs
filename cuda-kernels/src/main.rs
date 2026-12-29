//! Device code compiled ahead of time, with an explicit raw CUDA launch ABI.

#![feature(f16)]
use cuda_device::{kernel, thread};

mod adaptive_selector;
mod assignment;
mod codec;
mod dense;
mod encoding;
mod kmeans;
mod native_selector;
mod posting_ranges;
mod query;
mod refine;
mod rerank;
mod residual;
mod search;

#[inline(always)]
fn reverse_2bit(code: u8) -> u8 {
    ((code & 1) << 1) | ((code >> 1) & 1)
}

#[inline(always)]
fn reverse_4bit(code: u8) -> u8 {
    let swapped = ((code & 0x5) << 1) | ((code & 0xa) >> 1);
    ((swapped & 0x3) << 2) | ((swapped & 0xc) >> 2)
}

/// Expand each byte to eight 1-bit bucket IDs in index dimension order (MSB-first).
///
/// Safety: `packed` covers `count` bytes, `decoded` covers `8 * count`
/// writable bytes, and the two allocations are disjoint.
#[kernel]
pub unsafe fn xtr_decode_1bit(packed: *const u8, decoded: *mut u8, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            let byte = *packed.add(i);
            let out = decoded.add(8 * i);
            *out = (byte >> 7) & 1;
            *out.add(1) = (byte >> 6) & 1;
            *out.add(2) = (byte >> 5) & 1;
            *out.add(3) = (byte >> 4) & 1;
            *out.add(4) = (byte >> 3) & 1;
            *out.add(5) = (byte >> 2) & 1;
            *out.add(6) = (byte >> 1) & 1;
            *out.add(7) = byte & 1;
        }
    }
}

/// Expand each byte to four 2-bit bucket IDs in index dimension order.
///
/// Safety: `packed` covers `count` bytes, `decoded` covers `4 * count`
/// writable bytes, and the two allocations are disjoint.
#[kernel]
pub unsafe fn xtr_decode_2bit(packed: *const u8, decoded: *mut u8, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            let byte = *packed.add(i);
            let out = decoded.add(4 * i);
            *out = reverse_2bit(byte >> 6);
            *out.add(1) = reverse_2bit((byte >> 4) & 3);
            *out.add(2) = reverse_2bit((byte >> 2) & 3);
            *out.add(3) = reverse_2bit(byte & 3);
        }
    }
}

/// Expand each byte to two 4-bit bucket IDs in index dimension order.
///
/// Safety: `packed` covers `count` bytes, `decoded` covers `2 * count`
/// writable bytes, and the two allocations are disjoint.
#[kernel]
pub unsafe fn xtr_decode_4bit(packed: *const u8, decoded: *mut u8, count: u32) {
    let i = thread::index_1d().get();
    if i < count as usize {
        unsafe {
            let byte = *packed.add(i);
            let out = decoded.add(2 * i);
            *out = reverse_4bit(byte >> 4);
            *out.add(1) = reverse_4bit(byte & 0xf);
        }
    }
}

// The binary target exists only to produce a device artifact.
fn main() {}
