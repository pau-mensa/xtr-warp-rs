//! Stream-ordered stages of FP16 Lloyd clustering.

use cuda_device::atomic::{AtomicOrdering, DeviceAtomicF64, DeviceAtomicU32};
use cuda_device::{kernel, thread};

#[kernel]
pub unsafe fn xtr_lloyd_prepare(
    embeddings: *const f32,
    data: *mut f16,
    norms: *mut f16,
    rows: u32,
    dim: u32,
) {
    let row = thread::index_1d().get();
    if row < rows as usize {
        let dim = dim as usize;
        let input = unsafe { embeddings.add(row * dim) };
        let output = unsafe { data.add(row * dim) };
        let mut squared = 0.0;
        for i in 0..dim {
            let value = unsafe { *input.add(i) };
            squared += value * value;
        }
        let norm = squared.sqrt().max(1e-12);
        let mut unit_squared = 0.0;
        for i in 0..dim {
            let value = unsafe { *input.add(i) } / norm;
            unsafe { *output.add(i) = value as f16 };
            unit_squared += value * value;
        }
        unsafe { *norms.add(row) = unit_squared as f16 };
    }
}

#[inline(always)]
fn half_square(value: f16) -> f32 {
    let value = value as f32;
    (value * value) as f16 as f32
}

#[kernel]
pub unsafe fn xtr_lloyd_seed(
    data: *const f16,
    rows: *const u32,
    centroids: *mut f16,
    norms: *mut f16,
    count: u32,
    dim: u32,
) {
    let id = thread::index_1d().get();
    if id < count as usize {
        let dim = dim as usize;
        let row = unsafe { *rows.add(id) } as usize;
        let mut squared = 0.0;
        for i in 0..dim {
            let value = unsafe { *data.add(row * dim + i) };
            unsafe { *centroids.add(id * dim + i) = value };
            squared += half_square(value);
        }
        unsafe { *norms.add(id) = squared as f16 };
    }
}

#[kernel]
pub unsafe fn xtr_lloyd_merge_assignments(
    local_ids: *const i64,
    local_scores: *const f32,
    best_ids: *mut u32,
    best_scores: *mut f32,
    rows: u32,
    first_center: u32,
) {
    let row = thread::index_1d().get();
    if row < rows as usize {
        let score = unsafe { *local_scores.add(row) };
        if first_center == 0 || score > unsafe { *best_scores.add(row) } {
            unsafe {
                *best_scores.add(row) = score;
                *best_ids.add(row) = first_center + *local_ids.add(row) as u32;
            }
        }
    }
}

#[kernel]
pub unsafe fn xtr_lloyd_accumulate(
    data: *const f16,
    ids: *const u32,
    sums: *mut f64,
    counts: *mut u32,
    elements: u32,
    dim: u32,
) {
    let i = thread::index_1d().get();
    if i < elements as usize {
        let dim = dim as usize;
        let coordinate = i % dim;
        let id = unsafe { *ids.add(i / dim) } as usize;
        let index = id * dim + coordinate;
        unsafe {
            DeviceAtomicF64::from_ptr(sums.add(index))
                .fetch_add(*data.add(i) as f64, AtomicOrdering::Relaxed);
            if coordinate == 0 {
                DeviceAtomicU32::from_ptr(counts.add(id)).fetch_add(1, AtomicOrdering::Relaxed);
            }
        }
    }
}

#[kernel]
pub unsafe fn xtr_lloyd_update(
    data: *const f16,
    replacements: *const u32,
    sums: *const f64,
    counts: *const u32,
    centroids: *mut f16,
    norms: *mut f16,
    changed: *mut u32,
    count: u32,
    dim: u32,
) {
    let id = thread::index_1d().get();
    if id < count as usize {
        let dim = dim as usize;
        let members = unsafe { *counts.add(id) };
        let row = unsafe { *replacements.add(id) } as usize;
        let mut squared = 0.0;
        let mut any_changed = false;
        for i in 0..dim {
            let index = id * dim + i;
            let value = if members == 0 {
                unsafe { *data.add(row * dim + i) }
            } else {
                (unsafe { *sums.add(index) } / members as f64) as f32 as f16
            };
            unsafe {
                any_changed |= value as f32 != *centroids.add(index) as f32;
                *centroids.add(index) = value;
            }
            squared += half_square(value);
        }
        unsafe {
            *norms.add(id) = squared as f16;
            if any_changed {
                DeviceAtomicU32::from_ptr(changed).store(1, AtomicOrdering::Relaxed);
            }
        }
    }
}

#[kernel]
pub unsafe fn xtr_lloyd_output(centroids: *const f16, output: *mut f32, count: u32, dim: u32) {
    let id = thread::index_1d().get();
    if id < count as usize {
        let dim = dim as usize;
        let row = unsafe { centroids.add(id * dim) };
        let mut squared = 0.0;
        for i in 0..dim {
            let value = (unsafe { *row.add(i) }) as f32;
            squared += value * value;
        }
        let norm = squared.sqrt().max(1e-12);
        for i in 0..dim {
            unsafe { *output.add(id * dim + i) = *row.add(i) as f32 / norm };
        }
    }
}
