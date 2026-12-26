//! Exact MaxSim over uncompressed candidate documents.

use cuda_device::{SharedArray, kernel, thread, warp};

const WARPS: usize = 4;
const WARP: usize = 32;

#[kernel]
pub unsafe fn xtr_rerank_maxsim(
    query: *const f32,
    embeddings: *const f32,
    offsets: *const u64,
    scores: *mut f32,
    tokens: u32,
    dim: u32,
) {
    static mut MAXIMA: SharedArray<f32, WARPS> = SharedArray::UNINIT;
    let maxima = unsafe { SharedArray::as_raw_mut_ptr(&raw mut MAXIMA) };
    let doc = thread::blockIdx_x() as usize;
    let tid = thread::threadIdx_x() as usize;
    let group = tid / WARP;
    let lane = tid % WARP;
    let dim = dim as usize;
    let begin = unsafe { *offsets.add(doc) } as usize;
    let end = unsafe { *offsets.add(doc + 1) } as usize;
    let mut total = 0.0;
    for base in (0..tokens as usize).step_by(WARPS) {
        let token = base + group;
        let mut best = f32::NEG_INFINITY;
        if token < tokens as usize {
            let token_row = unsafe { query.add(token * dim) };
            for row in (begin + lane..end).step_by(WARP) {
                let embedding = unsafe { embeddings.add(row * dim) };
                let mut dot = 0.0;
                for i in 0..dim {
                    dot += unsafe { *token_row.add(i) * *embedding.add(i) };
                }
                best = best.max(dot);
            }
        }
        let mut stride = WARP / 2;
        while stride > 0 {
            best = best.max(warp::shuffle_down_f32(best, stride as u32));
            stride /= 2;
        }
        if lane == 0 {
            unsafe { *maxima.add(group) = best };
        }
        thread::sync_threads();
        if tid == 0 {
            for group in 0..WARPS.min(tokens as usize - base) {
                total += unsafe { *maxima.add(group) };
            }
        }
        thread::sync_threads();
    }
    if tid == 0 {
        unsafe {
            *scores.add(doc) = if total.is_finite() {
                total
            } else {
                f32::NEG_INFINITY
            }
        };
    }
}
