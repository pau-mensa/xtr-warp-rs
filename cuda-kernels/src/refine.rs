//! Stage-2 packed exact MaxSim refinement over the shared posting map.

use crate::adaptive_selector::{key_score, score_order};
use crate::native_selector::bitonic_sort_256;
use crate::residual::{byte_score, packed_score, stage_lut};
use crate::search::contains;
use cuda_device::{SharedArray, float::sqrt_rn_f32, kernel, thread, warp};

const WARP: usize = 32;
const WARPS_PER_BLOCK: usize = 4;
const TILE: usize = 256;
const MIN_NORM: f32 = 1e-6;

#[inline(always)]
unsafe fn reconstructed_inv_norm_4bit(
    centroids: *const f32,
    residuals: *const u8,
    reordered_weights: *const f32,
    block_directory: *const u32,
    row_ref: u32,
    dim: usize,
    packed_dim: usize,
) -> f32 {
    let block = (row_ref >> 7) as usize;
    let lane = (row_ref & 127) as usize;
    let phys_row = unsafe { *block_directory.add(block * 2) } as usize + lane;
    let cell = unsafe { *block_directory.add(block * 2 + 1) } as usize;
    let c = unsafe { centroids.add(cell * dim) };
    let r = unsafe { residuals.add(phys_row * packed_dim) };
    let mut norm_sq = 0.0f32;
    for i in 0..packed_dim {
        let byte = unsafe { *r.add(i) };
        let d = 2 * i;
        let v0 = unsafe { *c.add(d) + *reordered_weights.add((byte >> 4) as usize) };
        let v1 = unsafe { *c.add(d + 1) + *reordered_weights.add((byte & 0x0f) as usize) };
        norm_sq += v0 * v0 + v1 * v1;
    }
    let norm = sqrt_rn_f32(norm_sq);
    if norm < MIN_NORM || !norm.is_finite() {
        1.0
    } else {
        1.0 / norm
    }
}

/// Sample exact inverse norms for auto-ranging `[scale_min, scale_max]` (4-bit standard codec).
#[kernel]
pub unsafe fn xtr_posting_inv_norms_sample(
    centroids: *const f32,
    residuals: *const u8,
    reordered_weights: *const f32,
    block_directory: *const u32,
    refs: *const u32,
    sample_indices: *const u32,
    output: *mut f32,
    count: u32,
    dim: u32,
    packed_dim: u32,
) {
    let i = thread::index_1d().get();
    if i < count as usize {
        let pos = unsafe { *sample_indices.add(i) } as usize;
        let row_ref = unsafe { *refs.add(pos) };
        let inv = unsafe {
            reconstructed_inv_norm_4bit(
                centroids,
                residuals,
                reordered_weights,
                block_directory,
                row_ref,
                dim as usize,
                packed_dim as usize,
            )
        };
        unsafe { *output.add(i) = inv };
    }
}

/// Quantize inverse norms into `u8` in fixed-size batches with zero intermediate f32 buffer.
#[kernel]
pub unsafe fn xtr_posting_inv_norms_quantize(
    centroids: *const f32,
    residuals: *const u8,
    reordered_weights: *const f32,
    block_directory: *const u32,
    refs: *const u32,
    output_scales: *mut u8,
    offset: u32,
    count: u32,
    dim: u32,
    packed_dim: u32,
    scale_min: f32,
    scale_step: f32,
) {
    let i = thread::index_1d().get();
    if i < count as usize {
        let pos = offset as usize + i;
        let row_ref = unsafe { *refs.add(pos) };
        let inv = unsafe {
            reconstructed_inv_norm_4bit(
                centroids,
                residuals,
                reordered_weights,
                block_directory,
                row_ref,
                dim as usize,
                packed_dim as usize,
            )
        };
        let q = if scale_step <= 0.0 || !inv.is_finite() {
            0u8
        } else {
            let scaled = (inv - scale_min) / scale_step;
            if scaled <= 0.0 {
                0u8
            } else if scaled >= 255.0 {
                255u8
            } else {
                let floored = (scaled + 0.5) as u32;
                if floored > 255 { 255u8 } else { floored as u8 }
            }
        };
        unsafe { *output_scales.add(pos) = q };
    }
}

/// Extract up to `refine_depth` live (non-tombstoned, finite) internal document slots
/// from Stage-1 sorted keys. Remaining entries are padded with `u32::MAX`.
#[kernel]
pub unsafe fn xtr_select_refine_slots(
    ranked_keys: *const i64,
    document_ids: *const i64,
    deleted: *const i64,
    out_slots: *mut u32,
    stage1_candidates: u32,
    deleted_count: u64,
    refine_depth: u32,
) {
    if thread::threadIdx_x() != 0 {
        return;
    }
    let mut written = 0usize;
    let limit = refine_depth as usize;
    for i in 0..stage1_candidates as usize {
        if written == limit {
            break;
        }
        let key = unsafe { *ranked_keys.add(i) };
        let score = key_score(key);
        if key == i64::MIN || !score.is_finite() {
            break;
        }
        let slot = u32::MAX - key as u32;
        let pid = if document_ids.is_null() {
            slot as i64
        } else {
            unsafe { *document_ids.add(slot as usize) }
        };
        if !unsafe { contains(deleted, deleted_count as usize, pid) } {
            unsafe { *out_slots.add(written) = slot };
            written += 1;
        }
    }
    for i in written..limit {
        unsafe { *out_slots.add(i) = u32::MAX };
    }
}

// One block scores up to `WARPS_PER_BLOCK` (4) candidate documents across up to
// `TM` active query tokens in a single pass over each candidate's posting refs
// and packed residuals, preserving exact left-to-right byte FP32 summation order.
// Output layout is token-major `[query, token, cand]` for coalesced reduction.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn refine_block_tiled_masked<const NBITS: u8, const USE_WORDS: bool, const TM: usize>(
    residuals: *const u8,
    block_directory: *const u32,
    doc_offsets: *const u32,
    refs: *const u32,
    inv_norm_scales: *const u8,
    cap_scales: *const u8,
    centroid_alphas: *const f32,
    query_alphas: *const f32,
    dense_scores: *const f32,
    shared_luts: *const f32,
    tok_ids: *const u32,
    active_count: usize,
    lut_len: usize,
    candidate_slots: *const u32,
    token_maxima: *mut f32,
    cand_tile: usize,
    refine_depth: usize,
    num_centroids: usize,
    packed_dim: usize,
    scale_min: f32,
    scale_step: f32,
    alpha_min: f32,
    alpha_step: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let warp_id = tid / WARP;
    let lane = tid % WARP;
    let cand = cand_tile * WARPS_PER_BLOCK + warp_id;
    if cand >= refine_depth {
        return;
    }
    let slot = unsafe { *candidate_slots.add(cand) };
    if slot == u32::MAX {
        if lane == 0 {
            let mut t = 0;
            while t < active_count {
                let tok = unsafe { *tok_ids.add(t) } as usize;
                unsafe { *token_maxima.add(tok * refine_depth + cand) = f32::NEG_INFINITY };
                t += 1;
            }
        }
        return;
    }
    let begin = unsafe { *doc_offsets.add(slot as usize) } as usize;
    let end = unsafe { *doc_offsets.add(slot as usize + 1) } as usize;
    let is_cap = !cap_scales.is_null();

    let mut q_alpha = [0.0f32; TM];
    if is_cap {
        let mut t = 0;
        while t < TM {
            let tok = unsafe { *tok_ids.add(t) } as usize;
            q_alpha[t] = unsafe { *query_alphas.add(tok) };
            t += 1;
        }
    }
    let mut best = [f32::NEG_INFINITY; TM];
    let mut pos = begin + lane;
    while pos < end {
        let r = unsafe { *refs.add(pos) };
        let block = (r >> 7) as usize;
        let r_lane = (r & 127) as usize;
        let phys_row = unsafe { *block_directory.add(block * 2) } as usize + r_lane;
        let cell = unsafe { *block_directory.add(block * 2 + 1) } as usize;
        let packed = unsafe { residuals.add(phys_row * packed_dim) };

        let mut sum = [0.0f32; TM];
        if USE_WORDS {
            for i in 0..packed_dim / 8 {
                let word = unsafe { *packed.cast::<u64>().add(i) };
                for j in 0..8 {
                    let byte = (word >> (8 * j)) as u8;
                    let byte_idx = 8 * i + j;
                    let mut t = 0;
                    while t < TM {
                        let lut = unsafe { shared_luts.add(t * lut_len) };
                        sum[t] += unsafe { byte_score::<NBITS>(lut, byte, byte_idx) };
                        t += 1;
                    }
                }
            }
        } else {
            for i in 0..packed_dim {
                let byte = unsafe { *packed.add(i) };
                let mut t = 0;
                while t < TM {
                    let lut = unsafe { shared_luts.add(t * lut_len) };
                    sum[t] += unsafe { byte_score::<NBITS>(lut, byte, i) };
                    t += 1;
                }
            }
        }

        if is_cap {
            let c_alpha = unsafe { *centroid_alphas.add(cell) };
            let alpha_j =
                alpha_min + (unsafe { *cap_scales.add(phys_row * 2) } as f32) * alpha_step;
            let s_j =
                scale_min + (unsafe { *cap_scales.add(phys_row * 2 + 1) } as f32) * scale_step;
            let mut t = 0;
            while t < TM {
                let tok = unsafe { *tok_ids.add(t) } as usize;
                let c_score = unsafe { *dense_scores.add(tok * num_centroids + cell) };
                let g_ic = c_score - q_alpha[t] * c_alpha;
                let sim = q_alpha[t] * alpha_j + s_j * (g_ic + sum[t]);
                if sim.is_finite() && sim > best[t] {
                    best[t] = sim;
                }
                t += 1;
            }
        } else {
            let scale = scale_min + (unsafe { *inv_norm_scales.add(pos) } as f32) * scale_step;
            let mut t = 0;
            while t < TM {
                let tok = unsafe { *tok_ids.add(t) } as usize;
                let c_score = unsafe { *dense_scores.add(tok * num_centroids + cell) };
                let sim = scale * (c_score + sum[t]);
                if sim.is_finite() && sim > best[t] {
                    best[t] = sim;
                }
                t += 1;
            }
        }
        pos += WARP;
    }

    let mut t = 0;
    while t < TM {
        if t < active_count {
            let mut b = best[t];
            b = b.max(warp::shuffle_down_f32(b, 16));
            b = b.max(warp::shuffle_down_f32(b, 8));
            b = b.max(warp::shuffle_down_f32(b, 4));
            b = b.max(warp::shuffle_down_f32(b, 2));
            b = b.max(warp::shuffle_down_f32(b, 1));
            if lane == 0 {
                let tok = unsafe { *tok_ids.add(t) } as usize;
                unsafe { *token_maxima.add(tok * refine_depth + cand) = b };
            }
        }
        t += 1;
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn refine_block_single<const NBITS: u8, const USE_WORDS: bool>(
    residuals: *const u8,
    block_directory: *const u32,
    doc_offsets: *const u32,
    refs: *const u32,
    inv_norm_scales: *const u8,
    cap_scales: *const u8,
    centroid_alphas: *const f32,
    query_alphas: *const f32,
    dense_scores: *const f32,
    lut: *const f32,
    token: usize,
    candidate_slots: *const u32,
    token_maxima: *mut f32,
    cand_tile: usize,
    refine_depth: usize,
    num_centroids: usize,
    packed_dim: usize,
    scale_min: f32,
    scale_step: f32,
    alpha_min: f32,
    alpha_step: f32,
) {
    let tid = thread::threadIdx_x() as usize;
    let warp_id = tid / WARP;
    let lane = tid % WARP;
    let cand = cand_tile * WARPS_PER_BLOCK + warp_id;
    if cand >= refine_depth {
        return;
    }
    let slot = unsafe { *candidate_slots.add(cand) };
    if slot == u32::MAX {
        if lane == 0 {
            unsafe { *token_maxima.add(token * refine_depth + cand) = f32::NEG_INFINITY };
        }
        return;
    }
    let begin = unsafe { *doc_offsets.add(slot as usize) } as usize;
    let end = unsafe { *doc_offsets.add(slot as usize + 1) } as usize;
    let dense_row = unsafe { dense_scores.add(token * num_centroids) };
    let is_cap = !cap_scales.is_null();
    let q_alpha = if is_cap {
        unsafe { *query_alphas.add(token) }
    } else {
        0.0f32
    };
    let mut best = f32::NEG_INFINITY;
    let mut pos = begin + lane;
    while pos < end {
        let r = unsafe { *refs.add(pos) };
        let block = (r >> 7) as usize;
        let r_lane = (r & 127) as usize;
        let phys_row = unsafe { *block_directory.add(block * 2) } as usize + r_lane;
        let cell = unsafe { *block_directory.add(block * 2 + 1) } as usize;
        let c_score = unsafe { *dense_row.add(cell) };
        let packed = unsafe { residuals.add(phys_row * packed_dim) };
        let mut sum = 0.0f32;
        if USE_WORDS {
            for i in 0..packed_dim / 8 {
                let word = unsafe { *packed.cast::<u64>().add(i) };
                for j in 0..8 {
                    let byte = (word >> (8 * j)) as u8;
                    sum += unsafe { byte_score::<NBITS>(lut, byte, 8 * i + j) };
                }
            }
        } else {
            for i in 0..packed_dim {
                sum += unsafe { byte_score::<NBITS>(lut, *packed.add(i), i) };
            }
        }
        let sim = if is_cap {
            let g_ic = c_score - q_alpha * unsafe { *centroid_alphas.add(cell) };
            let alpha_j =
                alpha_min + (unsafe { *cap_scales.add(phys_row * 2) } as f32) * alpha_step;
            let s_j =
                scale_min + (unsafe { *cap_scales.add(phys_row * 2 + 1) } as f32) * scale_step;
            q_alpha * alpha_j + s_j * (g_ic + sum)
        } else {
            let scale = scale_min + (unsafe { *inv_norm_scales.add(pos) } as f32) * scale_step;
            scale * (c_score + sum)
        };
        if sim.is_finite() && sim > best {
            best = sim;
        }
        pos += WARP;
    }
    best = best.max(warp::shuffle_down_f32(best, 16));
    best = best.max(warp::shuffle_down_f32(best, 8));
    best = best.max(warp::shuffle_down_f32(best, 4));
    best = best.max(warp::shuffle_down_f32(best, 2));
    best = best.max(warp::shuffle_down_f32(best, 1));
    if lane == 0 {
        unsafe { *token_maxima.add(token * refine_depth + cand) = best };
    }
}

macro_rules! refine_shared_kernel {
    ($name:ident, $bits:literal, $packed_dim:literal, $lut_len:literal, $tm:literal, $shared_total:literal, $use_words:literal) => {
        #[kernel]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            residuals: *const u8,
            block_directory: *const u32,
            doc_offsets: *const u32,
            refs: *const u32,
            inv_norm_scales: *const u8,
            cap_scales: *const u8,
            centroid_alphas: *const f32,
            query_alphas: *const f32,
            dense_scores: *const f32,
            luts: *const f32,
            token_mask: *const u8,
            candidate_slots: *const u32,
            token_maxima: *mut f32,
            tokens: u32,
            refine_depth: u32,
            num_centroids: u32,
            token_step: u32,
            scale_min: f32,
            scale_step: f32,
            alpha_min: f32,
            alpha_step: f32,
        ) {
            let q = thread::blockIdx_z() as usize;
            let tok_tile = thread::blockIdx_x() as usize;
            let cand_tile = thread::blockIdx_y() as usize;
            let tokens_usize = tokens as usize;
            let depth_usize = refine_depth as usize;
            let centroids_usize = num_centroids as usize;
            let step = token_step as usize;

            let q_mask = unsafe { token_mask.add(q * tokens_usize) };
            let t_start = tok_tile * step;
            let mut active_bits = 0u32;
            let mut dt = 0usize;
            while dt < step {
                let tok = t_start + dt;
                if tok < tokens_usize && unsafe { *q_mask.add(tok) } != 0 {
                    active_bits |= 1u32 << dt;
                }
                dt += 1;
            }
            if active_bits == 0 {
                return;
            }

            let q_luts = unsafe { luts.add(q * tokens_usize * $lut_len) };
            let q_dense = unsafe { dense_scores.add(q * tokens_usize * centroids_usize) };
            let q_alphas = if query_alphas.is_null() {
                core::ptr::null()
            } else {
                unsafe { query_alphas.add(q * tokens_usize) }
            };
            let q_slots = unsafe { candidate_slots.add(q * depth_usize) };
            let q_maxima = unsafe { token_maxima.add(q * tokens_usize * depth_usize) };

            static mut LUT: SharedArray<f32, $shared_total> = SharedArray::UNINIT;
            static mut TOK_IDS: SharedArray<u32, $tm> = SharedArray::UNINIT;
            let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
            let tok_ids = unsafe { SharedArray::as_raw_mut_ptr(&raw mut TOK_IDS) };

            let mut active_count = 0usize;
            let mut first_tok = 0u32;
            let mut dt = 0usize;
            while dt < $tm {
                if (active_bits & (1u32 << dt)) != 0 {
                    let tok = (t_start + dt) as u32;
                    if active_count == 0 {
                        first_tok = tok;
                    }
                    if thread::threadIdx_x() == 0 {
                        unsafe { *tok_ids.add(active_count) = tok };
                    }
                    active_count += 1;
                }
                dt += 1;
            }
            if thread::threadIdx_x() == 0 {
                let mut pad = active_count;
                while pad < $tm {
                    unsafe { *tok_ids.add(pad) = first_tok };
                    pad += 1;
                }
            }
            thread::sync_threads();

            if active_count == 1 {
                unsafe {
                    stage_lut(q_luts, shared, first_tok, $lut_len);
                    refine_block_single::<$bits, $use_words>(
                        residuals,
                        block_directory,
                        doc_offsets,
                        refs,
                        inv_norm_scales,
                        cap_scales,
                        centroid_alphas,
                        q_alphas,
                        q_dense,
                        shared.cast_const(),
                        first_tok as usize,
                        q_slots,
                        q_maxima,
                        cand_tile,
                        depth_usize,
                        centroids_usize,
                        $packed_dim,
                        scale_min,
                        scale_step,
                        alpha_min,
                        alpha_step,
                    );
                }
            } else {
                let mut t = 0usize;
                while t < $tm {
                    let tok = unsafe { *tok_ids.add(t) };
                    unsafe {
                        stage_lut(q_luts, shared.add(t * $lut_len), tok, $lut_len);
                    }
                    t += 1;
                }
                unsafe {
                    refine_block_tiled_masked::<$bits, $use_words, $tm>(
                        residuals,
                        block_directory,
                        doc_offsets,
                        refs,
                        inv_norm_scales,
                        cap_scales,
                        centroid_alphas,
                        q_alphas,
                        q_dense,
                        shared.cast_const(),
                        tok_ids.cast_const(),
                        active_count,
                        $lut_len,
                        q_slots,
                        q_maxima,
                        cand_tile,
                        depth_usize,
                        centroids_usize,
                        $packed_dim,
                        scale_min,
                        scale_step,
                        alpha_min,
                        alpha_step,
                    );
                }
            }
        }
    };
}

macro_rules! refine_generic_kernel {
    ($name:ident, $bits:literal, $lut_stride:literal) => {
        #[kernel]
        #[allow(clippy::too_many_arguments)]
        pub unsafe fn $name(
            residuals: *const u8,
            block_directory: *const u32,
            doc_offsets: *const u32,
            refs: *const u32,
            inv_norm_scales: *const u8,
            cap_scales: *const u8,
            centroid_alphas: *const f32,
            query_alphas: *const f32,
            dense_scores: *const f32,
            luts: *const f32,
            token_mask: *const u8,
            candidate_slots: *const u32,
            token_maxima: *mut f32,
            tokens: u32,
            refine_depth: u32,
            num_centroids: u32,
            packed_dim: u32,
            scale_min: f32,
            scale_step: f32,
            alpha_min: f32,
            alpha_step: f32,
        ) {
            let q = thread::blockIdx_z() as usize;
            let token = thread::blockIdx_x() as usize;
            let cand_tile = thread::blockIdx_y() as usize;
            let tokens_usize = tokens as usize;
            let depth_usize = refine_depth as usize;
            let centroids_usize = num_centroids as usize;
            if unsafe { *token_mask.add(q * tokens_usize + token) } == 0 {
                return;
            }
            let dim = packed_dim as usize;
            let lut_len = dim * $lut_stride;
            let lut = unsafe { luts.add((q * tokens_usize + token) * lut_len) };
            let q_dense = unsafe { dense_scores.add(q * tokens_usize * centroids_usize) };
            let q_alphas = if query_alphas.is_null() {
                core::ptr::null()
            } else {
                unsafe { query_alphas.add(q * tokens_usize) }
            };
            let q_slots = unsafe { candidate_slots.add(q * depth_usize) };
            let q_maxima = unsafe { token_maxima.add(q * tokens_usize * depth_usize) };

            let tid = thread::threadIdx_x() as usize;
            let warp_id = tid / WARP;
            let lane = tid % WARP;
            let cand = cand_tile * WARPS_PER_BLOCK + warp_id;
            if cand >= depth_usize {
                return;
            }
            let slot = unsafe { *q_slots.add(cand) };
            if slot == u32::MAX {
                if lane == 0 {
                    unsafe { *q_maxima.add(token * depth_usize + cand) = f32::NEG_INFINITY };
                }
                return;
            }
            let begin = unsafe { *doc_offsets.add(slot as usize) } as usize;
            let end = unsafe { *doc_offsets.add(slot as usize + 1) } as usize;
            let dense_row = unsafe { q_dense.add(token * centroids_usize) };
            let is_cap = !cap_scales.is_null();
            let q_alpha = if is_cap {
                unsafe { *q_alphas.add(token) }
            } else {
                0.0f32
            };
            let mut best = f32::NEG_INFINITY;
            let mut pos = begin + lane;
            while pos < end {
                let r = unsafe { *refs.add(pos) };
                let block = (r >> 7) as usize;
                let r_lane = (r & 127) as usize;
                let phys_row = unsafe { *block_directory.add(block * 2) } as usize + r_lane;
                let cell = unsafe { *block_directory.add(block * 2 + 1) } as usize;
                let c_score = unsafe { *dense_row.add(cell) };
                let packed = unsafe { residuals.add(phys_row * dim) };
                let sim = if is_cap {
                    let g_ic = c_score - q_alpha * unsafe { *centroid_alphas.add(cell) };
                    let tan_dot = unsafe { packed_score::<$bits>(lut, packed, dim, g_ic) };
                    let alpha_j =
                        alpha_min + (unsafe { *cap_scales.add(phys_row * 2) } as f32) * alpha_step;
                    let s_j = scale_min
                        + (unsafe { *cap_scales.add(phys_row * 2 + 1) } as f32) * scale_step;
                    q_alpha * alpha_j + s_j * tan_dot
                } else {
                    let dot = unsafe { packed_score::<$bits>(lut, packed, dim, c_score) };
                    let scale =
                        scale_min + (unsafe { *inv_norm_scales.add(pos) } as f32) * scale_step;
                    scale * dot
                };
                if sim.is_finite() && sim > best {
                    best = sim;
                }
                pos += WARP;
            }
            best = best.max(warp::shuffle_down_f32(best, 16));
            best = best.max(warp::shuffle_down_f32(best, 8));
            best = best.max(warp::shuffle_down_f32(best, 4));
            best = best.max(warp::shuffle_down_f32(best, 2));
            best = best.max(warp::shuffle_down_f32(best, 1));
            if lane == 0 {
                unsafe { *q_maxima.add(token * depth_usize + cand) = best };
            }
        }
    };
}

// TM=8 for 1-bit & 2-bit (12-16 KB SMEM); TM=4 for 4-bit (24-32 KB SMEM).
refine_shared_kernel!(xtr_refine_1bit_nib_d96, 4, 12, 384, 8, 3072, false);
refine_shared_kernel!(xtr_refine_1bit_nib_d128, 4, 16, 512, 8, 4096, true);
refine_shared_kernel!(xtr_refine_2bit_d96, 2, 24, 384, 8, 3072, true);
refine_shared_kernel!(xtr_refine_2bit_d128, 2, 32, 512, 8, 4096, true);
refine_shared_kernel!(xtr_refine_4bit_d96, 4, 48, 1536, 4, 6144, true);
refine_shared_kernel!(xtr_refine_4bit_d128, 4, 64, 2048, 4, 8192, true);
refine_generic_kernel!(xtr_refine_2bit_generic, 2, 16);
refine_generic_kernel!(xtr_refine_4bit_generic, 4, 32);

/// Fused Stage-2 batched epilogue for `refine_depth <= 256`: reduces coalesced
/// token-major maxima, bitonic-sorts the 256 candidate keys in shared memory,
/// and writes final `(pid, score_bits)` outputs in parallel across `grid.x = queries`.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn xtr_refine_epilogue_fused(
    token_maxima: *const f32,
    token_mask: *const u8,
    candidate_slots: *const u32,
    document_ids: *const i64,
    output: *mut i64,
    refine_depth: u32,
    tokens: u32,
    top_k: u32,
) {
    static mut KEYS: SharedArray<i64, TILE> = SharedArray::UNINIT;
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };

    let q = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let depth = refine_depth as usize;
    let toks = tokens as usize;
    let k = top_k as usize;

    let q_maxima = unsafe { token_maxima.add(q * toks * depth) };
    let q_mask = unsafe { token_mask.add(q * toks) };
    let q_slots = unsafe { candidate_slots.add(q * depth) };
    let q_out = unsafe { output.add(q * k * 2) };

    let key = if lane < depth {
        let slot = unsafe { *q_slots.add(lane) };
        if slot == u32::MAX {
            i64::MIN
        } else {
            let mut sum = 0.0f32;
            let mut active = 0u32;
            let mut valid = true;
            for t in 0..toks {
                if unsafe { *q_mask.add(t) } != 0 {
                    active += 1;
                    let m = unsafe { *q_maxima.add(t * depth + lane) };
                    if !m.is_finite() {
                        valid = false;
                        break;
                    }
                    sum += m;
                }
            }
            if active > 0 && valid && sum.is_finite() {
                ((score_order(sum) as i64) << 32) | (u32::MAX - slot) as i64
            } else {
                i64::MIN
            }
        }
    } else {
        i64::MIN
    };

    unsafe { *shared.add(lane) = key };
    thread::sync_threads();
    unsafe { bitonic_sort_256(shared, lane) };

    if lane < k {
        let sorted_key = unsafe { *shared.add(lane) };
        let score = key_score(sorted_key);
        if sorted_key != i64::MIN && score.is_finite() {
            let slot = (u32::MAX - sorted_key as u32) as usize;
            let pid = if document_ids.is_null() {
                slot as i64
            } else {
                unsafe { *document_ids.add(slot) }
            };
            unsafe {
                *q_out.add(lane * 2) = pid;
                *q_out.add(lane * 2 + 1) = i64::from(score.to_bits());
            }
        } else {
            unsafe {
                *q_out.add(lane * 2) = -1;
                *q_out.add(lane * 2 + 1) = 0;
            }
        }
    }
}

/// Element-wise max across shard token maxima before summing over query tokens.
#[kernel]
pub unsafe fn xtr_combine_refine_maxima(dst: *mut f32, src: *const f32, len: u64) {
    let i = thread::index_1d().get();
    if (i as u64) < len {
        unsafe {
            let a = *dst.add(i);
            let b = *src.add(i);
            *dst.add(i) = a.max(b);
        }
    }
}

/// Sum per-token maxima (token-major `[t * refine_depth + cand]`) over active
/// query tokens and emit sortable `(score, !slot)` keys (used when `refine_depth > 256`).
#[kernel]
pub unsafe fn xtr_reduce_refine_maxima(
    token_maxima: *const f32,
    token_mask: *const u8,
    candidate_slots: *const u32,
    out_keys: *mut i64,
    refine_depth: u32,
    tokens: u32,
) {
    let cand = thread::index_1d().get();
    let depth = refine_depth as usize;
    if cand >= depth {
        return;
    }
    let slot = unsafe { *candidate_slots.add(cand) };
    if slot == u32::MAX {
        unsafe { *out_keys.add(cand) = i64::MIN };
        return;
    }
    let mut sum = 0.0f32;
    let mut active = 0u32;
    let mut valid = true;
    for t in 0..tokens as usize {
        if unsafe { *token_mask.add(t) } != 0 {
            active += 1;
            let m = unsafe { *token_maxima.add(t * depth + cand) };
            if !m.is_finite() {
                valid = false;
                break;
            }
            sum += m;
        }
    }
    unsafe {
        *out_keys.add(cand) = if active > 0 && valid && sum.is_finite() {
            ((score_order(sum) as i64) << 32) | (u32::MAX - slot) as i64
        } else {
            i64::MIN
        };
    }
}

/// Accumulate a token tile of Stage-2 maxima (token-major `[t * refine_depth + cand]`)
/// into per-candidate running sums for VRAM-constrained tiled execution.
#[kernel]
pub unsafe fn xtr_accumulate_refine_tile(
    tile_maxima: *const f32,
    tile_mask: *const u8,
    totals: *mut f32,
    active_counts: *mut u32,
    refine_depth: u32,
    tile_tokens: u32,
    reset: u32,
) {
    let cand = thread::index_1d().get();
    let depth = refine_depth as usize;
    if cand >= depth {
        return;
    }
    let mut sum = if reset != 0 {
        0.0f32
    } else {
        unsafe { *totals.add(cand) }
    };
    let mut count = if reset != 0 {
        0u32
    } else {
        unsafe { *active_counts.add(cand) }
    };
    for t in 0..tile_tokens as usize {
        if unsafe { *tile_mask.add(t) } != 0 {
            count += 1;
            let m = unsafe { *tile_maxima.add(t * depth + cand) };
            if m.is_finite() && sum.is_finite() {
                sum += m;
            } else {
                sum = f32::NEG_INFINITY;
            }
        }
    }
    unsafe {
        *totals.add(cand) = sum;
        *active_counts.add(cand) = count;
    }
}

/// Pack accumulated Stage-2 candidate totals into sortable `(score, !slot)` keys.
#[kernel]
pub unsafe fn xtr_pack_refine_keys(
    totals: *const f32,
    active_counts: *const u32,
    candidate_slots: *const u32,
    out_keys: *mut i64,
    refine_depth: u32,
) {
    let cand = thread::index_1d().get();
    if cand >= refine_depth as usize {
        return;
    }
    let slot = unsafe { *candidate_slots.add(cand) };
    let sum = unsafe { *totals.add(cand) };
    let count = unsafe { *active_counts.add(cand) };
    unsafe {
        *out_keys.add(cand) = if slot != u32::MAX && count > 0 && sum.is_finite() {
            ((score_order(sum) as i64) << 32) | (u32::MAX - slot) as i64
        } else {
            i64::MIN
        };
    }
}

#[inline(always)]
fn compare_key(key: i64, other: i64, lane: usize, width: usize, stride: usize) -> i64 {
    if (lane & width == 0) == (lane & stride == 0) {
        key.max(other)
    } else {
        key.min(other)
    }
}

#[inline(always)]
fn warp_key_step(key: i64, lane: usize, width: usize, stride: usize) -> i64 {
    let hi = warp::shuffle_xor((key >> 32) as u32, stride as u32);
    let lo = warp::shuffle_xor(key as u32, stride as u32);
    compare_key(key, ((hi as i64) << 32) | lo as i64, lane, width, stride)
}

/// Bitonic sort of 256-key tiles directly over pre-packed `(score, !slot)` keys.
/// Compatible with `xtr_merge_centroid_prefixes` and `xtr_write_search_results`.
#[kernel]
pub unsafe fn xtr_sort_refine_tiles(keys: *const i64, output: *mut i64, count: u32, keep: u32) {
    static mut KEYS: SharedArray<i64, TILE> = SharedArray::UNINIT;
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut KEYS) };
    let block = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let index = block * TILE + lane;
    let mut key = if index < count as usize {
        unsafe { *keys.add(index) }
    } else {
        i64::MIN
    };

    let mut width = 2;
    while width <= TILE {
        let mut stride = width / 2;
        while stride >= 32 {
            unsafe { *shared.add(lane) = key };
            thread::sync_threads();
            let partner = unsafe { *shared.add(lane ^ stride) };
            thread::sync_threads();
            key = compare_key(key, partner, lane, width, stride);
            stride /= 2;
        }
        if width >= 32 {
            key = warp_key_step(key, lane, width, 16);
        }
        if width >= 16 {
            key = warp_key_step(key, lane, width, 8);
        }
        if width >= 8 {
            key = warp_key_step(key, lane, width, 4);
        }
        if width >= 4 {
            key = warp_key_step(key, lane, width, 2);
        }
        key = warp_key_step(key, lane, width, 1);
        width *= 2;
    }
    if lane < keep as usize {
        unsafe { *output.add(block * keep as usize + lane) = key };
    }
}
