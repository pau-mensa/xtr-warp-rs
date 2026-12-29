//! Stage-2 packed exact MaxSim refinement over the shared posting map.

use crate::adaptive_selector::{key_score, score_order};
use crate::residual::{packed_score, score_words, stage_lut};
use crate::search::contains;
use cuda_device::{SharedArray, float::sqrt_rn_f32, kernel, thread, warp};

const WARP: usize = 32;
const WARPS_PER_BLOCK: usize = 8;
const TILE: usize = 256;
const MIN_NORM: f32 = 1e-6;

#[inline(always)]
unsafe fn reconstructed_inv_norm(
    centroids: *const f32,
    residuals: *const u8,
    reordered_weights: *const f32,
    dim_scales: *const f32,
    block_directory: *const u32,
    row_ref: u32,
    dim: usize,
    packed_dim: usize,
    nbits: u32,
) -> f32 {
    let block = (row_ref >> 7) as usize;
    let lane = (row_ref & 127) as usize;
    let phys_row = unsafe { *block_directory.add(block * 2) } as usize + lane;
    let cell = unsafe { *block_directory.add(block * 2 + 1) } as usize;
    let c = unsafe { centroids.add(cell * dim) };
    let r = unsafe { residuals.add(phys_row * packed_dim) };
    let has_scales = !dim_scales.is_null();
    let mut norm_sq = 0.0f32;
    if nbits == 4 {
        for i in 0..packed_dim {
            let byte = unsafe { *r.add(i) };
            let d = 2 * i;
            let s0 = if has_scales { unsafe { *dim_scales.add(d) } } else { 1.0f32 };
            let s1 = if has_scales { unsafe { *dim_scales.add(d + 1) } } else { 1.0f32 };
            let v0 = unsafe { *c.add(d) + s0 * *reordered_weights.add((byte >> 4) as usize) };
            let v1 =
                unsafe { *c.add(d + 1) + s1 * *reordered_weights.add((byte & 0x0f) as usize) };
            norm_sq += v0 * v0 + v1 * v1;
        }
    } else if nbits == 2 {
        for i in 0..packed_dim {
            let byte = unsafe { *r.add(i) };
            let d = 4 * i;
            let s0 = if has_scales { unsafe { *dim_scales.add(d) } } else { 1.0f32 };
            let s1 = if has_scales { unsafe { *dim_scales.add(d + 1) } } else { 1.0f32 };
            let s2 = if has_scales { unsafe { *dim_scales.add(d + 2) } } else { 1.0f32 };
            let s3 = if has_scales { unsafe { *dim_scales.add(d + 3) } } else { 1.0f32 };
            let v0 = unsafe { *c.add(d) + s0 * *reordered_weights.add((byte >> 6) as usize) };
            let v1 = unsafe {
                *c.add(d + 1) + s1 * *reordered_weights.add(((byte >> 4) & 3) as usize)
            };
            let v2 = unsafe {
                *c.add(d + 2) + s2 * *reordered_weights.add(((byte >> 2) & 3) as usize)
            };
            let v3 = unsafe { *c.add(d + 3) + s3 * *reordered_weights.add((byte & 3) as usize) };
            norm_sq += v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
        }
    } else {
        for i in 0..packed_dim {
            let byte = unsafe { *r.add(i) };
            let d = 8 * i;
            for bit in 0..8usize {
                let code = ((byte >> (7 - bit)) & 1) as usize;
                let s = if has_scales {
                    unsafe { *dim_scales.add(d + bit) }
                } else {
                    1.0f32
                };
                let v = unsafe { *c.add(d + bit) + s * *reordered_weights.add(code) };
                norm_sq += v * v;
            }
        }
    }
    let norm = sqrt_rn_f32(norm_sq);
    if norm < MIN_NORM || !norm.is_finite() {
        1.0
    } else {
        1.0 / norm
    }
}

/// Sample exact inverse norms for auto-ranging `[scale_min, scale_max]`.
#[kernel]
pub unsafe fn xtr_posting_inv_norms_sample(
    centroids: *const f32,
    residuals: *const u8,
    reordered_weights: *const f32,
    dim_scales: *const f32,
    block_directory: *const u32,
    refs: *const u32,
    sample_indices: *const u32,
    output: *mut f32,
    count: u32,
    dim: u32,
    packed_dim: u32,
    nbits: u32,
) {
    let i = thread::index_1d().get();
    if i < count as usize {
        let pos = unsafe { *sample_indices.add(i) } as usize;
        let row_ref = unsafe { *refs.add(pos) };
        let inv = unsafe {
            reconstructed_inv_norm(
                centroids,
                residuals,
                reordered_weights,
                dim_scales,
                block_directory,
                row_ref,
                dim as usize,
                packed_dim as usize,
                nbits,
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
    dim_scales: *const f32,
    block_directory: *const u32,
    refs: *const u32,
    output_scales: *mut u8,
    offset: u32,
    count: u32,
    dim: u32,
    packed_dim: u32,
    nbits: u32,
    scale_min: f32,
    scale_step: f32,
) {
    let i = thread::index_1d().get();
    if i < count as usize {
        let pos = offset as usize + i;
        let row_ref = unsafe { *refs.add(pos) };
        let inv = unsafe {
            reconstructed_inv_norm(
                centroids,
                residuals,
                reordered_weights,
                dim_scales,
                block_directory,
                row_ref,
                dim as usize,
                packed_dim as usize,
                nbits,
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

// One block scores up to 8 candidate documents (one warp per candidate) for
// a single query token, staging the query token LUT in shared memory when
// specialized for D=96 or D=128.
#[inline(always)]
unsafe fn refine_block<const NBITS: u8, const USE_WORDS: bool>(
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
    candidate_slots: *const u32,
    token_maxima: *mut f32,
    token: usize,
    tokens: usize,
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
            unsafe { *token_maxima.add(cand * tokens + token) = f32::NEG_INFINITY };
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
        let sim = if is_cap {
            let g_ic = c_score - q_alpha * unsafe { *centroid_alphas.add(cell) };
            let tan_dot = if USE_WORDS {
                unsafe { score_words::<NBITS>(lut, packed, packed_dim, g_ic) }
            } else {
                unsafe { packed_score::<NBITS>(lut, packed, packed_dim, g_ic) }
            };
            let alpha_j = alpha_min + (unsafe { *cap_scales.add(phys_row * 2) } as f32) * alpha_step;
            let s_j =
                scale_min + (unsafe { *cap_scales.add(phys_row * 2 + 1) } as f32) * scale_step;
            q_alpha * alpha_j + s_j * tan_dot
        } else {
            let dot = if USE_WORDS {
                unsafe { score_words::<NBITS>(lut, packed, packed_dim, c_score) }
            } else {
                unsafe { packed_score::<NBITS>(lut, packed, packed_dim, c_score) }
            };
            let scale = scale_min + (unsafe { *inv_norm_scales.add(pos) } as f32) * scale_step;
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
        unsafe { *token_maxima.add(cand * tokens + token) = best };
    }
}

macro_rules! refine_shared_kernel {
    ($name:ident, $bits:literal, $packed_dim:literal, $lut_len:literal, $use_words:literal) => {
        #[kernel]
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
            _packed_dim: u32,
            scale_min: f32,
            scale_step: f32,
            alpha_min: f32,
            alpha_step: f32,
        ) {
            let token = thread::blockIdx_x() as usize;
            let cand_tile = thread::blockIdx_y() as usize;
            if unsafe { *token_mask.add(token) } == 0 {
                return;
            }
            static mut LUT: SharedArray<f32, $lut_len> = SharedArray::UNINIT;
            let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
            unsafe {
                stage_lut(luts, shared, token as u32, $lut_len);
                refine_block::<$bits, $use_words>(
                    residuals,
                    block_directory,
                    doc_offsets,
                    refs,
                    inv_norm_scales,
                    cap_scales,
                    centroid_alphas,
                    query_alphas,
                    dense_scores,
                    shared.cast_const(),
                    candidate_slots,
                    token_maxima,
                    token,
                    tokens as usize,
                    cand_tile,
                    refine_depth as usize,
                    num_centroids as usize,
                    $packed_dim,
                    scale_min,
                    scale_step,
                    alpha_min,
                    alpha_step,
                );
            }
        }
    };
}

macro_rules! refine_generic_kernel {
    ($name:ident, $bits:literal, $lut_stride:literal) => {
        #[kernel]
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
            let token = thread::blockIdx_x() as usize;
            let cand_tile = thread::blockIdx_y() as usize;
            if unsafe { *token_mask.add(token) } == 0 {
                return;
            }
            let dim = packed_dim as usize;
            let lut = unsafe { luts.add(token * dim * $lut_stride) };
            unsafe {
                refine_block::<$bits, false>(
                    residuals,
                    block_directory,
                    doc_offsets,
                    refs,
                    inv_norm_scales,
                    cap_scales,
                    centroid_alphas,
                    query_alphas,
                    dense_scores,
                    lut,
                    candidate_slots,
                    token_maxima,
                    token,
                    tokens as usize,
                    cand_tile,
                    refine_depth as usize,
                    num_centroids as usize,
                    dim,
                    scale_min,
                    scale_step,
                    alpha_min,
                    alpha_step,
                );
            }
        }
    };
}

refine_shared_kernel!(xtr_refine_1bit_d96, 1, 12, 192, false);
refine_shared_kernel!(xtr_refine_1bit_d128, 1, 16, 256, true);
refine_shared_kernel!(xtr_refine_1bit_nib_d96, 4, 12, 384, false);
refine_shared_kernel!(xtr_refine_1bit_nib_d128, 4, 16, 512, true);
refine_shared_kernel!(xtr_refine_2bit_d96, 2, 24, 384, true);
refine_shared_kernel!(xtr_refine_2bit_d128, 2, 32, 512, true);
refine_shared_kernel!(xtr_refine_2bit_nib_d96, 4, 24, 768, true);
refine_shared_kernel!(xtr_refine_2bit_nib_d128, 4, 32, 1024, true);
refine_shared_kernel!(xtr_refine_4bit_d96, 4, 48, 1536, true);
refine_shared_kernel!(xtr_refine_4bit_d128, 4, 64, 2048, true);
refine_generic_kernel!(xtr_refine_1bit_generic, 1, 16);
refine_generic_kernel!(xtr_refine_2bit_generic, 2, 16);
refine_generic_kernel!(xtr_refine_4bit_generic, 4, 32);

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

/// Sum per-token maxima over active query tokens and emit sortable `(score, !slot)` keys.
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
    if cand >= refine_depth as usize {
        return;
    }
    let slot = unsafe { *candidate_slots.add(cand) };
    if slot == u32::MAX {
        unsafe { *out_keys.add(cand) = i64::MIN };
        return;
    }
    let row = unsafe { token_maxima.add(cand * tokens as usize) };
    let mut sum = 0.0f32;
    let mut active = 0u32;
    let mut valid = true;
    for t in 0..tokens as usize {
        if unsafe { *token_mask.add(t) } != 0 {
            active += 1;
            let m = unsafe { *row.add(t) };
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

/// Accumulate a token tile of Stage-2 maxima into per-candidate running sums
/// for VRAM-constrained tiled execution.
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
    if cand >= refine_depth as usize {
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
    let row = unsafe { tile_maxima.add(cand * tile_tokens as usize) };
    for t in 0..tile_tokens as usize {
        if unsafe { *tile_mask.add(t) } != 0 {
            count += 1;
            let m = unsafe { *row.add(t) };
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
