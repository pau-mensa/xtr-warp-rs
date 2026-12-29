//! Score contiguous posting tiles directly from raw packed residual bytes.

use crate::search::{document_slot, keep_delta};
use cuda_device::{SharedArray, kernel, thread, warp};

#[kernel]
pub unsafe fn xtr_build_query_lut(
    query: *const f32,
    weights: *const f32,
    dim_scales: *const f32,
    lut: *mut f32,
    count: u64,
    dim: u32,
    nbits: u32,
) {
    let i = thread::index_1d().get();
    if (i as u64) < count {
        let buckets = 1usize << nbits;
        let raw = (i % buckets) as u8;
        let bucket = if nbits == 1 {
            raw
        } else if nbits == 2 {
            crate::reverse_2bit(raw)
        } else {
            crate::reverse_4bit(raw)
        };
        let q_idx = i / buckets;
        let scale = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(q_idx % dim as usize) }
        };
        unsafe {
            *lut.add(i) = *query.add(q_idx) * scale * *weights.add(bucket as usize);
        }
    }
}

/// Build a 16-entry nibble-grouped query LUT directly from FP32 queries for
/// `nbits == 1` (4 dims/nibble -> `dim / 4 * 16` floats/token) or `nbits == 2`
/// (2 dims/nibble -> `dim / 2 * 16` floats/token).
#[kernel]
pub unsafe fn xtr_build_query_lut_nibble(
    query: *const f32,
    weights: *const f32,
    dim_scales: *const f32,
    lut: *mut f32,
    num_tokens: u32,
    dim: u32,
    nbits: u32,
) {
    let i = thread::index_1d().get();
    let d = dim as usize;
    let dims_per_nib = (4 / nbits) as usize;
    let nibbles_per_tok = d / dims_per_nib;
    let total = (num_tokens as usize) * nibbles_per_tok * 16;
    if i >= total {
        return;
    }
    let nib = i & 15;
    let nib_idx = i >> 4;
    let tok = nib_idx / nibbles_per_tok;
    let g = nib_idx % nibbles_per_tok;
    let q_row = unsafe { query.add(tok * d) };
    let val = if nbits == 2 {
        let d0 = 2 * g;
        let d1 = d0 + 1;
        let b0 = crate::reverse_2bit((nib >> 2) as u8) as usize;
        let b1 = crate::reverse_2bit((nib & 3) as u8) as usize;
        let s0 = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(d0) }
        };
        let s1 = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(d1) }
        };
        unsafe { *q_row.add(d0) * s0 * *weights.add(b0) + *q_row.add(d1) * s1 * *weights.add(b1) }
    } else {
        let base = 4 * g;
        let b0 = (nib >> 3) & 1;
        let b1 = (nib >> 2) & 1;
        let b2 = (nib >> 1) & 1;
        let b3 = nib & 1;
        let s0 = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(base) }
        };
        let s1 = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(base + 1) }
        };
        let s2 = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(base + 2) }
        };
        let s3 = if dim_scales.is_null() {
            1.0f32
        } else {
            unsafe { *dim_scales.add(base + 3) }
        };
        unsafe {
            *q_row.add(base) * s0 * *weights.add(b0)
                + *q_row.add(base + 1) * s1 * *weights.add(b1)
                + *q_row.add(base + 2) * s2 * *weights.add(b2)
                + *q_row.add(base + 3) * s3 * *weights.add(b3)
        }
    };
    unsafe { *lut.add(i) = val };
}

// Keep this layout in sync with the host's ScoreTile (32 bytes, 8-byte alignment).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct ScoreTile {
    source_row: u64,
    output_row: u64,
    count: u32,
    token: u32,
    centroid_score: f32,
    padding: u32,
}

#[inline(always)]
unsafe fn byte_score_1bit(lut: *const f32, byte: u8, i: usize) -> f32 {
    let table = unsafe { lut.add(i * 16) };
    unsafe {
        *table.add((byte >> 7) as usize)
            + *table.add(2 + ((byte >> 6) & 1) as usize)
            + *table.add(4 + ((byte >> 5) & 1) as usize)
            + *table.add(6 + ((byte >> 4) & 1) as usize)
            + *table.add(8 + ((byte >> 3) & 1) as usize)
            + *table.add(10 + ((byte >> 2) & 1) as usize)
            + *table.add(12 + ((byte >> 1) & 1) as usize)
            + *table.add(14 + (byte & 1) as usize)
    }
}

#[inline(always)]
unsafe fn byte_score_2bit(lut: *const f32, byte: u8, i: usize) -> f32 {
    let table = unsafe { lut.add(i * 16) };
    unsafe {
        *table.add((byte >> 6) as usize)
            + *table.add(4 + ((byte >> 4) & 3) as usize)
            + *table.add(8 + ((byte >> 2) & 3) as usize)
            + *table.add(12 + (byte & 3) as usize)
    }
}

#[inline(always)]
unsafe fn byte_score_4bit(lut: *const f32, byte: u8, i: usize) -> f32 {
    let table = unsafe { lut.add(i * 32) };
    unsafe { *table.add((byte >> 4) as usize) + *table.add(16 + (byte & 15) as usize) }
}

#[inline(always)]
unsafe fn byte_score<const NBITS: u8>(lut: *const f32, byte: u8, i: usize) -> f32 {
    if NBITS == 1 {
        unsafe { byte_score_1bit(lut, byte, i) }
    } else if NBITS == 2 {
        unsafe { byte_score_2bit(lut, byte, i) }
    } else {
        unsafe { byte_score_4bit(lut, byte, i) }
    }
}

#[inline(always)]
pub(crate) unsafe fn packed_score<const NBITS: u8>(
    lut: *const f32,
    row: *const u8,
    packed_dim: usize,
    centroid_score: f32,
) -> f32 {
    let mut sum = 0.0;
    for i in 0..packed_dim {
        sum += unsafe { byte_score::<NBITS>(lut, *row.add(i), i) };
    }
    centroid_score + sum
}

// Every block owns a tile of at most 256 source rows and a disjoint output
// segment. The LUT is already arranged in raw-code order by the host.
#[inline(always)]
unsafe fn score_thread<const NBITS: u8>(
    residuals: *const u8,
    lut: *const f32,
    output: *mut f32,
    tile: ScoreTile,
    packed_dim: usize,
) {
    let tid = thread::threadIdx_x() as usize;
    if tid < tile.count as usize {
        let row = unsafe { residuals.add((tile.source_row as usize + tid) * packed_dim) };
        unsafe {
            *output.add(tile.output_row as usize + tid) =
                packed_score::<NBITS>(lut, row, packed_dim, tile.centroid_score);
        }
    }
}

#[inline(always)]
pub(crate) unsafe fn stage_lut(global: *const f32, shared: *mut f32, token: u32, len: usize) {
    let src = unsafe { global.add(token as usize * len) };
    let mut i = thread::threadIdx_x() as usize;
    while i < len {
        unsafe { *shared.add(i) = *src.add(i) };
        i += thread::blockDim_x() as usize;
    }
    thread::sync_threads();
}

#[kernel]
pub unsafe fn xtr_score_1bit_d128(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    _packed_dim: u32,
) {
    static mut LUT: SharedArray<f32, 256> = SharedArray::UNINIT;
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
    unsafe {
        stage_lut(luts, shared, tile.token, 256);
        score_thread::<1>(residuals, shared, output, tile, 16);
    }
}

#[kernel]
pub unsafe fn xtr_score_2bit_d128(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    _packed_dim: u32,
) {
    static mut LUT: SharedArray<f32, 512> = SharedArray::UNINIT;
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
    unsafe {
        stage_lut(luts, shared, tile.token, 512);
        score_thread::<2>(residuals, shared, output, tile, 32);
    }
}

#[kernel]
pub unsafe fn xtr_score_4bit_d128(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    _packed_dim: u32,
) {
    static mut LUT: SharedArray<f32, 2048> = SharedArray::UNINIT;
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
    unsafe {
        stage_lut(luts, shared, tile.token, 2048);
        score_thread::<4>(residuals, shared, output, tile, 64);
    }
}

// The portable fallback avoids a dimension-dependent shared allocation.
#[kernel]
pub unsafe fn xtr_score_1bit_generic(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    packed_dim: u32,
) {
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let dim = packed_dim as usize;
    let lut = unsafe { luts.add(tile.token as usize * dim * 16) };
    unsafe { score_thread::<1>(residuals, lut, output, tile, dim) };
}

#[kernel]
pub unsafe fn xtr_score_2bit_generic(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    packed_dim: u32,
) {
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let dim = packed_dim as usize;
    let lut = unsafe { luts.add(tile.token as usize * dim * 16) };
    unsafe { score_thread::<2>(residuals, lut, output, tile, dim) };
}

#[kernel]
pub unsafe fn xtr_score_4bit_generic(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    packed_dim: u32,
) {
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let dim = packed_dim as usize;
    let lut = unsafe { luts.add(tile.token as usize * dim * 32) };
    unsafe { score_thread::<4>(residuals, lut, output, tile, dim) };
}

// At D=128 one lane handles one 2-bit packed byte or two 4-bit packed bytes.
// A warp scores several rows, reusing the block's cooperatively loaded LUT.
#[inline(always)]
unsafe fn score_warp_d128<const NBITS: u8>(
    residuals: *const u8,
    lut: *const f32,
    output: *mut f32,
    tile: ScoreTile,
) {
    let tid = thread::threadIdx_x() as usize;
    let lane = tid % 32;
    let mut row = tid / 32;
    let packed_dim = 16 * NBITS as usize;
    while row < tile.count as usize {
        let packed = unsafe { residuals.add((tile.source_row as usize + row) * packed_dim) };
        let mut score = unsafe { byte_score::<NBITS>(lut, *packed.add(lane), lane) };
        if NBITS == 4 {
            score += unsafe { byte_score::<4>(lut, *packed.add(lane + 32), lane + 32) };
        }
        score += warp::shuffle_down_f32(score, 16);
        score += warp::shuffle_down_f32(score, 8);
        score += warp::shuffle_down_f32(score, 4);
        score += warp::shuffle_down_f32(score, 2);
        score += warp::shuffle_down_f32(score, 1);
        if lane == 0 {
            unsafe { *output.add(tile.output_row as usize + row) = tile.centroid_score + score };
        }
        row += thread::blockDim_x() as usize / 32;
    }
}

#[kernel]
pub unsafe fn xtr_score_2bit_d128_warp(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    _packed_dim: u32,
) {
    static mut LUT: SharedArray<f32, 512> = SharedArray::UNINIT;
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
    unsafe {
        stage_lut(luts, shared, tile.token, 512);
        score_warp_d128::<2>(residuals, shared, output, tile);
    }
}

#[kernel]
pub unsafe fn xtr_score_4bit_d128_warp(
    residuals: *const u8,
    luts: *const f32,
    tiles: *const ScoreTile,
    output: *mut f32,
    _packed_dim: u32,
) {
    static mut LUT: SharedArray<f32, 2048> = SharedArray::UNINIT;
    let tile = unsafe { *tiles.add(thread::blockIdx_x() as usize) };
    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
    unsafe {
        stage_lut(luts, shared, tile.token, 2048);
        score_warp_d128::<4>(residuals, shared, output, tile);
    }
}

// The posting scorer supplies per-cell ranges and their exclusive output
// offsets directly. Map a block to its cell using the cumulative tile counts;
// zero-sized cells are skipped by the upper-bound search.
#[inline(always)]
unsafe fn range_tile(
    begins: *const i64,
    counts: *const i64,
    offsets: *const i64,
    tile_ends: *const i64,
    centroid_scores: *const f32,
    tokens: *const i64,
    num_cells: u32,
    nprobe: u32,
) -> Option<ScoreTile> {
    let block = thread::blockIdx_x() as u64;
    if block >= unsafe { *tile_ends.add(num_cells as usize - 1) } as u64 {
        return None;
    }
    let cell = unsafe { cell_for_tile(tile_ends, 0, num_cells as usize, block) };
    let first_block = if cell == 0 {
        0
    } else {
        (unsafe { *tile_ends.add(cell - 1) }) as u64
    };
    let within = (block - first_block) * 256;
    let remaining = unsafe { *counts.add(cell) } as u64 - within;
    let token = if tokens.is_null() {
        cell as u32 / nprobe
    } else {
        (unsafe { *tokens.add(cell) }) as u32
    };
    Some(ScoreTile {
        source_row: unsafe { *begins.add(cell) } as u64 + within,
        output_row: unsafe { *offsets.add(cell) } as u64 + within,
        count: remaining.min(256) as u32,
        token,
        centroid_score: unsafe { *centroid_scores.add(cell) },
        padding: 0,
    })
}

#[inline(always)]
unsafe fn cell_for_tile(tile_ends: *const i64, mut lo: usize, mut hi: usize, block: u64) -> usize {
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if unsafe { *tile_ends.add(mid) } as u64 <= block {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline(always)]
unsafe fn passage_at(pids: *const u8, row: usize, pid_width: u32) -> i64 {
    if pid_width == 4 {
        (unsafe { *pids.cast::<i32>().add(row) }) as i64
    } else {
        unsafe { *pids.cast::<i64>().add(row) }
    }
}

#[inline(always)]
unsafe fn copy_range_pids(pids: *const u8, output: *mut i64, tile: ScoreTile, pid_width: u32) {
    let tid = thread::threadIdx_x() as usize;
    if tid < tile.count as usize {
        let row = tile.source_row as usize + tid;
        unsafe { *output.add(tile.output_row as usize + tid) = passage_at(pids, row, pid_width) };
    }
}

macro_rules! range_kernel_d128 {
    ($name:ident, $bits:literal, $packed_dim:literal, $lut_len:literal) => {
        #[kernel]
        pub unsafe fn $name(
            residuals: *const u8,
            pids: *const u8,
            luts: *const f32,
            begins: *const i64,
            counts: *const i64,
            offsets: *const i64,
            tile_ends: *const i64,
            centroid_scores: *const f32,
            tokens: *const i64,
            output_scores: *mut f32,
            output_pids: *mut i64,
            num_cells: u32,
            nprobe: u32,
            _packed_width: u32,
            pid_width: u32,
        ) {
            let Some(tile) = (unsafe {
                range_tile(
                    begins,
                    counts,
                    offsets,
                    tile_ends,
                    centroid_scores,
                    tokens,
                    num_cells,
                    nprobe,
                )
            }) else {
                return;
            };
            static mut LUT: SharedArray<f32, $lut_len> = SharedArray::UNINIT;
            let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
            unsafe {
                stage_lut(luts, shared, tile.token, $lut_len);
                score_thread::<$bits>(residuals, shared, output_scores, tile, $packed_dim);
                copy_range_pids(pids, output_pids, tile, pid_width);
            }
        }
    };
}

macro_rules! range_kernel_generic {
    ($name:ident, $bits:literal, $lut_stride:literal) => {
        #[kernel]
        pub unsafe fn $name(
            residuals: *const u8,
            pids: *const u8,
            luts: *const f32,
            begins: *const i64,
            counts: *const i64,
            offsets: *const i64,
            tile_ends: *const i64,
            centroid_scores: *const f32,
            tokens: *const i64,
            output_scores: *mut f32,
            output_pids: *mut i64,
            num_cells: u32,
            nprobe: u32,
            packed_dim: u32,
            pid_width: u32,
        ) {
            let Some(tile) = (unsafe {
                range_tile(
                    begins,
                    counts,
                    offsets,
                    tile_ends,
                    centroid_scores,
                    tokens,
                    num_cells,
                    nprobe,
                )
            }) else {
                return;
            };
            let dim = packed_dim as usize;
            let lut = unsafe { luts.add(tile.token as usize * dim * $lut_stride) };
            unsafe {
                score_thread::<$bits>(residuals, lut, output_scores, tile, dim);
                copy_range_pids(pids, output_pids, tile, pid_width);
            }
        }
    };
}

range_kernel_d128!(xtr_score_ranges_1bit_d128, 1, 16, 256);
range_kernel_d128!(xtr_score_ranges_2bit_d128, 2, 32, 512);
range_kernel_d128!(xtr_score_ranges_4bit_d128, 4, 64, 2048);
range_kernel_generic!(xtr_score_ranges_1bit_generic, 1, 16);
range_kernel_generic!(xtr_score_ranges_2bit_generic, 2, 16);
range_kernel_generic!(xtr_score_ranges_4bit_generic, 4, 32);

// CUDA allocations are aligned. For whole-word rows load eight packed
// bytes at a time, retaining the exact FP32 addition order of packed_score.
#[inline(always)]
pub(crate) unsafe fn score_words<const NBITS: u8>(
    lut: *const f32,
    row: *const u8,
    packed_dim: usize,
    centroid_score: f32,
) -> f32 {
    let mut sum = 0.0;
    for i in 0..packed_dim / 8 {
        let word = unsafe { *row.cast::<u64>().add(i) };
        for j in 0..8 {
            let byte = (word >> (8 * j)) as u8;
            sum += unsafe { byte_score::<NBITS>(lut, byte, 8 * i + j) };
        }
    }
    centroid_score + sum
}

// Scoring accumulates directly into token-major document maxima. Blocks
// stride over CUDA-produced tile counts, so the launch and scratch size
// are independent of the actual number of scored posting rows.
macro_rules! scatter_kernel {
    ($name:ident, $score_bits:literal, $lut_per_byte:literal, $shared_len:literal, $use_words:literal) => {
        #[kernel]
        pub unsafe fn $name(
            residuals: *const u8,
            pids: *const u8,
            luts: *const f32,
            begins: *const i64,
            counts: *const i64,
            tile_ends: *const i64,
            centroid_scores: *const f32,
            mse: *const f32,
            document_ids: *const i64,
            allowed: *const u8,
            maxima: *mut u32,
            token_cell_offsets: *const u32,
            cell_tokens: *const u32,
            cap_scales: *const u8,
            selected_ids: *const i32,
            centroid_alphas: *const f32,
            query_alphas: *const f32,
            first_token: u32,
            tokens: u32,
            nprobe: u32,
            packed_width: u32,
            pid_width: u32,
            first_document: u32,
            documents: u32,
            cell_offset_base: u32,
            token_base: u32,
            alpha_min: f32,
            alpha_step: f32,
            scale_min: f32,
            scale_step: f32,
        ) {
            let documents = documents as usize;
            let adaptive = !token_cell_offsets.is_null();
            let (first, end) = if adaptive {
                let f = (unsafe { *token_cell_offsets.add(first_token as usize) } - cell_offset_base)
                    as usize;
                let e = (unsafe { *token_cell_offsets.add((first_token + tokens) as usize) }
                    - cell_offset_base) as usize;
                (f, e)
            } else {
                let f = first_token as usize * nprobe as usize;
                (f, f + tokens as usize * nprobe as usize)
            };
            if first >= end {
                return;
            }
            let start_tile = if first == 0 {
                0
            } else {
                (unsafe { *tile_ends.add(first - 1) }) as u64
            };
            let end_tile = (unsafe { *tile_ends.add(end - 1) }) as u64;
            let mut tile = start_tile + thread::blockIdx_x() as u64;
            let dim = packed_width as usize;
            let lut_len = dim * $lut_per_byte;
            let lane = thread::threadIdx_x() as usize;
            let is_cap = !cap_scales.is_null();
            while tile < end_tile {
                let cell = unsafe { cell_for_tile(tile_ends, first, end, tile) };
                let begin = if cell == 0 {
                    0
                } else {
                    (unsafe { *tile_ends.add(cell - 1) }) as u64
                };
                let offset = (tile - begin) * 256 + lane as u64;
                let token = if adaptive {
                    (unsafe { *cell_tokens.add(cell) } - token_base) as usize
                } else {
                    cell / nprobe as usize
                };
                let lut = if $shared_len != 0 {
                    static mut LUT: SharedArray<f32, $shared_len> = SharedArray::UNINIT;
                    let shared = unsafe { SharedArray::as_raw_mut_ptr(&raw mut LUT) };
                    unsafe { stage_lut(luts, shared, token as u32, lut_len) };
                    shared.cast_const()
                } else {
                    unsafe { luts.add(token * lut_len) }
                };
                if offset < (unsafe { *counts.add(cell) }) as u64 {
                    let row = unsafe { *begins.add(cell) } as usize + offset as usize;
                    let pid = unsafe { passage_at(pids, row, pid_width) };
                    let slot =
                        unsafe { document_slot(document_ids, first_document, documents, pid) };
                    if slot < documents && (allowed.is_null() || unsafe { *allowed.add(slot) != 0 })
                    {
                        unsafe {
                            let row_ptr = residuals.add(row * dim);
                            let centroid = *centroid_scores.add(cell);
                            let score = if is_cap {
                                let q_alpha = *query_alphas.add(token);
                                let cid = *selected_ids.add(cell) as usize;
                                let g_ic = centroid - q_alpha * *centroid_alphas.add(cid);
                                let tan_dot = if $use_words {
                                    score_words::<$score_bits>(lut, row_ptr, dim, g_ic)
                                } else {
                                    packed_score::<$score_bits>(lut, row_ptr, dim, g_ic)
                                };
                                let alpha_j =
                                    alpha_min + (*cap_scales.add(row * 2) as f32) * alpha_step;
                                let s_j =
                                    scale_min + (*cap_scales.add(row * 2 + 1) as f32) * scale_step;
                                q_alpha * alpha_j + s_j * tan_dot
                            } else if $use_words {
                                score_words::<$score_bits>(lut, row_ptr, dim, centroid)
                            } else {
                                packed_score::<$score_bits>(lut, row_ptr, dim, centroid)
                            };
                            let index = (token - first_token as usize) * documents + slot;
                            keep_delta(maxima.add(index), score, *mse.add(token));
                        }
                    }
                }
                if $shared_len != 0 {
                    thread::sync_threads();
                }
                tile += thread::gridDim_x() as u64;
            }
        }
    };
}

scatter_kernel!(xtr_scatter_1bit_shared, 1, 16, 256, true);
scatter_kernel!(xtr_scatter_1bit_nib_shared, 4, 32, 512, true);
scatter_kernel!(xtr_scatter_1bit_nib_shared_bytes, 4, 32, 512, false);
scatter_kernel!(xtr_scatter_2bit_shared, 2, 16, 512, true);
scatter_kernel!(xtr_scatter_2bit_nib_shared, 4, 32, 1024, true);
scatter_kernel!(xtr_scatter_4bit_shared, 4, 32, 2048, true);
scatter_kernel!(xtr_scatter_1bit_generic, 1, 16, 0, false);
scatter_kernel!(xtr_scatter_2bit_generic, 2, 16, 0, false);
scatter_kernel!(xtr_scatter_4bit_generic, 4, 32, 0, false);
