//! Score contiguous posting tiles directly from raw packed residual bytes.

use cuda_device::{SharedArray, kernel, thread, warp};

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
    if NBITS == 2 {
        unsafe { byte_score_2bit(lut, byte, i) }
    } else {
        unsafe { byte_score_4bit(lut, byte, i) }
    }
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
        let mut sum = 0.0;
        for i in 0..packed_dim {
            sum += unsafe { byte_score::<NBITS>(lut, *row.add(i), i) };
        }
        unsafe { *output.add(tile.output_row as usize + tid) = tile.centroid_score + sum };
    }
}

#[inline(always)]
unsafe fn stage_lut(global: *const f32, shared: *mut f32, token: u32, len: usize) {
    let src = unsafe { global.add(token as usize * len) };
    let mut i = thread::threadIdx_x() as usize;
    while i < len {
        unsafe { *shared.add(i) = *src.add(i) };
        i += thread::blockDim_x() as usize;
    }
    thread::sync_threads();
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
