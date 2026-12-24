//! Reduce PID-sorted candidate runs with one independent FP32 sum per PID.

use cuda_device::{kernel, thread};

const TOKEN_TILE: usize = 32;

// The exclusive cumulative counts may contain equal values for empty cells.
#[inline(always)]
unsafe fn token_for_row(
    row: u64,
    ends: *const i64,
    cell_tokens: *const i64,
    cells: u32,
    nprobe: u32,
) -> usize {
    let mut lo = 0usize;
    let mut hi = cells as usize;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if unsafe { *ends.add(mid) } as u64 <= row {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo >= cells as usize {
        return usize::MAX;
    }
    if cell_tokens.is_null() {
        lo / nprobe as usize
    } else {
        unsafe { *cell_tokens.add(lo) as usize }
    }
}

// Map finite FP32 scores to signed integer order, with a descending secondary
// key for the ascending PID position. This keeps top-k ties deterministic
// without packing the passage ID or perturbing its score.
#[inline(always)]
fn rank_key(score: f32, position: u32) -> i64 {
    let bits = if score == 0.0 {
        0
    } else {
        score.to_bits() as i32
    };
    let ordered = if bits < 0 { bits ^ 0x7fff_ffff } else { bits };
    ((ordered as i64) << 32) | (u32::MAX - position) as i64
}

#[inline(always)]
unsafe fn reduce_pid_runs(
    position: usize,
    sorted_pids: *const i64,
    sorted_rows: *const i64,
    scores: *const f32,
    cell_ends: *const i64,
    cell_tokens: *const i64,
    mse: *const f32,
    sum_mse: *const f32,
    output: *mut i64,
    rows: u32,
    cells: u32,
    nprobe: u32,
    tokens: u32,
) {
    if position >= rows as usize {
        return;
    }
    let pid = unsafe { *sorted_pids.add(position) };
    // Only the first position of a PID run produces a ranked record. A run
    // can span any number of blocks; its head alone owns the sum.
    if pid < 0 || (position > 0 && unsafe { *sorted_pids.add(position - 1) } == pid) {
        unsafe { *output.add(position) = i64::MIN };
        return;
    }
    let mut end = position + 1;
    while end < rows as usize && unsafe { *sorted_pids.add(end) } == pid {
        end += 1;
    }
    let mut delta_sum = 0.0f32;
    let mut token_start = 0usize;
    while token_start < tokens as usize {
        let tile_len = (tokens as usize - token_start).min(TOKEN_TILE);
        let mut maxima = [0.0f32; TOKEN_TILE];
        for sorted_row in position..end {
            let row = unsafe { *sorted_rows.add(sorted_row) } as u64;
            let token = unsafe { token_for_row(row, cell_ends, cell_tokens, cells, nprobe) };
            if token >= token_start && token - token_start < tile_len {
                let delta = unsafe { *scores.add(row as usize) - *mse.add(token) };
                if delta.is_nan() || delta == f32::INFINITY {
                    unsafe { *output.add(position) = i64::MIN };
                    return;
                }
                let maximum = unsafe { maxima.get_unchecked_mut(token - token_start) };
                *maximum = maximum.max(delta);
            }
        }
        for value in maxima {
            delta_sum += value;
        }
        token_start += tile_len;
    }
    let total = unsafe { *sum_mse } + delta_sum;
    let key = if total.is_finite() {
        rank_key(total, position as u32)
    } else {
        i64::MIN
    };
    unsafe { *output.add(position) = key };
}

#[kernel]
pub unsafe fn xtr_reduce_pid_runs(
    sorted_pids: *const i64,
    sorted_rows: *const i64,
    scores: *const f32,
    cell_ends: *const i64,
    mse: *const f32,
    sum_mse: *const f32,
    output: *mut i64,
    rows: u32,
    cells: u32,
    nprobe: u32,
    tokens: u32,
) {
    unsafe {
        reduce_pid_runs(
            thread::index_1d().get(),
            sorted_pids,
            sorted_rows,
            scores,
            cell_ends,
            core::ptr::null(),
            mse,
            sum_mse,
            output,
            rows,
            cells,
            nprobe,
            tokens,
        )
    }
}

#[kernel]
pub unsafe fn xtr_reduce_pid_runs_mapped(
    sorted_pids: *const i64,
    sorted_rows: *const i64,
    scores: *const f32,
    cell_ends: *const i64,
    cell_tokens: *const i64,
    mse: *const f32,
    sum_mse: *const f32,
    output: *mut i64,
    rows: u32,
    cells: u32,
    nprobe: u32,
    tokens: u32,
) {
    unsafe {
        reduce_pid_runs(
            thread::index_1d().get(),
            sorted_pids,
            sorted_rows,
            scores,
            cell_ends,
            cell_tokens,
            mse,
            sum_mse,
            output,
            rows,
            cells,
            nprobe,
            tokens,
        )
    }
}
