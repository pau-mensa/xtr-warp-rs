//! Tensor Core centroid assignment with a tile-local FP16 argmax.

use cuda_device::{SharedArray, kernel, mma_frag, thread, warp, wmma::mma_m16n8k16_f32_f16};

const WARP: usize = 32;
const THREADS: usize = 256;
const WARPS: usize = THREADS / WARP;
const QUERY_ROWS: usize = mma_frag::ACC_ROWS;
const CENTROID_COLS: usize = WARPS * mma_frag::ACC_COLS;
const K_TILE: usize = 16;
const K_PAIRS: usize = K_TILE / 2;

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    score: f32,
    id: u32,
}

const MISSING: Candidate = Candidate {
    score: f32::NEG_INFINITY,
    id: u32::MAX,
};

#[inline(always)]
fn better(left: Candidate, right: Candidate) -> Candidate {
    if right.score > left.score
        || (right.score.is_nan() && !left.score.is_nan())
        || ((right.score == left.score || (right.score.is_nan() && left.score.is_nan()))
            && right.id < left.id)
    {
        right
    } else {
        left
    }
}

#[inline(always)]
fn reduce(candidate: Candidate, delta: u32) -> Candidate {
    better(
        candidate,
        Candidate {
            score: warp::shuffle_down_f32(candidate.score, delta),
            id: warp::shuffle_down(candidate.id, delta),
        },
    )
}

#[inline(always)]
fn rounded_candidate(score: f32, id: usize, count: usize) -> Candidate {
    if id < count {
        Candidate {
            score: score as f16 as f32,
            id: id as u32,
        }
    } else {
        MISSING
    }
}

#[inline(always)]
unsafe fn load_pair(matrix: *const u16, row: usize, limit: usize, dim: usize, k: usize) -> u32 {
    if row < limit && k < dim {
        let start = unsafe { matrix.add(row * dim + k) };
        let lo = u32::from(unsafe { *start });
        let hi = if k + 1 < dim {
            u32::from(unsafe { *start.add(1) })
        } else {
            0
        };
        lo | (hi << 16)
    } else {
        0
    }
}

/// One block produces one candidate per query row for 64 centroids. Each
/// warp multiplies 16 query rows by eight of those centroids in FP32.
#[kernel]
pub unsafe fn xtr_assign_centroid_tiles(
    embeddings: *const u16,
    centroids: *const u16,
    output: *mut Candidate,
    rows: u32,
    dim: u32,
    count: u32,
    tiles: u32,
) {
    static mut QUERIES: SharedArray<u32, { QUERY_ROWS * K_PAIRS }> = SharedArray::UNINIT;
    static mut CENTROIDS: SharedArray<u32, { CENTROID_COLS * K_PAIRS }> = SharedArray::UNINIT;
    static mut WINNERS: SharedArray<Candidate, { QUERY_ROWS * WARPS }> = SharedArray::UNINIT;

    let tid = thread::threadIdx_x() as usize;
    let lane = tid % WARP;
    let warp_id = tid / WARP;
    let group = lane / 4;
    let pair = lane % 4;
    let tile = thread::blockIdx_y() as usize;
    let query_start = thread::blockIdx_x() as usize * QUERY_ROWS;
    let centroid_start = tile * CENTROID_COLS;
    let dim = dim as usize;
    let queries = unsafe { SharedArray::as_raw_mut_ptr(&raw mut QUERIES) };
    let centers = unsafe { SharedArray::as_raw_mut_ptr(&raw mut CENTROIDS) };
    let winners = unsafe { SharedArray::as_raw_mut_ptr(&raw mut WINNERS) };
    let mut acc = [0f32; 4];

    let mut k = 0usize;
    while k < dim {
        if tid < QUERY_ROWS * K_PAIRS {
            unsafe {
                *queries.add(tid) = load_pair(
                    embeddings,
                    query_start + tid / K_PAIRS,
                    rows as usize,
                    dim,
                    k + 2 * (tid % K_PAIRS),
                );
            }
        }
        let mut i = tid;
        while i < CENTROID_COLS * K_PAIRS {
            unsafe {
                *centers.add(i) = load_pair(
                    centroids,
                    centroid_start + i / K_PAIRS,
                    count as usize,
                    dim,
                    k + 2 * (i % K_PAIRS),
                );
            }
            i += THREADS;
        }
        thread::sync_threads();
        let a = group * K_PAIRS + pair;
        let b = (warp_id * mma_frag::ACC_COLS + group) * K_PAIRS + pair;
        unsafe {
            acc = mma_m16n8k16_f32_f16(
                acc,
                [
                    *queries.add(a),
                    *queries.add(a + 8 * K_PAIRS),
                    *queries.add(a + 4),
                    *queries.add(a + 8 * K_PAIRS + 4),
                ],
                [*centers.add(b), *centers.add(b + 4)],
            );
        }
        thread::sync_threads();
        k += K_TILE;
    }

    for j in [0, 2] {
        let (row, col) = mma_frag::acc_coords(lane, j);
        let id = centroid_start + warp_id * mma_frag::ACC_COLS + col;
        let candidate = better(
            rounded_candidate(acc[j], id, count as usize),
            rounded_candidate(acc[j + 1], id + 1, count as usize),
        );
        let candidate = reduce(reduce(candidate, 2), 1);
        if pair == 0 {
            unsafe { *winners.add(row * WARPS + warp_id) = candidate };
        }
    }
    thread::sync_threads();

    if tid < QUERY_ROWS && query_start + tid < rows as usize {
        let mut best = MISSING;
        for warp_id in 0..WARPS {
            best = better(best, unsafe { *winners.add(tid * WARPS + warp_id) });
        }
        unsafe { *output.add((query_start + tid) * tiles as usize + tile) = best };
    }
}

/// A warp reduces the tile winners for each row and writes its exact ID.
#[kernel]
pub unsafe fn xtr_assign_centroid_finish(
    partial: *const Candidate,
    output: *mut i64,
    rows: u32,
    tiles: u32,
) {
    let tid = thread::threadIdx_x() as usize;
    let row = thread::blockIdx_x() as usize * (thread::blockDim_x() as usize / WARP) + tid / WARP;
    if row >= rows as usize {
        return;
    }
    let lane = tid % WARP;
    let entries = unsafe { partial.add(row * tiles as usize) };
    let mut best = MISSING;
    let mut tile = lane;
    while tile < tiles as usize {
        best = better(best, unsafe { *entries.add(tile) });
        tile += WARP;
    }
    let best = reduce(reduce(reduce(reduce(reduce(best, 16), 8), 4), 2), 1);
    if lane == 0 {
        unsafe { *output.add(row) = i64::from(best.id) };
    }
}
