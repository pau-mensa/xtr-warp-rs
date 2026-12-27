//! Portable FP32 query-by-centroid dots with tiled shared-memory reuse.

use cuda_device::{SharedArray, float::fma_rn_f32, kernel, thread};

const TILE_K: usize = 32;
const THREADS: usize = 256;

// A block contains eight warps, each spanning 32 contiguous centroid
// columns. A thread owns R query rows and C centroid columns. The centroid
// tile is loaded from contiguous row-major vectors and transposed into
// shared memory, with one padding column to avoid shared bank conflicts.
#[inline(always)]
unsafe fn tiled_dot<const R: usize, const C: usize>(
    queries: *const f32,
    centroids: *const f32,
    output: *mut f32,
    m: usize,
    n: usize,
    dim: usize,
    a_shared: *mut f32,
    b_shared: *mut f32,
) {
    let tile_m = R * 8;
    let tile_n = C * 32;
    let row_start = thread::blockIdx_y() as usize * tile_m;
    let col_start = thread::blockIdx_x() as usize * tile_n;
    let tid = thread::threadIdx_x() as usize;
    let row_lane = tid / 32;
    let col_lane = tid % 32;
    let mut acc = [[0f32; C]; R];
    let mut k_start = 0usize;
    while k_start < dim {
        let mut i = tid;
        while i < tile_m * TILE_K {
            let row = row_start + i / TILE_K;
            let k = k_start + i % TILE_K;
            unsafe {
                *a_shared.add(i) = if row < m && k < dim {
                    *queries.add(row * dim + k)
                } else {
                    0.0
                };
            }
            i += THREADS;
        }
        let mut i = tid;
        while i < tile_n * TILE_K {
            let local_col = i / TILE_K;
            let local_k = i % TILE_K;
            let col = col_start + local_col;
            let k = k_start + local_k;
            unsafe {
                *b_shared.add(local_k * (tile_n + 1) + local_col) = if col < n && k < dim {
                    *centroids.add(col * dim + k)
                } else {
                    0.0
                };
            }
            i += THREADS;
        }
        thread::sync_threads();
        for k in 0..TILE_K {
            for r in 0..R {
                let a = unsafe { *a_shared.add((row_lane + r * 8) * TILE_K + k) };
                for c in 0..C {
                    let b = unsafe { *b_shared.add(k * (tile_n + 1) + col_lane + c * 32) };
                    acc[r][c] = fma_rn_f32(a, b, acc[r][c]);
                }
            }
        }
        thread::sync_threads();
        k_start += TILE_K;
    }
    for r in 0..R {
        let row = row_start + row_lane + r * 8;
        for c in 0..C {
            let col = col_start + col_lane + c * 32;
            if row < m && col < n {
                unsafe { *output.add(row * n + col) = acc[r][c] };
            }
        }
    }
}

macro_rules! dot_kernel {
    ($name:ident, $rows:literal, $cols:literal) => {
        #[kernel]
        pub unsafe fn $name(
            queries: *const f32,
            centroids: *const f32,
            output: *mut f32,
            m: u32,
            n: u32,
            dim: u32,
        ) {
            static mut A: SharedArray<f32, { $rows * 8 * TILE_K }> = SharedArray::UNINIT;
            static mut B: SharedArray<f32, { TILE_K * ($cols * 32 + 1) }> = SharedArray::UNINIT;
            unsafe {
                tiled_dot::<$rows, $cols>(
                    queries,
                    centroids,
                    output,
                    m as usize,
                    n as usize,
                    dim as usize,
                    SharedArray::as_raw_mut_ptr(&raw mut A),
                    SharedArray::as_raw_mut_ptr(&raw mut B),
                );
            }
        }
    };
}

dot_kernel!(xtr_dense_f32_16x32, 2, 1);
dot_kernel!(xtr_dense_f32_32x64, 4, 2);
