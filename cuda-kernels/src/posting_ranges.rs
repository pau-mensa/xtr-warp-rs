//! Convert a microbatch of selected centroid IDs into query-local ranges.

use cuda_device::{SharedArray, kernel, thread};

const LANES: usize = 128;
const TILE_ROWS: i64 = 256;

#[derive(Clone, Copy)]
struct Count {
    rows: i64,
    tiles: i64,
}

impl Count {
    #[inline(always)]
    fn add(self, other: Self) -> Self {
        Self {
            rows: self.rows + other.rows,
            tiles: self.tiles + other.tiles,
        }
    }
}

#[kernel]
pub unsafe fn xtr_prepare_posting_ranges(
    ids: *const i32,
    valid: *const u8,
    centroid_offsets: *const i64,
    begins: *mut i64,
    counts: *mut i64,
    row_offsets: *mut i64,
    tile_ends: *mut i64,
    totals: *mut i64,
    cells_per_query: u32,
) {
    static mut SCAN: SharedArray<Count, LANES> = SharedArray::UNINIT;
    let scan = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SCAN) };
    let lane = thread::threadIdx_x() as usize;
    let query = thread::blockIdx_x() as usize;
    let cells = cells_per_query as usize;
    let cell_base = query * cells;
    let offset_base = query * (cells + 1);
    let mut running = Count { rows: 0, tiles: 0 };
    if lane == 0 {
        unsafe { *row_offsets.add(offset_base) = 0 };
    }
    for start in (0..cells).step_by(LANES) {
        let local = start + lane;
        let mut count = 0;
        if local < cells {
            let cell = cell_base + local;
            let begin = unsafe {
                if *valid.add(cell) != 0 {
                    let id = *ids.add(cell) as usize;
                    let begin = *centroid_offsets.add(id);
                    count = *centroid_offsets.add(id + 1) - begin;
                    begin
                } else {
                    0
                }
            };
            unsafe {
                *begins.add(cell) = begin;
                *counts.add(cell) = count;
            }
        }
        let tiles = count / TILE_ROWS + i64::from(count % TILE_ROWS != 0);
        unsafe { *scan.add(lane) = Count { rows: count, tiles } };
        thread::sync_threads();

        // Each read phase finishes before any lane changes the shared scan.
        let mut step = 1;
        while step < LANES {
            let mut value = unsafe { *scan.add(lane) };
            if lane >= step {
                value = value.add(unsafe { *scan.add(lane - step) });
            }
            thread::sync_threads();
            unsafe { *scan.add(lane) = value };
            thread::sync_threads();
            step *= 2;
        }
        if local < cells {
            let end = running.add(unsafe { *scan.add(lane) });
            unsafe {
                *row_offsets.add(offset_base + local + 1) = end.rows;
                *tile_ends.add(cell_base + local) = end.tiles;
            }
        }
        running = running.add(unsafe { *scan.add(LANES - 1) });
        thread::sync_threads();
    }
    if lane == 0 {
        unsafe { *totals.add(query) = running.rows };
    }
}
