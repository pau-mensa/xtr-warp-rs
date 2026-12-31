//! Document-level MaxSim and result collection for CUDA search.

use crate::adaptive_selector::{RADIX, key_score};
use crate::native_selector::{TOPK_BUF, bitonic_sort_256, block_topk_keys, pack_score_key};
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{SharedArray, kernel, thread};

const BLOCK: usize = 256;

#[inline(always)]
unsafe fn lower_bound(ids: *const i64, len: usize, pid: i64) -> usize {
    let mut lo = 0;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if unsafe { *ids.add(mid) } < pid {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

#[inline(always)]
pub(crate) unsafe fn contains(ids: *const i64, len: usize, pid: i64) -> bool {
    if len == 0 {
        return false;
    }
    let pos = unsafe { lower_bound(ids, len, pid) };
    pos < len && unsafe { *ids.add(pos) == pid }
}

#[inline(always)]
pub(super) unsafe fn document_slot(ids: *const i64, first: u32, len: usize, pid: i64) -> usize {
    if ids.is_null() {
        let first = first as i64;
        return if pid >= first && pid < first + len as i64 {
            (pid - first) as usize
        } else {
            len
        };
    }
    let pos = unsafe { lower_bound(ids, len, pid) };
    if pos < len && unsafe { *ids.add(pos) == pid } {
        pos
    } else {
        len
    }
}

// Zero marks an absent document/token pair. All present deltas are
// nonnegative, so their unsigned FP32 bits (plus one) preserve their order.
#[inline(always)]
pub(super) unsafe fn keep_delta(target: *mut u32, score: f32, mse: f32) {
    if score.is_finite() {
        let delta = score - mse;
        let key = if delta > 0.0 { delta.to_bits() + 1 } else { 1 };
        let atomic = unsafe { DeviceAtomicU32::from_ptr(target) };
        if atomic.load(AtomicOrdering::Relaxed) < key {
            atomic.fetch_max(key, AtomicOrdering::Relaxed);
        }
    }
}

#[kernel]
pub unsafe fn xtr_mark_allowed_documents(
    allowed: *mut u8,
    document_ids: *const i64,
    first_document: u32,
    documents: u32,
    subset: *const i64,
    count: u64,
) {
    let i = thread::index_1d().get();
    if (i as u64) < count {
        // The uploaded subset is deduplicated.
        let slot = unsafe {
            document_slot(
                document_ids,
                first_document,
                documents as usize,
                *subset.add(i),
            )
        };
        if slot < documents as usize {
            unsafe { *allowed.add(slot) = 1 };
        }
    }
}

#[kernel]
pub unsafe fn xtr_combine_token_maxima(dst: *mut u32, src: *const u32, len: u64) {
    let i = thread::index_1d().get();
    if (i as u64) < len {
        unsafe { *dst.add(i) = (*dst.add(i)).max(*src.add(i)) };
    }
}

#[kernel]
pub unsafe fn xtr_sum_token_maxima(
    deltas: *mut u32,
    mse: *const f32,
    totals: *mut f32,
    documents: u32,
    tokens: u32,
    reset: u32,
    clear_deltas: u32,
) {
    let slot = thread::index_1d().get();
    let docs = documents as usize;
    if slot < docs {
        let mut sum = if reset == 0 {
            unsafe { *totals.add(slot) }
        } else {
            f32::NEG_INFINITY
        };
        for token in 0..tokens as usize {
            let ptr = unsafe { deltas.add(token * docs + slot) };
            let value = unsafe { *ptr };
            if value != 0 {
                if clear_deltas != 0 {
                    unsafe { *ptr = 0 };
                }
                if sum == f32::NEG_INFINITY {
                    sum = 0.0;
                }
                sum += f32::from_bits(value - 1);
            }
        }
        unsafe { *totals.add(slot) = sum };
    } else if slot == docs {
        let mut baseline = if reset == 0 {
            unsafe { *totals.add(docs) }
        } else {
            0.0
        };
        for token in 0..tokens as usize {
            baseline += unsafe { *mse.add(token) };
        }
        unsafe { *totals.add(docs) = baseline };
    }
}

#[kernel]
pub unsafe fn xtr_add_missing_similarity(totals: *mut f32, documents: u32) {
    let slot = thread::index_1d().get();
    if slot < documents as usize {
        unsafe {
            let score = *totals.add(documents as usize) + *totals.add(slot);
            *totals.add(slot) = if score.is_finite() {
                score
            } else {
                f32::NEG_INFINITY
            };
        }
    }
}

/// Fused Stage-1 single-tile document sum + baseline + on-read maxima clearing +
/// per-block exact top-`keep` (`keep <= 256`) emission in rank-major layout
/// `partials[rank * grid + block]`.
///
/// `docs_per_thread` is chosen by the host so `keep * docs_per_thread <= 512`
/// (`R=1` for small corpora, `R=4` for `keep <= 128`, `R=2` for `128 < keep <= 256`).
/// Because every thread's `R` register keys are sorted descending (`k0 >= k1 >= ...`)
/// and all finite keys are unique, at most `keep` threads have `k0 >= lb_key`,
/// guaranteeing `<= keep * R <= 512` surviving keys with zero overflow and zero
/// `totals` global memory traffic.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn xtr_doc_sum_and_block_topk(
    deltas: *mut u32,
    mse: *const f32,
    token_mask: *const u8,
    partials: *mut i64,
    documents: u32,
    tokens: u32,
    keep: u32,
    docs_per_thread: u32,
    clear_deltas: u32,
) {
    static mut BUF: SharedArray<i64, TOPK_BUF> = SharedArray::UNINIT;
    static mut STATE: SharedArray<u32, 2> = SharedArray::UNINIT;
    static mut ACTIVE_TOKS: SharedArray<u16, BLOCK> = SharedArray::UNINIT;

    let buf = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BUF) };
    let state = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STATE) };
    let active_toks = unsafe { SharedArray::as_raw_mut_ptr(&raw mut ACTIVE_TOKS) };

    let docs = documents as usize;
    let toks = tokens as usize;
    let grid = thread::gridDim_x() as usize;
    let bid = thread::blockIdx_x() as usize;
    let lane = thread::threadIdx_x() as usize;
    let keep_usize = keep as usize;
    let r = docs_per_thread as usize;

    // Collect active (non-padded) query tokens once per block so zero-padded
    // rows of `deltas` are never read from DRAM/L2.
    let use_active_list = !token_mask.is_null() && toks <= BLOCK;
    if use_active_list {
        if lane == 0 {
            let mut n = 0usize;
            for t in 0..toks {
                if unsafe { *token_mask.add(t) } != 0 {
                    unsafe { *active_toks.add(n) = t as u16 };
                    n += 1;
                }
            }
            unsafe { *state.add(1) = n as u32 };
        }
        thread::sync_threads();
    }
    let num_active = if use_active_list {
        unsafe { *state.add(1) as usize }
    } else {
        toks
    };

    let mut baseline = 0.0f32;
    for t in 0..toks {
        baseline += unsafe { *mse.add(t) };
    }

    let base_doc = bid * BLOCK * r;

    if r == 1 {
        let slot = base_doc + lane;
        let key = if slot < docs {
            let mut sum = f32::NEG_INFINITY;
            for a in 0..num_active {
                let t = if use_active_list {
                    unsafe { *active_toks.add(a) as usize }
                } else {
                    if !token_mask.is_null() && unsafe { *token_mask.add(a) } == 0 {
                        continue;
                    }
                    a
                };
                let ptr = unsafe { deltas.add(t * docs + slot) };
                let value = unsafe { *ptr };
                if value != 0 {
                    if clear_deltas != 0 {
                        unsafe { *ptr = 0 };
                    }
                    if sum == f32::NEG_INFINITY {
                        sum = 0.0;
                    }
                    sum += f32::from_bits(value - 1);
                }
            }
            let score = baseline + sum;
            if score.is_finite() {
                pack_score_key(score, slot as u32)
            } else {
                i64::MIN
            }
        } else {
            i64::MIN
        };
        unsafe { *buf.add(lane) = key };
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        if lane < keep_usize {
            unsafe { *partials.add(lane * grid + bid) = *buf.add(lane) };
        }
        return;
    }

    if r == 2 {
        let s0 = base_doc + lane;
        let s1 = base_doc + BLOCK + lane;
        let v0 = s0 < docs;
        let v1 = s1 < docs;
        let mut sum0 = f32::NEG_INFINITY;
        let mut sum1 = f32::NEG_INFINITY;
        for a in 0..num_active {
            let t = if use_active_list {
                unsafe { *active_toks.add(a) as usize }
            } else {
                if !token_mask.is_null() && unsafe { *token_mask.add(a) } == 0 {
                    continue;
                }
                a
            };
            let row = unsafe { deltas.add(t * docs) };
            if v0 {
                let p0 = unsafe { row.add(s0) };
                let val0 = unsafe { *p0 };
                if val0 != 0 {
                    if clear_deltas != 0 {
                        unsafe { *p0 = 0 };
                    }
                    if sum0 == f32::NEG_INFINITY {
                        sum0 = 0.0;
                    }
                    sum0 += f32::from_bits(val0 - 1);
                }
            }
            if v1 {
                let p1 = unsafe { row.add(s1) };
                let val1 = unsafe { *p1 };
                if val1 != 0 {
                    if clear_deltas != 0 {
                        unsafe { *p1 = 0 };
                    }
                    if sum1 == f32::NEG_INFINITY {
                        sum1 = 0.0;
                    }
                    sum1 += f32::from_bits(val1 - 1);
                }
            }
        }
        let mut k0 = if v0 {
            let sc = baseline + sum0;
            if sc.is_finite() {
                pack_score_key(sc, s0 as u32)
            } else {
                i64::MIN
            }
        } else {
            i64::MIN
        };
        let mut k1 = if v1 {
            let sc = baseline + sum1;
            if sc.is_finite() {
                pack_score_key(sc, s1 as u32)
            } else {
                i64::MIN
            }
        } else {
            i64::MIN
        };
        if k1 > k0 {
            let tmp = k0;
            k0 = k1;
            k1 = tmp;
        }
        unsafe { *buf.add(lane) = k0 };
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
        let lb_key = unsafe { *buf.add(keep_usize - 1) };
        thread::sync_threads();
        if lane == 0 {
            unsafe { *state = 0 };
        }
        thread::sync_threads();
        if k0 != i64::MIN && k0 >= lb_key {
            let ok1 = k1 != i64::MIN && k1 >= lb_key;
            let pos = unsafe {
                cuda_device::atomic::BlockAtomicU32::from_ptr(state)
                    .fetch_add(1 + u32::from(ok1), AtomicOrdering::Relaxed)
            } as usize;
            if pos < TOPK_BUF {
                unsafe { *buf.add(pos) = k0 };
            }
            if ok1 && pos + 1 < TOPK_BUF {
                unsafe { *buf.add(pos + 1) = k1 };
            }
        }
        thread::sync_threads();
        let pushed = unsafe { *state } as usize;
        if pushed <= BLOCK {
            if lane >= pushed {
                unsafe { *buf.add(lane) = i64::MIN };
            }
            thread::sync_threads();
            unsafe { bitonic_sort_256(buf, lane) };
        } else {
            if lane >= pushed {
                unsafe { *buf.add(lane) = i64::MIN };
            }
            if lane + BLOCK >= pushed {
                unsafe { *buf.add(lane + BLOCK) = i64::MIN };
            }
            thread::sync_threads();
            unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
        }
        if lane < keep_usize {
            unsafe { *partials.add(lane * grid + bid) = *buf.add(lane) };
        }
        return;
    }

    // r == 4 (guaranteed keep <= 128 => at most keep * 4 <= 512 keys >= lb_key).
    let s0 = base_doc + lane;
    let s1 = base_doc + BLOCK + lane;
    let s2 = base_doc + 2 * BLOCK + lane;
    let s3 = base_doc + 3 * BLOCK + lane;
    let v0 = s0 < docs;
    let v1 = s1 < docs;
    let v2 = s2 < docs;
    let v3 = s3 < docs;
    let mut sum0 = f32::NEG_INFINITY;
    let mut sum1 = f32::NEG_INFINITY;
    let mut sum2 = f32::NEG_INFINITY;
    let mut sum3 = f32::NEG_INFINITY;
    for a in 0..num_active {
        let t = if use_active_list {
            unsafe { *active_toks.add(a) as usize }
        } else {
            if !token_mask.is_null() && unsafe { *token_mask.add(a) } == 0 {
                continue;
            }
            a
        };
        let row = unsafe { deltas.add(t * docs) };
        if v0 {
            let p = unsafe { row.add(s0) };
            let val = unsafe { *p };
            if val != 0 {
                if clear_deltas != 0 {
                    unsafe { *p = 0 };
                }
                if sum0 == f32::NEG_INFINITY {
                    sum0 = 0.0;
                }
                sum0 += f32::from_bits(val - 1);
            }
        }
        if v1 {
            let p = unsafe { row.add(s1) };
            let val = unsafe { *p };
            if val != 0 {
                if clear_deltas != 0 {
                    unsafe { *p = 0 };
                }
                if sum1 == f32::NEG_INFINITY {
                    sum1 = 0.0;
                }
                sum1 += f32::from_bits(val - 1);
            }
        }
        if v2 {
            let p = unsafe { row.add(s2) };
            let val = unsafe { *p };
            if val != 0 {
                if clear_deltas != 0 {
                    unsafe { *p = 0 };
                }
                if sum2 == f32::NEG_INFINITY {
                    sum2 = 0.0;
                }
                sum2 += f32::from_bits(val - 1);
            }
        }
        if v3 {
            let p = unsafe { row.add(s3) };
            let val = unsafe { *p };
            if val != 0 {
                if clear_deltas != 0 {
                    unsafe { *p = 0 };
                }
                if sum3 == f32::NEG_INFINITY {
                    sum3 = 0.0;
                }
                sum3 += f32::from_bits(val - 1);
            }
        }
    }
    let pack_opt = |valid: bool, slot: usize, sum: f32| -> i64 {
        if valid {
            let sc = baseline + sum;
            if sc.is_finite() {
                pack_score_key(sc, slot as u32)
            } else {
                i64::MIN
            }
        } else {
            i64::MIN
        }
    };
    let mut k0 = pack_opt(v0, s0, sum0);
    let mut k1 = pack_opt(v1, s1, sum1);
    let mut k2 = pack_opt(v2, s2, sum2);
    let mut k3 = pack_opt(v3, s3, sum3);
    if k1 > k0 {
        let t = k0;
        k0 = k1;
        k1 = t;
    }
    if k3 > k2 {
        let t = k2;
        k2 = k3;
        k3 = t;
    }
    if k2 > k0 {
        let t = k0;
        k0 = k2;
        k2 = t;
    }
    unsafe { *buf.add(lane) = k0 };
    thread::sync_threads();
    unsafe { bitonic_sort_256(buf, lane) };
    let lb_key = unsafe { *buf.add(keep_usize - 1) };
    thread::sync_threads();
    if lane == 0 {
        unsafe { *state = 0 };
    }
    thread::sync_threads();
    if k0 != i64::MIN && k0 >= lb_key {
        let ok1 = k1 != i64::MIN && k1 >= lb_key;
        let ok2 = k2 != i64::MIN && k2 >= lb_key;
        let ok3 = k3 != i64::MIN && k3 >= lb_key;
        let n = 1u32 + u32::from(ok1) + u32::from(ok2) + u32::from(ok3);
        let mut pos = unsafe {
            cuda_device::atomic::BlockAtomicU32::from_ptr(state)
                .fetch_add(n, AtomicOrdering::Relaxed)
        } as usize;
        if pos < TOPK_BUF {
            unsafe { *buf.add(pos) = k0 };
            pos += 1;
        }
        if ok1 && pos < TOPK_BUF {
            unsafe { *buf.add(pos) = k1 };
            pos += 1;
        }
        if ok2 && pos < TOPK_BUF {
            unsafe { *buf.add(pos) = k2 };
            pos += 1;
        }
        if ok3 && pos < TOPK_BUF {
            unsafe { *buf.add(pos) = k3 };
        }
    }
    thread::sync_threads();
    let pushed = unsafe { *state } as usize;
    if pushed <= BLOCK {
        if lane >= pushed {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        thread::sync_threads();
        unsafe { bitonic_sort_256(buf, lane) };
    } else {
        if lane >= pushed {
            unsafe { *buf.add(lane) = i64::MIN };
        }
        if lane + BLOCK >= pushed {
            unsafe { *buf.add(lane + BLOCK) = i64::MIN };
        }
        thread::sync_threads();
        unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
    }
    if lane < keep_usize {
        unsafe { *partials.add(lane * grid + bid) = *buf.add(lane) };
    }
}

/// Fused global top-`candidates` (`candidates <= 256`) reduction over rank-major
/// per-block partials `partials[rank * num_blocks + block]` + parallel tombstone
/// filtering + direct slot or final output emission.
#[kernel]
#[allow(clippy::too_many_arguments)]
pub unsafe fn xtr_finalize_doc_topk(
    partials: *const i64,
    num_blocks: u32,
    candidates: u32,
    document_ids: *const i64,
    deleted: *const i64,
    deleted_count: u64,
    out_slots: *mut u32,
    output: *mut i64,
    limit: u32,
) {
    static mut BUF: SharedArray<i64, TOPK_BUF> = SharedArray::UNINIT;
    static mut COUNTS: SharedArray<u32, RADIX> = SharedArray::UNINIT;
    static mut SAMPLE: SharedArray<u32, RADIX> = SharedArray::UNINIT;
    static mut STATE: SharedArray<u32, 4> = SharedArray::UNINIT;

    let buf = unsafe { SharedArray::as_raw_mut_ptr(&raw mut BUF) };
    let counts = unsafe { SharedArray::as_raw_mut_ptr(&raw mut COUNTS) };
    let sample = unsafe { SharedArray::as_raw_mut_ptr(&raw mut SAMPLE) };
    let state = unsafe { SharedArray::as_raw_mut_ptr(&raw mut STATE) };

    let lane = thread::threadIdx_x() as usize;
    let blocks = num_blocks as usize;
    let cand_usize = candidates as usize;
    let limit_usize = limit as usize;

    if blocks == 1 {
        let key = if lane < cand_usize {
            unsafe { *partials.add(lane) }
        } else {
            i64::MIN
        };
        unsafe { *buf.add(lane) = key };
        thread::sync_threads();
    } else {
        // Pass 1: find a tight lower bound `lb_key` using rank-major prefix.
        let total_keys = blocks * cand_usize;
        if total_keys <= TOPK_BUF {
            let k0 = if lane < total_keys {
                unsafe { *partials.add(lane) }
            } else {
                i64::MIN
            };
            let k1 = if lane + BLOCK < total_keys {
                unsafe { *partials.add(lane + BLOCK) }
            } else {
                i64::MIN
            };
            unsafe {
                *buf.add(lane) = k0;
                *buf.add(lane + BLOCK) = k1;
            }
            thread::sync_threads();
            if total_keys <= BLOCK {
                unsafe { bitonic_sort_256(buf, lane) };
            } else {
                unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
            }
        } else {
            let lb_key = if blocks < cand_usize {
                // Small corpus (fewer blocks than `candidates`): sample the first
                // 512 rank-major entries (top `512 / blocks` ranks of every block).
                unsafe {
                    *buf.add(lane) = *partials.add(lane);
                    *buf.add(lane + BLOCK) = *partials.add(lane + BLOCK);
                }
                thread::sync_threads();
                unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
                let lb = unsafe { *buf.add(cand_usize - 1) };
                thread::sync_threads();
                lb
            } else if blocks <= BLOCK {
                let k = if lane < blocks {
                    unsafe { *partials.add(lane) }
                } else {
                    i64::MIN
                };
                unsafe { *buf.add(lane) = k };
                thread::sync_threads();
                unsafe { bitonic_sort_256(buf, lane) };
                let lb = unsafe { *buf.add(cand_usize - 1) };
                thread::sync_threads();
                lb
            } else if blocks <= TOPK_BUF {
                let k0 = unsafe { *partials.add(lane) };
                let k1 = if lane + BLOCK < blocks {
                    unsafe { *partials.add(lane + BLOCK) }
                } else {
                    i64::MIN
                };
                unsafe {
                    *buf.add(lane) = k0;
                    *buf.add(lane + BLOCK) = k1;
                }
                thread::sync_threads();
                unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
                let lb = unsafe { *buf.add(cand_usize - 1) };
                thread::sync_threads();
                lb
            } else if cand_usize <= 128 {
                let mut best = i64::MIN;
                let mut b = lane;
                while b < blocks {
                    let k = unsafe { *partials.add(b) };
                    if k > best {
                        best = k;
                    }
                    b += BLOCK;
                }
                unsafe { *buf.add(lane) = best };
                thread::sync_threads();
                unsafe { bitonic_sort_256(buf, lane) };
                let lb = unsafe { *buf.add(cand_usize - 1) };
                thread::sync_threads();
                lb
            } else {
                let mut best1 = i64::MIN;
                let mut best2 = i64::MIN;
                let mut b = lane;
                while b < blocks {
                    let k = unsafe { *partials.add(b) };
                    if k > best1 {
                        best2 = best1;
                        best1 = k;
                    } else if k > best2 {
                        best2 = k;
                    }
                    b += BLOCK;
                }
                unsafe {
                    *buf.add(lane) = best1;
                    *buf.add(lane + BLOCK) = best2;
                }
                thread::sync_threads();
                unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
                let lb = unsafe { *buf.add(cand_usize - 1) };
                thread::sync_threads();
                lb
            };

            // Pass 2: column-pruned early-exit scan over sorted per-block columns.
            if lane == 0 {
                unsafe { *state = 0 };
            }
            thread::sync_threads();
            let mut b = lane;
            while b < blocks {
                let k0 = unsafe { *partials.add(b) };
                if k0 != i64::MIN && k0 >= lb_key {
                    let pos0 = unsafe {
                        cuda_device::atomic::BlockAtomicU32::from_ptr(state)
                            .fetch_add(1, AtomicOrdering::Relaxed)
                    } as usize;
                    if pos0 < TOPK_BUF {
                        unsafe { *buf.add(pos0) = k0 };
                    }
                    let mut rank = 1usize;
                    while rank < cand_usize {
                        let kr = unsafe { *partials.add(rank * blocks + b) };
                        if kr == i64::MIN || kr < lb_key {
                            break;
                        }
                        let pos = unsafe {
                            cuda_device::atomic::BlockAtomicU32::from_ptr(state)
                                .fetch_add(1, AtomicOrdering::Relaxed)
                        } as usize;
                        if pos < TOPK_BUF {
                            unsafe { *buf.add(pos) = kr };
                        }
                        rank += 1;
                    }
                }
                b += BLOCK;
            }
            thread::sync_threads();

            let pushed = unsafe { *state } as usize;
            if pushed <= BLOCK {
                if lane >= pushed {
                    unsafe { *buf.add(lane) = i64::MIN };
                }
                thread::sync_threads();
                unsafe { bitonic_sort_256(buf, lane) };
            } else if pushed <= TOPK_BUF {
                if lane >= pushed {
                    unsafe { *buf.add(lane) = i64::MIN };
                }
                if lane + BLOCK >= pushed {
                    unsafe { *buf.add(lane + BLOCK) = i64::MIN };
                }
                thread::sync_threads();
                unsafe { crate::native_selector::bitonic_sort_512(buf, lane) };
            } else {
                unsafe {
                    block_topk_keys(
                        partials,
                        blocks * cand_usize,
                        cand_usize,
                        buf,
                        counts,
                        sample,
                        state,
                    );
                }
            }
        }
    }

    // Parallel tombstone check and prefix compaction across all 256 lanes.
    let key = if lane < cand_usize {
        unsafe { *buf.add(lane) }
    } else {
        i64::MIN
    };
    let score = key_score(key);
    let slot = u32::MAX - key as u32;
    let mut pid = -1i64;
    let live = if key != i64::MIN && score.is_finite() {
        pid = if document_ids.is_null() {
            slot as i64
        } else {
            unsafe { *document_ids.add(slot as usize) }
        };
        !unsafe { contains(deleted, deleted_count as usize, pid) }
    } else {
        false
    };

    // Inclusive scan of `live` flags in `counts[0..256]`.
    unsafe { *counts.add(lane) = u32::from(live) };
    thread::sync_threads();
    let mut step = 1usize;
    while step < BLOCK {
        let mut v = unsafe { *counts.add(lane) };
        if lane >= step {
            v += unsafe { *counts.add(lane - step) };
        }
        thread::sync_threads();
        unsafe { *counts.add(lane) = v };
        thread::sync_threads();
        step *= 2;
    }

    let total_live = unsafe { *counts.add(BLOCK - 1) } as usize;
    let rank = if lane == 0 {
        0usize
    } else {
        (unsafe { *counts.add(lane - 1) }) as usize
    };

    if !out_slots.is_null() {
        if live && rank < limit_usize {
            unsafe { *out_slots.add(rank) = slot };
        }
        if lane >= total_live && lane < limit_usize {
            unsafe { *out_slots.add(lane) = u32::MAX };
        }
    } else {
        if live && rank < limit_usize {
            unsafe {
                *output.add(rank * 2) = pid;
                *output.add(rank * 2 + 1) = i64::from(score.to_bits());
            }
        }
        if lane >= total_live && lane < limit_usize {
            unsafe {
                *output.add(lane * 2) = -1;
                *output.add(lane * 2 + 1) = 0;
            }
        }
    }
}

#[inline(always)]
fn global_key(key: i64, first_document: u32) -> i64 {
    if key == i64::MIN {
        key
    } else {
        key - first_document as i64
    }
}

// Give each key its rank across both sorted prefixes. Keys from the new
// partition have local document slots. Rebase before comparing ties.
#[kernel]
pub unsafe fn xtr_merge_document_prefixes(
    previous: *const i64,
    partition: *const i64,
    output: *mut i64,
    previous_len: u32,
    partition_len: u32,
    keep: u32,
    first_document: u32,
) {
    let index = thread::index_1d().get();
    let previous_len = previous_len as usize;
    let partition_len = partition_len as usize;
    if index >= previous_len + partition_len {
        return;
    }
    let from_previous = index < previous_len;
    let (rank, key, mut upper) = if from_previous {
        (index, unsafe { *previous.add(index) }, partition_len)
    } else {
        let rank = index - previous_len;
        (
            rank,
            global_key(unsafe { *partition.add(rank) }, first_document),
            previous_len,
        )
    };
    let mut lower = 0;
    while lower < upper {
        let middle = lower + (upper - lower) / 2;
        let partner = if from_previous {
            global_key(unsafe { *partition.add(middle) }, first_document)
        } else {
            unsafe { *previous.add(middle) }
        };
        if partner > key || (partner == key && !from_previous) {
            lower = middle + 1;
        } else {
            upper = middle;
        }
    }
    if rank + lower < keep as usize {
        unsafe { *output.add(rank + lower) = key };
    }
}

// Resolve slots to original PIDs and compact the final prefix after applying
// tombstones. Keep the candidate-budget cutoff before tombstone filtering.
#[kernel]
pub unsafe fn xtr_write_search_results(
    keys: *const i64,
    document_ids: *const i64,
    deleted: *const i64,
    output: *mut i64,
    candidates: u32,
    deleted_count: u64,
    top_k: u32,
) {
    if thread::threadIdx_x() != 0 {
        return;
    }
    let mut written = 0;
    for i in 0..candidates as usize {
        let key = unsafe { *keys.add(i) };
        let score = key_score(key);
        if key == i64::MIN || !score.is_finite() || written == top_k as usize {
            break;
        }
        let slot = (u32::MAX - key as u32) as usize;
        let pid = if document_ids.is_null() {
            slot as i64
        } else {
            unsafe { *document_ids.add(slot) }
        };
        if !unsafe { contains(deleted, deleted_count as usize, pid) } {
            unsafe {
                *output.add(written * 2) = pid;
                *output.add(written * 2 + 1) = i64::from(score.to_bits());
            }
            written += 1;
        }
    }
    for i in written..top_k as usize {
        unsafe {
            *output.add(i * 2) = -1;
            *output.add(i * 2 + 1) = 0;
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CpuPosting {
    pid: i64,
    score: f32,
    token: u32,
}

#[kernel]
pub unsafe fn xtr_scatter_cpu_postings(
    candidates: *const CpuPosting,
    candidate_count: u32,
    document_ids: *const i64,
    first_document: u32,
    documents: u32,
    mse: *const f32,
    maxima: *mut u32,
) {
    let i = thread::index_1d().get();
    if i < candidate_count as usize {
        let candidate = unsafe { *candidates.add(i) };
        let docs = documents as usize;
        let slot = unsafe { document_slot(document_ids, first_document, docs, candidate.pid) };
        if slot < docs {
            let token = candidate.token as usize;
            unsafe {
                keep_delta(
                    maxima.add(token * docs + slot),
                    candidate.score,
                    *mse.add(token),
                )
            };
        }
    }
}
