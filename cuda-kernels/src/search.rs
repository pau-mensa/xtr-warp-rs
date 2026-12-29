//! Document-level MaxSim and result collection for CUDA search.

use crate::adaptive_selector::key_score;
use cuda_device::atomic::{AtomicOrdering, DeviceAtomicU32};
use cuda_device::{kernel, thread};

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
        unsafe { DeviceAtomicU32::from_ptr(target) }.fetch_max(key, AtomicOrdering::Relaxed);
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
    deltas: *const u32,
    mse: *const f32,
    totals: *mut f32,
    documents: u32,
    tokens: u32,
    reset: u32,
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
            let value = unsafe { *deltas.add(token * docs + slot) };
            if value != 0 {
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
