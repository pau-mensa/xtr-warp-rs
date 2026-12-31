"""Isolated subprocess search benchmark for XTR-WARP and FastPlaid.

Measures for every operating point (GPU and CPU):
  - nDCG@10, Recall@10, Success@5, Recall@100 (real top_k=100 call), Exact-FP32 top-10 overlap
  - mean_visits (exact hardware-independent Stage-1 token postings visited per query)
  - Batched QPS (GPU: batch_size=128, 2 warmups + median of 5 timed passes; CPU: 16T)
  - Single-query latency p50 / p95 / p99 ms (GPU: bs=1; CPU: 1T)
  - Resident & peak RSS / VRAM, Serving Disk & Mutable Disk, SHA-256 parity digests
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import statistics
import struct
import sys
import time
from pathlib import Path

import numpy as np

from datasets import (
    DATASET_MAP,
    data_dir,
    default_eval_dir,
    default_work_dir,
    evaluate_pids,
    extract_filtered_pids,
    load_exact_top10,
    load_queries,
)
from metrics_mem import MIB, MemorySampler, index_disk_stats


def _digests(results: list) -> tuple[str, str]:
    ids, scores = hashlib.sha256(), hashlib.sha256()
    for row in results:
        ids.update(struct.pack("<I", len(row)))
        scores.update(struct.pack("<I", len(row)))
        for pid, score in row:
            ids.update(struct.pack("<q", int(pid)))
            scores.update(struct.pack("<f", float(score)))
    return ids.hexdigest(), scores.hexdigest()


def _select_indices(nq: int, max_n: int) -> np.ndarray:
    if nq <= max_n:
        return np.arange(nq, dtype=np.int64)
    return np.linspace(0, nq - 1, num=max_n, dtype=np.int64)


def _allocate_rq2_probes(
    r_q: np.ndarray,
    nprobe: int,
    num_centroids: int,
) -> np.ndarray:
    """Exact mirror of rust/storage/pole.rs::allocate_query_nprobes_from_rq."""
    l_q = len(r_q)
    p_avg = min(nprobe, num_centroids)
    if l_q == 0 or p_avg == 0 or num_centroids == 0:
        return np.zeros(l_q, dtype=np.int64)
    if l_q <= 2:
        return np.full(l_q, p_avg, dtype=np.int64)

    p_max = min(num_centroids, max(64, p_avg * 4))
    budget = l_q * p_avg
    weights = np.maximum(r_q.astype(np.float64), 1e-4) ** 2

    probes = np.zeros(l_q, dtype=np.int64)
    locked = np.zeros(l_q, dtype=bool)
    rem_budget = budget
    while True:
        rem_weight = float(weights[~locked].sum())
        if rem_weight <= 0.0 or rem_budget == 0:
            break
        newly_locked = False
        for i in range(l_q):
            if not locked[i]:
                share = rem_budget * (weights[i] / rem_weight)
                if share >= p_max:
                    probes[i] = p_max
                    locked[i] = True
                    rem_budget = max(0, rem_budget - p_max)
                    newly_locked = True
        if not newly_locked:
            for i in range(l_q):
                if not locked[i]:
                    probes[i] = min(p_max, int(np.floor(rem_budget * (weights[i] / rem_weight))))
            break

    rem = max(0, budget - int(probes.sum()))
    if rem > 0:
        order = sorted(range(l_q), key=lambda i: (-weights[i], i))
        while rem > 0:
            progressed = False
            for i in order:
                if probes[i] < p_max:
                    probes[i] += 1
                    rem -= 1
                    progressed = True
                    if rem == 0:
                        break
            if not progressed:
                break
    return probes


def _compute_warp_mean_visits(
    index_dir: Path,
    queries: list[np.ndarray] | np.ndarray,
    nprobe: int,
    threshold: float,
    *,
    probe_weighting: str = "uniform",
) -> float:
    """Exact hardware-independent Stage-1 token postings visited per query."""
    import torch

    C = torch.from_numpy(np.load(index_dir / "centroids.npy").astype(np.float32, copy=False)).cuda()
    sizes = torch.from_numpy(np.load(index_dir / "sizes.compacted.npy").astype(np.int64, copy=False)).cuda()
    K = C.shape[0]
    pole_path = index_dir / "pole_u1.npy"
    use_rq2 = probe_weighting == "rq2" and pole_path.exists()
    u1 = torch.from_numpy(np.load(pole_path).astype(np.float32, copy=False)).cuda() if use_rq2 else None

    CT = C.T.contiguous()
    nq = len(queries)
    p_max = min(K, max(64, 4 * nprobe)) if use_rq2 else min(K, nprobe)
    total_visits = 0.0

    with torch.no_grad():
        if not use_rq2:
            if isinstance(queries, list):
                Q_flat = torch.from_numpy(np.concatenate(queries, axis=0)).cuda().float()
            else:
                Q_flat = torch.from_numpy(queries.reshape(-1, C.shape[1])).cuda().float()
            nonzero = Q_flat.abs().amax(dim=1) > 0.0
            Q_act = Q_flat[nonzero]
            eff_p = min(K, nprobe)
            for st in range(0, len(Q_act), 256):
                ed = min(len(Q_act), st + 256)
                S = torch.mm(Q_act[st:ed], CT)
                topv, topi = torch.topk(S, eff_p, dim=1)
                active = topv[:, 0] >= threshold
                if bool(active.any()):
                    total_visits += float(sizes[topi[active]].sum().item())
        else:
            q_flat_list: list[np.ndarray] = []
            p_alloc_list: list[np.ndarray] = []
            u1_np = u1.cpu().numpy()
            for qi in range(nq):
                q = queries[qi]
                nz = np.max(np.abs(q), axis=1) > 0.0
                qa = q[nz]
                if len(qa) == 0:
                    continue
                norms = np.linalg.norm(qa, axis=1)
                cos = np.clip((qa @ u1_np) / np.clip(norms, 1e-12, None), -1.0, 1.0)
                rq = np.sqrt(np.maximum(0.0, 1.0 - cos * cos))
                alloc = _allocate_rq2_probes(rq, nprobe, K)
                keep = alloc > 0
                if np.any(keep):
                    q_flat_list.append(qa[keep])
                    p_alloc_list.append(alloc[keep])
            if q_flat_list:
                Q_all = torch.from_numpy(np.concatenate(q_flat_list, axis=0)).cuda().float()
                P_all = torch.from_numpy(np.concatenate(p_alloc_list, axis=0)).cuda()
                arange_p = torch.arange(p_max, device="cuda").unsqueeze(0)
                for st in range(0, len(Q_all), 256):
                    ed = min(len(Q_all), st + 256)
                    S = torch.mm(Q_all[st:ed], CT)
                    topv, topi = torch.topk(S, p_max, dim=1)
                    active = topv[:, 0] >= threshold
                    mask = (arange_p < P_all[st:ed].unsqueeze(1)) & active.unsqueeze(1)
                    if bool(mask.any()):
                        total_visits += float(sizes[topi[mask]].sum().item())

    del C, CT, sizes
    torch.cuda.empty_cache()
    return total_visits / max(1, nq)


def run_xtr_warp(args: argparse.Namespace) -> dict:
    spec = DATASET_MAP[args.dataset]
    if args.build_dir:
        sys.path.insert(0, str(Path(args.build_dir).resolve()))
    from xtr_warp import XTRWarp  # noqa: E402

    use_gpu = args.device.startswith("cuda")
    queries, q_lens = load_queries(args.dataset, work_dir=args.work_dir)
    nq = len(q_lens)
    exact_top10 = load_exact_top10(args.dataset, work_dir=args.work_dir)
    search_kwargs = json.loads(args.search_kwargs) if args.search_kwargs else {}

    with MemorySampler(use_gpu=use_gpu) as load_mem:
        rss_before, vram_before = load_mem.read()
        t0 = time.perf_counter()
        idx = XTRWarp(args.index_dir).load(args.device, mmap=not args.owned)
        load_s = time.perf_counter() - t0
        rss_after, vram_after = load_mem.read()

    meta = json.loads((Path(args.index_dir) / "metadata.json").read_text())
    resolved_info = {}
    try:
        from xtr_warp.hyperparams import resolve as _resolve

        for label, ql in [("batched_k10", int(q_lens.max())), ("median_sq_k10", int(np.median(q_lens)))]:
            r = _resolve(
                meta,
                10,
                ql,
                bound=search_kwargs.get("bound"),
                nprobe=search_kwargs.get("nprobe"),
                centroid_score_threshold=search_kwargs.get("centroid_score_threshold"),
                max_candidates=search_kwargs.get("max_candidates"),
                t_prime=search_kwargs.get("t_prime"),
            )
            if r is not None:
                resolved_info[label] = {
                    "bound": r[0], "nprobe": r[1], "threshold": r[2],
                    "max_candidates": r[3], "t_prime": r[4],
                }
    except ImportError:
        from xtr_warp.hyperparams import optimize as _opt

        for label, ql in [("batched_k10", int(q_lens.max())), ("median_sq_k10", int(np.median(q_lens)))]:
            r = _opt(meta, 10, ql)
            if r is not None:
                resolved_info[label] = {
                    "bound": search_kwargs.get("bound") or r[0],
                    "nprobe": search_kwargs.get("nprobe") or r[1],
                    "threshold": search_kwargs.get("centroid_score_threshold") or r[2],
                    "max_candidates": search_kwargs.get("max_candidates") or r[3],
                    "t_prime": search_kwargs.get("t_prime") or r[4],
                }

    def _call_batch(qs, top_k: int):
        kw = dict(search_kwargs)
        if use_gpu:
            kw["batch_size"] = args.batch_size
        else:
            kw["num_threads"] = args.cpu_threads
        return idx.search(qs, top_k=top_k, **kw)

    def _call_single(q, top_k: int = 10):
        kw = dict(search_kwargs)
        if use_gpu:
            kw["batch_size"] = 1
        else:
            kw["num_threads"] = 1
        return idx.search(q, top_k=top_k, **kw)

    warmup_batch_passes = 2 if use_gpu else 1
    timed_rounds = args.gpu_rounds if use_gpu else args.cpu_rounds
    warmup_sq = 10 if use_gpu else 5

    with MemorySampler(use_gpu=use_gpu) as search_mem:
        t_first = time.perf_counter()
        _call_single(queries[0], top_k=10)
        first_call_ms = (time.perf_counter() - t_first) * 1000.0
        rss_after_first, vram_after_first = search_mem.read()
        res_k10 = None
        for _ in range(warmup_batch_passes):
            res_k10 = _call_batch(queries, top_k=10)

        t_start = time.perf_counter()
        _call_batch(queries, top_k=10)
        first_round_s = time.perf_counter() - t_start
        if first_round_s < 0.05:
            timed_rounds = max(timed_rounds, 5)
        round_secs = [first_round_s]
        for _ in range(timed_rounds - 1):
            ts = time.perf_counter()
            _call_batch(queries, top_k=10)
            round_secs.append(time.perf_counter() - ts)

        res_k100 = _call_batch(queries, top_k=100)

        if use_gpu:
            sq_limit = args.gpu_sq_queries
        else:
            num_toks = int(meta.get("num_embeddings", 0))
            sq_limit = args.cpu_sq_large if num_toks > 20_000_000 else args.cpu_sq_queries
        sq_idx = _select_indices(nq, sq_limit)
        for wi in sq_idx[: min(warmup_sq, len(sq_idx))]:
            _call_single(queries[int(wi)], top_k=10)
        sq_lat_ms: list[float] = []
        sq_results_sub: list = []
        for qi in sq_idx:
            ts = time.perf_counter()
            r1 = _call_single(queries[int(qi)], top_k=10)
            sq_lat_ms.append((time.perf_counter() - ts) * 1000.0)
            sq_results_sub.append(r1[0])

        sq_full_metrics = None
        if spec.varlen_queries and use_gpu and nq <= 1500:
            if len(sq_idx) == nq:
                sq_all = sq_results_sub
            else:
                sq_all = [_call_single(queries[i], top_k=10)[0] for i in range(nq)]
            sq_pids = extract_filtered_pids(spec.eval_name, sq_all, top_k=10, eval_dir=args.eval_dir)
            sq_full_metrics = evaluate_pids(
                spec.eval_name, sq_pids, exact_top10=exact_top10, eval_dir=args.eval_dir
            )

    pids_k10 = extract_filtered_pids(spec.eval_name, res_k10, top_k=10, eval_dir=args.eval_dir)
    q10 = evaluate_pids(spec.eval_name, pids_k10, exact_top10=exact_top10, eval_dir=args.eval_dir)
    pids_k100 = extract_filtered_pids(spec.eval_name, res_k100, top_k=100, eval_dir=args.eval_dir)
    q100 = evaluate_pids(spec.eval_name, pids_k100, exact_top10=exact_top10, eval_dir=args.eval_dir)

    pid_sha, score_sha = _digests(res_k10)
    disk = index_disk_stats(Path(args.index_dir), engine="xtr-warp")
    idx.free()

    mean_visits = None
    if use_gpu and not args.skip_visits and "batched_k10" in resolved_info:
        binfo = resolved_info["batched_k10"]
        pole_exists = (Path(args.index_dir) / "pole_u1.npy").exists()
        doc_mean_norm = float(meta.get("doc_mean_norm", 0.0))
        default_pw = "rq2" if (pole_exists and doc_mean_norm >= 0.1) else "uniform"
        pw = search_kwargs.get("probe_weighting", default_pw)
        mean_visits = round(
            _compute_warp_mean_visits(
                Path(args.index_dir),
                queries,
                int(binfo["nprobe"]),
                float(binfo["threshold"]),
                probe_weighting=pw,
            ),
            1,
        )

    quality_batched = {
        "ndcg@10": round(q10["ndcg@10"], 5),
        "recall@10": round(q10["recall@10"], 5),
        "success@5": round(q10["success@5"], 5),
        "recall@100": round(q100["recall@100"], 5),
    }
    if "exact_overlap@10" in q10:
        quality_batched["exact_overlap@10"] = round(q10["exact_overlap@10"], 5)

    return {
        "engine": "xtr-warp",
        "version": args.version,
        "tag": args.tag,
        "mode": args.mode,
        "dataset": args.dataset,
        "device": args.device,
        "batch_size": args.batch_size if use_gpu else None,
        "cpu_threads": None if use_gpu else args.cpu_threads,
        "search_kwargs": search_kwargs,
        "resolved_hyperparams": resolved_info,
        "timing_protocol": {
            "warmup_batch_passes": warmup_batch_passes,
            "timed_batch_passes": len(round_secs),
            "warmup_single_queries": min(warmup_sq, len(sq_idx)),
            "timed_single_queries": len(sq_lat_ms),
        },
        "queries": nq,
        "load_seconds": round(load_s, 4),
        "first_call_ms": round(first_call_ms, 3),
        "mean_visits": mean_visits,
        "batched_qps": round(nq / statistics.median(round_secs), 2),
        "batched_round_seconds": [round(s, 5) for s in round_secs],
        "latency_ms": {
            "queries": len(sq_lat_ms),
            "p50": round(float(np.percentile(sq_lat_ms, 50)), 3),
            "p95": round(float(np.percentile(sq_lat_ms, 95)), 3),
            "p99": round(float(np.percentile(sq_lat_ms, 99)), 3),
            "mean": round(float(np.mean(sq_lat_ms)), 3),
        },
        "quality_batched": quality_batched,
        "quality_single_query": (
            {
                k: round(sq_full_metrics[k], 5)
                for k in ("ndcg@10", "recall@10", "success@5", "exact_overlap@10")
                if k in sq_full_metrics
            }
            if sq_full_metrics is not None
            else None
        ),
        "memory_mib": {
            "rss_before_load": round(rss_before / MIB, 2),
            "rss_after_load": round(rss_after / MIB, 2),
            "resident_rss": round(max(0, rss_after - rss_before) / MIB, 2),
            "vram_before_load": round(vram_before / MIB, 2),
            "vram_after_load": round(vram_after / MIB, 2),
            "resident_vram": round(max(0, vram_after - vram_before) / MIB, 2),
            "rss_after_first_call": round(rss_after_first / MIB, 2),
            "vram_after_first_call": round(vram_after_first / MIB, 2),
            "resident_vram_after_first_call": round(max(0, vram_after_first - vram_before) / MIB, 2),
            "load_peak_rss": round(load_mem.peak_rss / MIB, 2),
            "load_peak_vram": round(load_mem.peak_vram / MIB, 2),
            "search_peak_rss": round(search_mem.peak_rss / MIB, 2),
            "search_peak_vram": round(search_mem.peak_vram / MIB, 2),
        },
        "disk": disk,
        "ordered_pid_sha256": pid_sha,
        "score_sha256": score_sha,
    }


def run_fast_plaid(args: argparse.Namespace) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch
    from fast_plaid.search import FastPlaid

    spec = DATASET_MAP[args.dataset]
    use_gpu = args.device.startswith("cuda")
    if not use_gpu:
        torch.set_num_threads(1)

    fp_version = importlib.metadata.version("fast-plaid")
    queries_np, q_lens = load_queries(args.dataset, work_dir=args.work_dir)
    nq = len(q_lens)
    exact_top10 = load_exact_top10(args.dataset, work_dir=args.work_dir)
    if spec.varlen_queries:
        queries_t = [torch.from_numpy(q) for q in queries_np]
    else:
        queries_t = torch.from_numpy(queries_np)

    search_kwargs = json.loads(args.search_kwargs) if args.search_kwargs else {}
    n_ivf_probe = int(search_kwargs.get("n_ivf_probe", 8))
    n_full_scores = int(search_kwargs.get("n_full_scores", 4096))

    with MemorySampler(use_gpu=use_gpu) as load_mem:
        rss_before, vram_before = load_mem.read()
        t0 = time.perf_counter()
        fp = FastPlaid(args.index_dir, device="cuda:0" if use_gpu else "cpu")
        load_s = time.perf_counter() - t0
        rss_after, vram_after = load_mem.read()

    def _call_batch(qs, top_k: int):
        kw = dict(
            top_k=top_k,
            n_ivf_probe=n_ivf_probe,
            n_full_scores=n_full_scores,
            show_progress=False,
        )
        if use_gpu:
            kw["batch_size"] = "auto"
        else:
            kw["n_processes"] = args.cpu_threads
        return fp.search(qs, **kw)

    def _call_single(q, top_k: int = 10):
        q_in = [q] if spec.varlen_queries else q.unsqueeze(0)
        kw = dict(
            top_k=top_k,
            n_ivf_probe=n_ivf_probe,
            n_full_scores=n_full_scores,
            show_progress=False,
        )
        if use_gpu:
            kw["batch_size"] = "auto"
        else:
            kw["n_processes"] = 1
        return fp.search(q_in, **kw)

    meta_ds = json.loads((data_dir(args.work_dir) / args.dataset / "dataset_meta.json").read_text())
    is_large = int(meta_ds["num_tokens"]) > 20_000_000

    if use_gpu:
        batch_qs = queries_t
        batch_nq = nq
    else:
        cap = 64 if is_large else 128
        batch_idx = _select_indices(nq, min(cap, nq))
        batch_qs = (
            [queries_t[int(i)] for i in batch_idx]
            if spec.varlen_queries
            else queries_t[batch_idx]
        )
        batch_nq = len(batch_idx)

    warmup_batch = 1
    timed_rounds = 3 if use_gpu else 2

    with MemorySampler(use_gpu=use_gpu) as search_mem:
        t_first = time.perf_counter()
        _call_single(queries_t[0], top_k=10)
        first_call_ms = (time.perf_counter() - t_first) * 1000.0
        rss_after_first, vram_after_first = search_mem.read()
        res_k10 = _call_batch(batch_qs, top_k=10)

        t_start = time.perf_counter()
        _call_batch(batch_qs, top_k=10)
        first_round_s = time.perf_counter() - t_start
        if first_round_s < 0.05:
            timed_rounds = max(timed_rounds, 5)
        round_secs = [first_round_s]
        for _ in range(timed_rounds - 1):
            ts = time.perf_counter()
            _call_batch(batch_qs, top_k=10)
            round_secs.append(time.perf_counter() - ts)

        res_k100 = _call_batch(batch_qs, top_k=100) if use_gpu else None

        sq_limit = min(50, nq) if use_gpu else min(10, nq)
        sq_idx = _select_indices(nq, sq_limit)
        warmup_sq = min(3, len(sq_idx))
        for wi in sq_idx[:warmup_sq]:
            _call_single(queries_t[int(wi)], top_k=10)
        sq_lat_ms = []
        for qi in sq_idx:
            ts = time.perf_counter()
            _call_single(queries_t[int(qi)], top_k=10)
            sq_lat_ms.append((time.perf_counter() - ts) * 1000.0)

    if use_gpu:
        pids_k10 = extract_filtered_pids(spec.eval_name, res_k10, top_k=10, eval_dir=args.eval_dir)
        q10 = evaluate_pids(spec.eval_name, pids_k10, exact_top10=exact_top10, eval_dir=args.eval_dir)
        pids_k100 = extract_filtered_pids(spec.eval_name, res_k100, top_k=100, eval_dir=args.eval_dir)
        q100 = evaluate_pids(spec.eval_name, pids_k100, exact_top10=exact_top10, eval_dir=args.eval_dir)
        quality_batched = {
            "ndcg@10": round(q10["ndcg@10"], 5),
            "recall@10": round(q10["recall@10"], 5),
            "success@5": round(q10["success@5"], 5),
            "recall@100": round(q100["recall@100"], 5),
        }
        if "exact_overlap@10" in q10:
            quality_batched["exact_overlap@10"] = round(q10["exact_overlap@10"], 5)
    else:
        quality_batched = None
    pid_sha, score_sha = _digests(res_k10)
    disk = index_disk_stats(Path(args.index_dir), engine="fast-plaid")

    return {
        "engine": "fast-plaid",
        "version": fp_version,
        "tag": args.tag,
        "mode": args.mode,
        "dataset": args.dataset,
        "device": args.device,
        "batch_size": "auto" if use_gpu else None,
        "cpu_threads": None if use_gpu else args.cpu_threads,
        "search_kwargs": {"n_ivf_probe": n_ivf_probe, "n_full_scores": n_full_scores},
        "timing_protocol": {
            "warmup_batch_passes": warmup_batch,
            "timed_batch_passes": len(round_secs),
            "warmup_single_queries": warmup_sq,
            "timed_single_queries": len(sq_lat_ms),
        },
        "queries": batch_nq,
        "load_seconds": round(load_s, 4),
        "first_call_ms": round(first_call_ms, 3),
        "mean_visits": None,
        "batched_qps": round(batch_nq / statistics.median(round_secs), 2),
        "batched_round_seconds": [round(s, 5) for s in round_secs],
        "latency_ms": {
            "queries": len(sq_lat_ms),
            "p50": round(float(np.percentile(sq_lat_ms, 50)), 3),
            "p95": round(float(np.percentile(sq_lat_ms, 95)), 3),
            "p99": round(float(np.percentile(sq_lat_ms, 99)), 3),
            "mean": round(float(np.mean(sq_lat_ms)), 3),
        },
        "quality_batched": quality_batched,
        "quality_single_query": None,
        "memory_mib": {
            "rss_before_load": round(rss_before / MIB, 2),
            "rss_after_load": round(rss_after / MIB, 2),
            "resident_rss": round(max(0, rss_after - rss_before) / MIB, 2),
            "vram_before_load": round(vram_before / MIB, 2),
            "vram_after_load": round(vram_after / MIB, 2),
            "resident_vram": round(max(0, vram_after - vram_before) / MIB, 2),
            "rss_after_first_call": round(rss_after_first / MIB, 2),
            "vram_after_first_call": round(vram_after_first / MIB, 2),
            "resident_vram_after_first_call": round(max(0, vram_after_first - vram_before) / MIB, 2),
            "load_peak_rss": round(load_mem.peak_rss / MIB, 2),
            "load_peak_vram": round(load_mem.peak_vram / MIB, 2),
            "search_peak_rss": round(search_mem.peak_rss / MIB, 2),
            "search_peak_vram": round(search_mem.peak_vram / MIB, 2),
        },
        "disk": disk,
        "ordered_pid_sha256": pid_sha,
        "score_sha256": score_sha,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark search in an isolated subprocess.")
    parser.add_argument("--engine", choices=("xtr-warp", "fast-plaid"), required=True)
    parser.add_argument("--version", default="installed")
    parser.add_argument("--build-dir", default="", help="Optional path to unpacked wheel/package dir.")
    parser.add_argument("--work-dir", type=Path, default=default_work_dir())
    parser.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    parser.add_argument("--tag", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--cpu-threads", type=int, default=16)
    parser.add_argument("--gpu-rounds", type=int, default=5)
    parser.add_argument("--cpu-rounds", type=int, default=3)
    parser.add_argument("--gpu-sq-queries", type=int, default=200)
    parser.add_argument("--cpu-sq-queries", type=int, default=100)
    parser.add_argument("--cpu-sq-large", type=int, default=40)
    parser.add_argument("--owned", action="store_true")
    parser.add_argument("--skip-visits", action="store_true")
    parser.add_argument("--search-kwargs", default="")
    args = parser.parse_args()

    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
    res = run_xtr_warp(args) if args.engine == "xtr-warp" else run_fast_plaid(args)
    rp = Path(args.report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
