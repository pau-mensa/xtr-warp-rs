"""Compare temporary Rust search stages to Torch in the full search path.

Install the extension with `make build-cuda` before running from the repo root.
"""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from cuda_migration_baseline import compare, load_qrels, quality, sha256
from xtr_warp import XTRWarp, xtr_warp_rs


def set_mode(name, comparison, gemm_tile="32x64"):
    """Keep earlier native stages enabled when comparing a later stage."""
    os.environ["XTR_WARP_NATIVE_CUDA"] = (
        "1" if comparison != "scorer" or name == "native" else "0"
    )
    os.environ["XTR_WARP_NATIVE_MERGER"] = (
        "1"
        if comparison in {"selector", "prefix", "batch", "gemm", "shards"}
        or (comparison == "merger" and name == "native")
        else "0"
    )
    if comparison == "prefix":
        os.environ["XTR_WARP_NATIVE_SELECTOR"] = (
            "prefix" if name == "native" else "ranked"
        )
    else:
        os.environ["XTR_WARP_NATIVE_SELECTOR"] = (
            "1"
            if comparison in {"batch", "gemm", "shards"}
            or (comparison == "selector" and name == "native")
            else "0"
        )
    os.environ["XTR_WARP_NATIVE_BATCH"] = (
        "1"
        if comparison == "gemm" or (comparison == "batch" and name == "native")
        else "0"
    )
    os.environ["XTR_WARP_NATIVE_GEMM"] = (
        gemm_tile if comparison == "gemm" and name == "native" else "0"
    )
    os.environ["XTR_WARP_NATIVE_SHARD_ASSEMBLY"] = (
        "1" if comparison == "shards" and name == "native" else "0"
    )


def prefix_coverage(queries, index_path, options):
    """Count active token rows that need a device-side retry, outside timing."""
    centroids = torch.from_numpy(np.load(index_path / "centroids.npy")).to(
        "cuda", torch.float32
    )
    sizes = torch.from_numpy(np.load(index_path / "sizes.compacted.npy")).to(
        "cuda", torch.int64
    )
    bound = min(centroids.shape[0], max(options["bound"], options["nprobe"]))
    prefix = min(bound, max(128, options["nprobe"]))
    secondary = (2**32 - 1) - torch.arange(
        len(centroids), device="cuda", dtype=torch.int64
    )
    active_count = retry_count = 0
    with torch.no_grad():
        for batch in queries.split(options["batch_size"]):
            scores = torch.einsum("btd,cd->btc", batch, centroids).contiguous()
            bits = scores.view(torch.int32).masked_fill(scores == 0, 0)
            ordered = torch.where(bits < 0, bits ^ 0x7FFF_FFFF, bits)
            ordered = ordered.masked_fill(scores.isnan(), 0x7FFF_FFFF)
            keys = (ordered.to(torch.int64) << 32) | secondary
            indices = keys.topk(prefix, dim=-1).indices
            best = scores.gather(-1, indices[..., :1]).squeeze(-1)
            active = batch.ne(0).any(-1) & (best >= options["centroid_score_threshold"])
            active_count += int(active.sum().item())
            if prefix < bound:
                retry_count += int(
                    (active & (sizes[indices].sum(-1) < options["t_prime"]))
                    .sum()
                    .item()
                )
    return {
        "prefix": prefix,
        "effective_bound": bound,
        "active_tokens": active_count,
        "retry_tokens": retry_count,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=["quora", "lotte_lifestyle_dev_search", "trec-covid"]
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profile-mode", choices=["legacy", "native"])
    parser.add_argument("--profile-queries", type=int, default=32)
    parser.add_argument("--gemm-tile", choices=["16x32", "32x64"], default="32x64")
    parser.add_argument("--conditions", default="")
    parser.add_argument("--num-threads", type=int, default=1)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument(
        "--compare-merger",
        action="store_true",
        help="use native scoring in both modes and compare the merger",
    )
    stages.add_argument(
        "--compare-selector",
        action="store_true",
        help="use native scoring and merging in both modes and compare the selector",
    )
    stages.add_argument(
        "--compare-prefix",
        action="store_true",
        help="compare deterministic full-bound selection with adaptive prefixes",
    )
    stages.add_argument(
        "--compare-batch",
        action="store_true",
        help="compare per-query selection and ranges with batched native preparation",
    )
    stages.add_argument(
        "--compare-gemm",
        action="store_true",
        help="compare FP32 GEMMs with native batched selection, scoring and merging",
    )
    stages.add_argument(
        "--compare-shard-assembly",
        action="store_true",
        help="compare host and device assembly for a 50/50 CUDA and CPU index",
    )
    args = parser.parse_args()
    comparison = (
        "shards"
        if args.compare_shard_assembly
        else "gemm"
        if args.compare_gemm
        else "batch"
        if args.compare_batch
        else "prefix"
        if args.compare_prefix
        else "selector"
        if args.compare_selector
        else "merger"
        if args.compare_merger
        else "scorer"
    )
    if (
        min(
            args.rounds,
            args.top_k,
            args.batch_size,
            args.profile_queries,
            args.num_threads,
        )
        <= 0
    ):
        parser.error(
            "rounds, top-k, batch-size, profile-queries and num-threads must be positive"
        )
    if args.profile_mode is None and args.output is None:
        parser.error("--output is required for paired measurements")
    index_path = Path(".indices") / args.dataset
    query_path = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.pt"
    )
    queries = torch.load(query_path, map_location="cpu", weights_only=True).to(
        "cuda", torch.float32
    )
    qrels = load_qrels(args.dataset, Path("evaluation_datasets"))
    if len(queries) != len(qrels):
        raise ValueError("Queries and judgments differ in length")

    idx = XTRWarp(index=str(index_path))
    placement = {"cuda:0": 0.5, "cpu": 0.5} if comparison == "shards" else "cuda"
    idx.load(placement, dtype=torch.float32)
    bound, nprobe, threshold, budget, t_prime = idx.optimize_hyperparams(
        args.top_k, queries
    )
    options = dict(
        top_k=args.top_k,
        batch_size=args.batch_size,
        num_threads=args.num_threads,
        show_progress=False,
        bound=bound,
        nprobe=nprobe,
        t_prime=t_prime,
        max_candidates=budget,
        centroid_score_threshold=threshold,
    )
    warmup = min(len(queries), 1024 if args.dataset == "quora" else 64)
    modes = ("legacy", "native")
    if args.profile_mode is not None:
        set_mode(args.profile_mode, comparison, args.gemm_tile)
        idx.search(queries[:warmup], **options)
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
        try:
            idx.search(queries[: args.profile_queries], **options)
            torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
            idx.free()
        return
    for mode in modes:
        set_mode(mode, comparison, args.gemm_tile)
        idx.search(queries[:warmup], **options)
    torch.cuda.synchronize()

    runs = {name: [] for name in modes}
    first_results = {}
    comparisons = []
    for round_idx in range(args.rounds):
        pair = {}
        order = list(modes) if round_idx % 2 == 0 else list(reversed(modes))
        for name in order:
            set_mode(name, comparison, args.gemm_tile)
            torch.cuda.synchronize()
            resident_bytes = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            results = idx.search(queries, **options)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            peak = torch.cuda.max_memory_allocated()
            run = dict(
                seconds=elapsed,
                qps=len(queries) / elapsed,
                resident_allocated_bytes=resident_bytes,
                peak_allocated_bytes=peak,
                peak_scratch_bytes=peak - resident_bytes,
                **quality(results, qrels, args.top_k),
            )
            if name in first_results:
                run["repeat_comparison"] = compare(first_results[name], results)
            else:
                first_results[name] = results
            runs[name].append(run)
            pair[name] = results
            print(f"round {round_idx + 1} {name}: {run}", flush=True)
        comparisons.append(compare(pair["legacy"], pair["native"]))
        print(comparisons[-1], flush=True)

    idx.free()
    input_files = [query_path, Path(xtr_warp_rs.__file__), index_path / "metadata.json"]
    input_files += sorted(index_path.glob("*.compacted.npy"))
    input_files += [index_path / "centroids.npy", index_path / "bucket_weights.npy"]
    report = dict(
        dataset=args.dataset,
        query_shape=list(queries.shape),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        comparison=comparison,
        measurement_conditions=args.conditions,
        options=options,
        warmup_queries=warmup,
        sha256={str(path): sha256(path) for path in input_files},
        runs=runs,
        pair_comparisons=comparisons,
        median_qps={
            name: statistics.median(r["qps"] for r in values)
            for name, values in runs.items()
        },
    )
    if comparison == "prefix":
        report["prefix_coverage"] = prefix_coverage(queries, index_path, options)
    if comparison in {"batch", "gemm", "shards"}:
        report["native_wave_rows"] = int(
            os.environ.get("XTR_WARP_NATIVE_WAVE_ROWS", "4000000")
        )
        report["native_token_row_limit"] = 1024
    if comparison == "shards":
        report["placement"] = placement
    if comparison == "gemm":
        report["native_gemm_tile"] = args.gemm_tile
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report["median_qps"], flush=True)


if __name__ == "__main__":
    main()
