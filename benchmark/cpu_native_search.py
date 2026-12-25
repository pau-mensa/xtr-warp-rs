"""Paired CPU search experiment with memory-mapped and owned posting buffers."""

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
from cuda_migration_baseline import compare, load_qrels, quality, sha256
from xtr_warp import XTRWarp, xtr_warp_rs


def main():  # noqa: C901, PLR0915
    """Compare warmed CPU searches at each thread count and precision."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset", choices=["quora", "lotte_lifestyle_dev_search", "trec-covid"]
    )
    parser.add_argument("--queries", type=int, default=128)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--conditions", default="")
    parser.add_argument(
        "--baseline", type=Path, help="Compare against a saved CPU control report"
    )
    parser.add_argument(
        "--compare-layouts", action="store_true", help="Compare native rows and panels"
    )
    args = parser.parse_args()
    if min(args.queries, args.rounds, *args.threads) <= 0:
        parser.error("queries, rounds and thread counts must be positive")

    index_path = Path(".indices") / args.dataset
    query_path = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.npy"
    )
    queries = np.load(query_path, mmap_mode="r")[: args.queries]
    qrels = load_qrels(args.dataset, Path("evaluation_datasets"))[: len(queries)]
    mapped = XTRWarp(index=str(index_path))
    start = time.perf_counter()
    mapped.load("cpu", dtype=np.float32, mmap=True)
    mapped_load = time.perf_counter() - start
    start = time.perf_counter()
    native = xtr_warp_rs.CpuSearcher(index_path)
    native_load = time.perf_counter() - start
    panel_searcher = None
    panel_load = None
    modes = ("mapped", "native")
    if args.compare_layouts:
        start = time.perf_counter()
        panel_searcher = xtr_warp_rs.CpuSearcher(index_path, centroid_layout="panels")
        panel_load = time.perf_counter() - start
        modes = ("native", "panels")
    control = None if args.baseline is None else json.loads(args.baseline.read_text())
    if control is not None and (
        control["dataset"] != args.dataset
        or control["query_shape"] != list(queries.shape)
    ):
        parser.error("The control report must use the same dataset and query shape")
    bound, nprobe, threshold, budget, t_prime = mapped.optimize_hyperparams(10, queries)
    options = {
        "top_k": 10,
        "bound": bound,
        "nprobe": nprobe,
        "centroid_score_threshold": threshold,
        "max_candidates": budget,
        "t_prime": t_prime,
    }
    if control is not None:
        options = control["options"]
        controls = {
            (group["num_threads"], group["int8"]): group["median_qps"]["legacy"]
            for group in control["runs"]
        }
    runs = []
    for threads in args.threads:
        for int8 in (False, True):
            os.environ["XTR_WARP_INT8"] = str(int(int8))

            def search(
                name, count, threads=threads, int8=int8
            ) -> list[list[tuple[int, float]]]:
                if name == "mapped":
                    return mapped.search(
                        queries[:count],
                        show_progress=False,
                        num_threads=threads,
                        **options,
                    )
                searcher = panel_searcher if name == "panels" else native
                return searcher.search(
                    queries[:count], int8=int8, num_threads=threads, **options
                )

            for mode in modes:
                search(mode, min(4, len(queries)))
            group = {"num_threads": threads, "int8": int8, "rounds": []}
            first = {}
            for round_idx in range(args.rounds):
                pair = {}
                metrics = {}
                for mode in modes[:: 1 if round_idx % 2 == 0 else -1]:
                    start = time.perf_counter()
                    results = search(mode, len(queries))
                    elapsed = time.perf_counter() - start
                    pair[mode] = results
                    if mode not in first:
                        first[mode] = results
                    metrics[mode] = dict(
                        seconds=elapsed,
                        qps=len(queries) / elapsed,
                        **quality(results, qrels, options["top_k"]),
                        repeat=compare(first[mode], results),
                    )
                metrics["comparison"] = compare(pair[modes[0]], pair[modes[1]])
                group["rounds"].append(metrics)
                print(threads, int8, round_idx, metrics, flush=True)
            group["median_qps"] = {
                mode: statistics.median(r[mode]["qps"] for r in group["rounds"])
                for mode in modes
            }
            if (
                control is not None
                and (threads, int8) in controls
                and "mapped" in modes
            ):
                previous = controls[threads, int8]
                group["legacy_qps"] = previous
                group["qps_change_percent"] = 100 * (
                    group["median_qps"]["mapped"] / previous - 1
                )
            runs.append(group)
    mapped.free()
    inputs = [
        query_path,
        Path(xtr_warp_rs.__file__),
        index_path / "metadata.json",
        index_path / "centroids.npy",
        index_path / "bucket_weights.npy",
    ]
    inputs += sorted(index_path.glob("*.compacted.npy"))
    if (index_path / "deleted_pids.npy").exists():
        inputs.append(index_path / "deleted_pids.npy")
    report = {
        "dataset": args.dataset,
        "query_shape": list(queries.shape),
        "conditions": args.conditions,
        "baseline": None if args.baseline is None else str(args.baseline),
        "mapped_load_seconds": mapped_load,
        "native_load_seconds": native_load,
        "panel_load_seconds": panel_load,
        "options": options,
        "runs": runs,
        "sha256": {str(path): sha256(path) for path in inputs},
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
