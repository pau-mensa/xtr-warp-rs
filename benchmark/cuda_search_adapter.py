"""Measure public CUDA search with saved queries and compare frozen results."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from cuda_migration_baseline import compare
from xtr_warp import XTRWarp, xtr_warp_rs


def main():
    """Compare warmed CUDA searches against the archived control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["quora", "lotte_lifestyle_dev_search"])
    parser.add_argument("--rounds", default=3, type=int)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("rounds must be positive")

    path = (
        Path(__file__).parent
        / "baselines/cuda-migration/owned-cuda-search/saved-queries.json"
    )
    baseline = json.loads(path.read_text())
    report = {
        "gpu": xtr_warp_rs.cuda_device_name(0),
        "legacy_control": str(path.relative_to(Path(__file__).parent)),
        "options": {
            "top_k": 10,
            "nprobe": 4,
            "bound": 128,
            "t_prime": 8000,
            "centroid_score_threshold": 0.4,
            "max_candidates": 256,
            "batch_size": 8,
        },
        "runs": [],
    }
    for dataset in dict.fromkeys(run["dataset"] for run in baseline["runs"]):
        if args.dataset and dataset != args.dataset:
            continue
        index_path = Path(".indices") / dataset
        query_path = Path("embeddings") / dataset / f"queries_embeddings_{dataset}.npy"
        saved = np.load(query_path, mmap_mode="r")
        index = XTRWarp(index_path).load("cuda:0")
        direct = xtr_warp_rs.CudaSearcher(index_path)
        for control in (run for run in baseline["runs"] if run["dataset"] == dataset):
            count = control["queries"]
            queries = saved[:count]
            subset = (
                None
                if control["subset_size"] is None
                else list(range(control["subset_size"]))
            )
            options = report["options"]
            expected = direct.search(
                queries,
                subsets=None if subset is None else [subset],
                **options,
            )
            times = []
            for i in range(args.rounds + 1):
                start = time.perf_counter()
                actual = index.search(queries, subset=subset, **options)
                elapsed = time.perf_counter() - start
                if i:
                    times.append(elapsed)
            measured = compare(expected, actual)
            native_qps = count / statistics.median(times)
            legacy_qps = count * 1000 / control["legacy_median_ms"]
            run = {
                "dataset": dataset,
                "queries": count,
                "subset_size": control["subset_size"],
                "round_seconds": times,
                "legacy_qps": legacy_qps,
                "native_qps": native_qps,
                "qps_change_percent": 100 * (native_qps / legacy_qps - 1),
                "reference_legacy_score_error": control["max_score_delta"],
                "reference_legacy_exact_ranked_ids": control["exact_ranked_ids"],
                "native_vs_reference": measured,
            }
            print(run, flush=True)
            report["runs"].append(run)
        index.free()
        del direct

    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
