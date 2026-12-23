"""Benchmark native FP32 centroid dots at the saved index's actual shapes."""

import argparse
import json
import random
import statistics
from pathlib import Path

import numpy as np
import torch
from cuda_migration_baseline import sha256
from xtr_warp_cuda_probe import DenseScorer


def compare_scores(reference, actual):
    """Check every score and compare top-four centroid membership in chunks."""
    max_error = 0.0
    changed_rows = 0
    for expected, observed in zip(
        np.array_split(reference, 32), np.array_split(actual, 32), strict=True
    ):
        if expected.size == 0:
            continue
        max_error = max(max_error, float(np.max(np.abs(expected - observed))))
        k = min(4, expected.shape[1])
        expected_ids = np.sort(np.argpartition(expected, -k, axis=1)[:, -k:], axis=1)
        observed_ids = np.sort(np.argpartition(observed, -k, axis=1)[:, -k:], axis=1)
        changed_rows += int(np.any(expected_ids != observed_ids, axis=1).sum())
    return {"max_absolute_error": max_error, "changed_top4_sets": changed_rows}


def main():  # noqa: PLR0915
    """Warm and alternate preallocated FP32 GEMMs on identical saved rows."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["quora", "lotte_lifestyle_dev_search"])
    parser.add_argument("--rows", type=int, nargs="+", default=[32, 256, 1024])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--conditions", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min([args.rounds, args.repeats, *args.rows]) <= 0:
        parser.error("rounds, repeats and row counts must be positive")
    torch.set_float32_matmul_precision("highest")
    centroid_path = Path(".indices") / args.dataset / "centroids.npy"
    query_path = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.pt"
    )
    centroids = np.ascontiguousarray(np.load(centroid_path), dtype=np.float32)
    queries = (
        torch.load(query_path, map_location="cpu", weights_only=True)
        .float()
        .reshape(-1, centroids.shape[1])
        .contiguous()
        .numpy()
    )
    if max(args.rows) > len(queries):
        parser.error("requested more rows than the saved queries provide")
    native = DenseScorer(centroids)
    centroid_gpu = torch.from_numpy(centroids).cuda()
    variants = ["torch", "16x32", "32x64"]
    rng = random.Random(42)
    measurements = {}
    for m in args.rows:
        query = queries[:m]
        query_gpu = torch.from_numpy(query).cuda()
        output = torch.empty((m, len(centroids)), dtype=torch.float32, device="cuda")
        torch.mm(query_gpu, centroid_gpu.T, out=output)
        torch.cuda.synchronize()
        reference = output.cpu().numpy()
        for variant in variants[1:]:
            native.score(query, variant)
        runs = {variant: [] for variant in variants}
        for _ in range(args.rounds):
            order = variants.copy()
            rng.shuffle(order)
            for variant in order:
                if variant == "torch":
                    start, end = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    start.record()
                    for _ in range(args.repeats):
                        torch.mm(query_gpu, centroid_gpu.T, out=output)
                    end.record()
                    end.synchronize()
                    run = dict(kernel_ms=start.elapsed_time(end) / args.repeats)
                else:
                    scores, kernel_ms = native.score(
                        query, variant, repeats=args.repeats
                    )
                    run = dict(kernel_ms=kernel_ms, **compare_scores(reference, scores))
                    del scores
                runs[variant].append(run)
                print(f"M={m} {variant}: {run}", flush=True)
        measurements[str(m)] = dict(
            runs=runs,
            median_kernel_us={
                name: statistics.median(r["kernel_ms"] for r in results) * 1000
                for name, results in runs.items()
            },
        )
    report = dict(
        dataset=args.dataset,
        centroid_shape=list(centroids.shape),
        torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),
        precision="FP32, highest",
        rounds=args.rounds,
        repeats=args.repeats,
        measurement_conditions=args.conditions,
        sha256={str(path): sha256(path) for path in [centroid_path, query_path]},
        measurements=measurements,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
