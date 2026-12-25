"""Compare isolated posting-range scoring on saved queries and indexes."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
from xtr_warp.hyperparams import optimize
from xtr_warp.xtr_warp_rs import PackedScorer, cuda_device_name


def selected_cells(index, query, metadata):
    """Select top FP32 centroid scores on one saved query."""
    centroids = np.load(index / "centroids.npy").astype(np.float32)
    scores = query @ centroids.T
    _, nprobe, threshold, _, _ = optimize(metadata, 10, len(query))
    nprobe = min(nprobe, len(centroids))
    ids = np.argsort(-scores, axis=1, kind="stable")[:, :nprobe]
    best_scores = np.take_along_axis(scores, ids, axis=1)
    valid = (query != 0).any(axis=1) & (best_scores[:, 0] >= threshold)
    sizes = np.load(index / "sizes.compacted.npy")
    offsets = np.load(index / "offsets.compacted.npy")
    return [
        (int(offsets[cid]), int(sizes[cid]), token, float(score))
        for token, (token_ids, token_scores, active) in enumerate(
            zip(
                ids.tolist(),
                best_scores.tolist(),
                valid.tolist(),
                strict=True,
            )
        )
        if active
        for cid, score in zip(token_ids, token_scores, strict=True)
    ]


def reference_score(residuals, query, weights, cells, nbits):
    """Expand packed buckets in bounded NumPy blocks for a scalar-format reference."""
    blocks = []
    order = 1 << np.arange(nbits, dtype=np.uint8)
    for start, count, token, centroid_score in cells:
        for first in range(start, start + count, 4096):
            packed = residuals[first : min(first + 4096, start + count)]
            bits = np.unpackbits(packed, axis=1).reshape(
                len(packed), query.shape[1], nbits
            )
            codes = (bits * order).sum(axis=-1)
            blocks.append(centroid_score + weights[codes] @ query[token])
    return np.concatenate(blocks)


def main():  # noqa: PLR0915
    """Replay identical selected cells and compare paired timing and score errors."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["quora", "lotte_lifestyle_dev_search"])
    parser.add_argument("--query-index", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("rounds must be positive")
    index = Path(".indices") / args.dataset
    metadata = json.loads((index / "metadata.json").read_text())
    query_path = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.npy"
    )
    query_np = np.ascontiguousarray(
        np.load(query_path, mmap_mode="r")[args.query_index], dtype=np.float32
    )
    weight_np = np.load(index / "bucket_weights.npy").astype(np.float32)
    cells = selected_cells(index, query_np, metadata)
    total = sum(count for _, count, _, _ in cells)
    if total == 0:
        parser.error("The selected query produced no candidate rows")
    packed = np.load(index / "residuals.compacted.npy", mmap_mode="c")
    print(
        f"{args.dataset}: D={metadata['dim']}, "
        f"{len(cells)} selected cells, {total:,} rows",
        flush=True,
    )
    upload_start = time.perf_counter()
    native = PackedScorer(packed, metadata["nbits"])
    upload_ms = 1000 * (time.perf_counter() - upload_start)
    counts = [count for _, count, _, _ in cells]

    def native_run(variant: str) -> tuple[np.ndarray, dict[str, float | int]]:
        started = time.perf_counter()
        scores, offsets, scratch_bytes, kernel_ms = native.score(
            query_np, weight_np, cells, variant
        )
        elapsed = 1000 * (time.perf_counter() - started)
        assert np.array_equal(offsets, np.cumsum([0, *counts], dtype=np.uint64))
        return scores, {
            "wall_ms": elapsed,
            "gpu_ms": kernel_ms,
            "scratch_bytes": scratch_bytes,
        }

    methods = {"thread": lambda: native_run("thread")}
    if metadata["dim"] == 128:
        methods["warp"] = lambda: native_run("warp")
    reference = reference_score(packed, query_np, weight_np, cells, metadata["nbits"])
    for _ in range(3):
        for method in methods.values():
            scores, _ = method()
            np.testing.assert_allclose(scores, reference, rtol=1e-5, atol=1e-5)
    runs = {name: [] for name in methods}
    for round_idx in range(args.rounds):
        order = list(methods) if round_idx % 2 == 0 else list(reversed(methods))
        for name in order:
            scores, run = methods[name]()
            np.testing.assert_allclose(scores, reference, rtol=1e-5, atol=1e-5)
            run["max_abs_error"] = float(np.max(np.abs(scores - reference)))
            runs[name].append(run)
            print(f"round {round_idx + 1} {name}: {run}", flush=True)
    summary = {
        name: {key: statistics.median(run[key] for run in values) for key in values[0]}
        for name, values in runs.items()
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "dataset": args.dataset,
                "query_index": args.query_index,
                "gpu": cuda_device_name(0),
                "dim": metadata["dim"],
                "nbits": metadata["nbits"],
                "selected_cells": cells,
                "rows": total,
                "index_bytes": packed.nbytes,
                "native_index_upload_ms": upload_ms,
                "runs": runs,
                "median": summary,
            },
            indent=2,
        )
        + "\n"
    )
    print(summary, flush=True)


if __name__ == "__main__":
    main()
