"""Compare isolated posting-range scoring on saved queries and indexes."""

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from xtr_warp.hyperparams import optimize
from xtr_warp_cuda_probe import PackedScorer


def selected_cells(index, query, metadata):
    """Use the legacy FP32 centroid-selection policy on one saved query."""
    centroids = torch.from_numpy(np.load(index / "centroids.npy")).float().cuda()
    scores = torch.einsum("td,cd->tc", query, centroids)
    _, nprobe, threshold, _, _ = optimize(metadata, 10, len(query))
    nprobe = min(nprobe, len(centroids))
    best_scores, ids = scores.topk(nprobe, dim=1)
    valid = (query != 0).any(dim=1) & (best_scores[:, 0] >= threshold)
    sizes = np.load(index / "sizes.compacted.npy")
    offsets = np.load(index / "offsets.compacted.npy")
    return [
        (int(offsets[cid]), int(sizes[cid]), token, float(score))
        for token, (token_ids, token_scores, active) in enumerate(
            zip(
                ids.cpu().tolist(),
                best_scores.cpu().tolist(),
                valid.cpu().tolist(),
                strict=True,
            )
        )
        if active
        for cid, score in zip(token_ids, token_scores, strict=True)
    ]


def legacy_score(residuals, query, weights, cells, total, nbits):  # noqa: PLR0913
    """Mirror the legacy CUDA decompressor's expanded residual score path."""
    starts, counts, tokens, centroid_scores = cells
    ends = counts.cumsum(0)
    cell_ids = torch.arange(len(counts), device="cuda", dtype=torch.int64)
    candidate_cells = cell_ids.repeat_interleave(counts, output_size=total)
    starts_in_output = (ends - counts).repeat_interleave(counts, output_size=total)
    begins = starts.repeat_interleave(counts, output_size=total)
    indices = (
        begins
        + torch.arange(total, device="cuda", dtype=torch.int64)
        - starts_in_output
    )
    packed = residuals.index_select(0, indices)
    swapped = ((packed & 0xAA) >> 1) | ((packed & 0x55) << 1)
    if nbits == 4:
        swapped = ((swapped & 0xCC) >> 2) | ((swapped & 0x33) << 2)
        codes = torch.stack((swapped >> 4, swapped & 15), dim=-1)
    else:
        codes = torch.stack(
            (swapped >> 6, (swapped >> 4) & 3, (swapped >> 2) & 3, swapped & 3), dim=-1
        )
    query_per_candidate = query.index_select(0, tokens.index_select(0, candidate_cells))
    weight_per_candidate = weights.index_select(0, codes.to(torch.int32).view(-1)).view(
        total, query.shape[1]
    )
    scores = torch.einsum("td,td->t", query_per_candidate, weight_per_candidate)
    return scores + centroid_scores.index_select(0, candidate_cells)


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
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.pt"
    )
    query_np = (
        torch.load(query_path, map_location="cpu", weights_only=True)[args.query_index]
        .float()
        .contiguous()
        .numpy()
    )
    weight_np = np.load(index / "bucket_weights.npy").astype(np.float32)
    query = torch.from_numpy(query_np).cuda()
    weights = torch.from_numpy(weight_np).cuda()
    cells = selected_cells(index, query, metadata)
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
    # Copy-on-write mapping: neither scorer modifies the saved index.
    legacy_residuals = torch.from_numpy(packed).cuda()
    starts, counts, tokens, centroid_scores = zip(*cells, strict=True)
    device_cells = (
        torch.tensor(starts, dtype=torch.int64, device="cuda"),
        torch.tensor(counts, dtype=torch.int64, device="cuda"),
        torch.tensor(tokens, dtype=torch.int64, device="cuda"),
        torch.tensor(centroid_scores, dtype=torch.float32, device="cuda"),
    )

    def legacy_run() -> tuple[np.ndarray, dict[str, float | int]]:
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        started = time.perf_counter()
        start.record()
        scores = legacy_score(
            legacy_residuals, query, weights, device_cells, total, metadata["nbits"]
        )
        end.record()
        result = scores.cpu().numpy()
        torch.cuda.synchronize()
        return result, {
            "wall_ms": 1000 * (time.perf_counter() - started),
            "gpu_ms": start.elapsed_time(end),
            "scratch_bytes": torch.cuda.max_memory_allocated() - base,
        }

    def native_run(variant: str) -> tuple[np.ndarray, dict[str, float | int]]:
        torch.cuda.synchronize()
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

    methods = {"legacy": legacy_run, "thread": lambda: native_run("thread")}
    if metadata["dim"] == 128:
        methods["warp"] = lambda: native_run("warp")
    reference, _ = legacy_run()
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
                "gpu": torch.cuda.get_device_name(),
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
