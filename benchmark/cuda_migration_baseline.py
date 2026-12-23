"""Reproduce the CUDA result-budget experiment on saved D=96/D=128 indexes.

Run from the repository root with the legacy extension installed. The JSON
report records paired timings, ranking comparisons, quality metrics and input hashes.
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from xtr_warp import XTRWarp, xtr_warp_rs


def sha256(path):
    """Hash the actual input bytes without reading the whole index into RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_qrels(dataset, root):
    """Read binary judgments in the saved query and document order."""
    if dataset in {"quora", "trec-covid"}:
        data = root / dataset
        with (data / "corpus.jsonl").open() as stream:
            pids = {json.loads(line)["_id"]: i for i, line in enumerate(stream)}
        qrels = defaultdict(set)
        with (data / "qrels/test.tsv").open() as stream:
            for row in csv.DictReader(stream, delimiter="\t"):
                if int(row["score"]) > 0:
                    qrels[row["query-id"]].add(pids[row["corpus-id"]])
        with (data / "queries.jsonl").open() as stream:
            return [
                qrels[qid]
                for line in stream
                if (qid := json.loads(line)["_id"]) in qrels
            ]
    data = root / "lotte/lifestyle/dev"
    with (data / "qas.search.jsonl").open() as stream:
        return [set(json.loads(line)["answer_pids"]) for line in stream]


def quality(results, qrels, k):
    """Evaluate recall and nDCG using the returned ranking, including ties."""
    recalls, ndcgs = [], []
    for result, relevant in zip(results, qrels, strict=True):
        if not relevant:
            continue
        hits = [pid in relevant for pid, _ in result]
        recalls.append(sum(hits) / len(relevant))
        dcg = sum(hit / math.log2(rank + 2) for rank, hit in enumerate(hits))
        idcg = sum(1 / math.log2(rank + 2) for rank in range(min(k, len(relevant))))
        ndcgs.append(dcg / idcg)
    return {"recall": statistics.mean(recalls), "ndcg": statistics.mean(ndcgs)}


def compare(left, right):
    """Count order and membership changes and compare shared scores."""
    counts = {"changed_pid_sets": 0, "changed_orders": 0, "tied_cutoff_changes": 0}
    max_score_error = 0.0
    for a, b in zip(left, right, strict=True):
        a_scores, b_scores = dict(a), dict(b)
        if list(a_scores) != list(b_scores):
            counts["changed_orders"] += 1
        if a_scores.keys() != b_scores.keys():
            counts["changed_pid_sets"] += 1
            removed = a_scores.keys() - b_scores.keys()
            added = b_scores.keys() - a_scores.keys()
            changed_scores = {a_scores[pid] for pid in removed} | {
                b_scores[pid] for pid in added
            }
            if len(changed_scores) == 1:
                counts["tied_cutoff_changes"] += 1
        for pid in a_scores.keys() & b_scores.keys():
            max_score_error = max(max_score_error, abs(a_scores[pid] - b_scores[pid]))
    return counts | {"max_shared_score_error": max_score_error}


def main():  # noqa: PLR0915
    """Load the local workload and alternate warmed budget configurations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["quora", "lotte_lifestyle_dev_search"])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds <= 0 or args.top_k <= 0:
        parser.error("rounds and top-k must be positive")

    index_path = Path(".indices") / args.dataset
    query_path = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.pt"
    )
    queries_cpu = torch.load(query_path, map_location="cpu", weights_only=True)
    queries = queries_cpu.to(device="cuda", dtype=torch.float32)
    qrels = load_qrels(args.dataset, Path("evaluation_datasets"))
    if len(qrels) != len(queries):
        error = f"Expected {len(queries)} query judgments, got {len(qrels)}"
        raise ValueError(error)

    idx = XTRWarp(index=str(index_path))
    idx.load("cuda", dtype=torch.float32)
    bound, nprobe, threshold, default_budget, t_prime = idx.optimize_hyperparams(
        args.top_k, queries
    )
    options = {
        "top_k": args.top_k,
        "batch_size": 32,
        "num_threads": 1,
        "show_progress": False,
    }
    warmup = 1024 if args.dataset == "quora" else 64
    budgets = {"default": default_budget, "top_k": args.top_k}
    for budget in budgets.values():
        idx.search(queries[:warmup], max_candidates=budget, **options)
    torch.cuda.synchronize()

    runs = {name: [] for name in budgets}
    first_results = {}
    comparisons = []
    for round_idx in range(args.rounds):
        pair = {}
        order = list(budgets) if round_idx % 2 == 0 else list(reversed(budgets))
        for name in order:
            budget = budgets[name]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            results = idx.search(queries, max_candidates=budget, **options)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            run = {
                "seconds": elapsed,
                "qps": len(queries) / elapsed,
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                **quality(results, qrels, args.top_k),
            }
            if name in first_results:
                run["repeat_comparison"] = compare(first_results[name], results)
            else:
                first_results[name] = results
            runs[name].append(run)
            pair[name] = results
            print(f"round {round_idx + 1} {name}: {run}", flush=True)
        comparisons.append(compare(pair["default"], pair["top_k"]))
        print(comparisons[-1], flush=True)

    idx.free()
    input_files = [query_path, Path(xtr_warp_rs.__file__), index_path / "metadata.json"]
    input_files += sorted(index_path.glob("*.compacted.npy"))
    input_files += [index_path / "centroids.npy", index_path / "bucket_weights.npy"]
    report = {
        "dataset": args.dataset,
        "query_shape": list(queries.shape),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "index_metadata": json.loads((index_path / "metadata.json").read_text()),
        "sha256": {str(path): sha256(path) for path in input_files},
        "options": options
        | {
            "bound": bound,
            "nprobe": nprobe,
            "threshold": threshold,
            "t_prime": t_prime,
        },
        "warmup_queries": warmup,
        "budgets": budgets,
        "runs": runs,
        "pair_comparisons": comparisons,
        "median_qps": {
            name: statistics.median(r["qps"] for r in values)
            for name, values in runs.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    # Freeze a compact set of exact reference queries and ranked outputs for
    # differential tests in a separate environment. The full inputs are
    # identified by their hashes in the JSON report.
    fixtures = {"queries": queries_cpu[:32].numpy()}
    for name, results in first_results.items():
        pids = np.full((len(fixtures["queries"]), args.top_k), -1, dtype=np.int64)
        scores = np.full(pids.shape, -np.inf, dtype=np.float32)
        for i, result in enumerate(results[:32]):
            pids[i, : len(result)] = [pid for pid, _ in result]
            scores[i, : len(result)] = [score for _, score in result]
        fixtures[f"{name}_pids"] = pids
        fixtures[f"{name}_scores"] = scores
    np.savez_compressed(args.output.with_suffix(".npz"), **fixtures)
    print(report["median_qps"], flush=True)


if __name__ == "__main__":
    main()
