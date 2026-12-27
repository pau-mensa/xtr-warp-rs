"""Measure public search from saved indexes in one isolated process per run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import struct
import threading
import time
from pathlib import Path

import numpy as np
import psutil

LOTTE = "lotte_lifestyle_dev_search"
MIB = 1024**2
FIXED = {
    "nprobe": 4,
    "bound": 128,
    "t_prime": 8000,
    "centroid_score_threshold": 0.4,
    "max_candidates": 256,
    "batch_size": 8,
}


class MemorySampler:
    """Sample absolute process-tree RSS and process VRAM outside timed rounds."""

    def __init__(self, use_gpu: bool) -> None:
        self.process = psutil.Process()
        self.nvml = None
        self.devices = []
        if use_gpu:
            import pynvml

            pynvml.nvmlInit()
            self.nvml = pynvml
            self.devices = [
                pynvml.nvmlDeviceGetHandleByIndex(i)
                for i in range(pynvml.nvmlDeviceGetCount())
            ]
        self.rss = 0
        self.vram = 0
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.sample_until_stopped)
        self.error = None

    def read(self) -> tuple[int, int]:
        processes = [self.process, *self.process.children(recursive=True)]
        rss = 0
        for process in processes:
            try:
                rss += process.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        pids = {process.pid for process in processes}
        vram = sum(
            process.usedGpuMemory
            for device in self.devices
            for process in self.nvml.nvmlDeviceGetComputeRunningProcesses(device)
            if process.pid in pids
        )
        return rss, vram

    def sample(self) -> None:
        rss, vram = self.read()
        self.rss = max(self.rss, rss)
        self.vram = max(self.vram, vram)

    def sample_until_stopped(self) -> None:
        try:
            while not self.stopped.wait(0.005):
                self.sample()
        except Exception as error:
            self.error = error

    def __enter__(self) -> MemorySampler:
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.stopped.set()
        self.thread.join()
        try:
            if self.error is not None:
                raise self.error
            self.sample()
        finally:
            if self.nvml is not None:
                self.nvml.nvmlShutdown()


def relevance_at_10(dataset: str, selected: np.ndarray, results: list) -> dict:
    if dataset == LOTTE:
        base = Path("evaluation_datasets/lotte/lifestyle/dev")
        with (base / "collection.tsv").open() as source:
            documents = [line.split("\t", 1)[0] for line in source]
        with (base / "questions.search.tsv").open() as source:
            queries = [line.split("\t", 1)[0] for line in source]
        with (base / "qas.search.jsonl").open() as source:
            rows = map(json.loads, source)
            qrels = {
                str(row["qid"]): dict.fromkeys(map(str, row["answer_pids"]), 1)
                for row in rows
            }
    else:
        base = Path("evaluation_datasets") / dataset
        with (base / "corpus.jsonl").open() as source:
            documents = [json.loads(line)["_id"] for line in source]
        qrels = {}
        with (base / "qrels/test.tsv").open() as source:
            rows = csv.reader(source, delimiter="\t")
            next(rows)
            for qid, pid, relevance in rows:
                qrels.setdefault(qid, {})[pid] = int(relevance)
        queries = list(qrels)
    if len(queries) <= int(selected[-1]):
        raise ValueError(f"{dataset} query cache and qrels have different lengths")
    recalls, ndcgs = [], []
    for query, ranking in zip(selected, results, strict=True):
        qid = queries[query]
        labels = qrels[qid]
        ideal = sorted((score for score in labels.values() if score > 0), reverse=True)
        if not ideal:
            continue
        ranked = [
            documents[int(pid)] for pid, _ in ranking if 0 <= pid < len(documents)
        ]
        if dataset != LOTTE:
            ranked = [pid for pid in ranked if pid != qid]
        relevance = [labels.get(pid, 0) for pid in ranked[:10]]
        dcg = sum(score / math.log2(rank + 2) for rank, score in enumerate(relevance))
        idcg = sum(score / math.log2(rank + 2) for rank, score in enumerate(ideal[:10]))
        recalls.append(sum(score > 0 for score in relevance) / len(ideal))
        ndcgs.append(dcg / idcg)
    return {
        "judged_queries": len(recalls),
        "recall@10": statistics.mean(recalls),
        "ndcg@10": statistics.mean(ndcgs),
    }


def digests(results: list) -> tuple[str, str]:
    ids, scores = hashlib.sha256(), hashlib.sha256()
    for ranking in results:
        ids.update(struct.pack("<I", len(ranking)))
        scores.update(struct.pack("<I", len(ranking)))
        for pid, score in ranking:
            ids.update(struct.pack("<q", pid))
            scores.update(struct.pack("<f", score))
    return ids.hexdigest(), scores.hexdigest()


def measure(args: argparse.Namespace) -> dict:
    use_gpu = args.device != "cpu"
    source = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.npy"
    )
    cached = np.load(source, mmap_mode="r")
    count = min(args.queries, len(cached)) if args.queries else len(cached)
    selected = np.linspace(0, len(cached) - 1, num=count, dtype=int)
    queries = cached[selected]
    if args.engine == "fast-plaid":
        import torch
        from fast_plaid.search import FastPlaid

        torch.set_num_threads(1)
        tensor_queries = torch.from_numpy(queries)

        def load():
            return FastPlaid(str(args.index), "cuda:0" if use_gpu else "cpu")

        def search(index, offset, end):
            return index.search(
                tensor_queries[offset:end],
                top_k=10,
                n_ivf_probe=8,
                n_full_scores=4096,
                n_processes=args.threads,
                show_progress=False,
            )
    else:
        from xtr_warp import XTRWarp

        device = {"cuda:0": 0.1, "cpu": 0.9} if args.device == "hybrid" else args.device
        options = dict(FIXED) if args.fixed else {}
        if args.workspace_bytes:
            options["cuda_workspace_bytes"] = args.workspace_bytes
        if args.filtered:
            options["subset"] = list(range(10_000))

        def load():
            return XTRWarp(args.index).load(device, mmap=not args.owned)

        def search(index, offset, end):
            return index.search(
                queries[offset:end], top_k=10, num_threads=args.threads, **options
            )

    with MemorySampler(use_gpu) as loading:
        rss_before, vram_before = loading.read()
        start = time.perf_counter()
        index = load()
        load_seconds = time.perf_counter() - start
    with MemorySampler(use_gpu) as searching:
        resident_rss, resident_vram = searching.read()
        start = time.perf_counter()
        search(index, 0, 1)
        first_seconds = time.perf_counter() - start
        search(index, 0, count)
    latency = []
    for i in range(min(args.latency_queries, count)):
        start = time.perf_counter()
        search(index, i, i + 1)
        latency.append((time.perf_counter() - start) * 1000)
    seconds = []
    for _ in range(args.rounds):
        start = time.perf_counter()
        results = search(index, 0, count)
        seconds.append(time.perf_counter() - start)
    assert len(results) == count
    ids, scores = digests(results)
    report = {
        "dataset": args.dataset,
        "engine": args.engine,
        "device": args.device,
        "threads": args.threads,
        "queries": count,
        "available_queries": len(cached),
        "dim": int(queries.shape[-1]),
        "qps": count / statistics.median(seconds),
        "seconds": seconds,
        "load_seconds": load_seconds,
        "first_query_ms": first_seconds * 1000,
        "rss_before_load_mib": rss_before / MIB,
        "vram_before_load_mib": vram_before / MIB,
        "rss_after_load_mib": resident_rss / MIB,
        "vram_after_load_mib": resident_vram / MIB,
        "load_peak_rss_mib": loading.rss / MIB,
        "load_peak_vram_mib": loading.vram / MIB,
        "search_peak_rss_mib": searching.rss / MIB,
        "search_peak_vram_mib": searching.vram / MIB,
        "ordered_pid_sha256": ids,
        "score_sha256": scores,
        "workspace_bytes": args.workspace_bytes,
        "filtered": args.filtered,
        "fixed": args.fixed,
        "owned": args.owned,
    }
    if latency:
        report["latency_ms"] = {
            f"p{p}": float(np.percentile(latency, p)) for p in (50, 95, 99)
        }
        report["latency_queries"] = len(latency)
    if args.quality:
        report["quality"] = relevance_at_10(args.dataset, selected, results)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset")
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--engine", choices=("xtr-warp", "fast-plaid"), default="xtr-warp"
    )
    parser.add_argument("--device", choices=("cpu", "cuda:0", "hybrid"), default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--queries",
        type=int,
        default=0,
        help="Query sample size, with 0 for all queries",
    )
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--latency-queries", type=int, default=0)
    parser.add_argument("--workspace-bytes", type=int)
    parser.add_argument("--owned", action="store_true")
    parser.add_argument("--filtered", action="store_true")
    parser.add_argument("--fixed", action="store_true")
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1 or args.threads < 1:
        parser.error("Rounds and threads must be positive")
    if args.queries < 0 or args.latency_queries < 0:
        parser.error("Query counts must be nonnegative")
    if args.workspace_bytes is not None and args.workspace_bytes < 1:
        parser.error("Workspace bytes must be positive")
    if args.engine == "fast-plaid" and (
        args.device == "hybrid"
        or args.owned
        or args.filtered
        or args.fixed
        or args.workspace_bytes
    ):
        parser.error("The selected option requires the XTR-WARP engine")
    result = measure(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
