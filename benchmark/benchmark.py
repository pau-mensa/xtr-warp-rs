import argparse
import gc
import json
import math
import os
import statistics
import threading
import time
from contextlib import contextmanager, nullcontext
from tempfile import TemporaryDirectory
from pathlib import Path

import yaml

import numpy as np
import psutil
from xtr_warp import xtr_warp_rs
from xtr_warp.evaluation import evaluate, load_beir
from xtr_warp.search import XTRWarp

_PROCESS = psutil.Process(os.getpid())


def _iter_process_tree():
    yield _PROCESS
    for child in _PROCESS.children(recursive=True):
        yield child


def get_cpu_memory_mb():
    total = 0
    for proc in _iter_process_tree():
        try:
            total += proc.memory_info().rss
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return total / 1024 / 1024


def _gpu_free_bytes():
    try:
        return sum(
            xtr_warp_rs.cuda_free_bytes(ordinal)
            for ordinal in range(xtr_warp_rs.cuda_device_count())
        )
    except RuntimeError:
        return 0


def get_stable_baseline():
    gc.collect()

    readings = []
    for _ in range(10):
        readings.append(get_cpu_memory_mb())
        time.sleep(0.02)
    return statistics.median(readings)


class MemoryMonitor:
    def __init__(self, sample_interval=0.005, *, cuda=False):
        self.cuda = cuda
        self.gpu_baseline = 0
        self.cpu_baseline = None
        self.cpu_peak = 0
        self.gpu_peak = 0
        self.cpu_samples = []
        self.sample_interval = sample_interval
        self.monitoring = False
        self.monitor_thread = None
        self.start_time = None

    def _monitor(self):
        while self.monitoring:
            current_cpu = get_cpu_memory_mb()
            current_gpu = (
                (self.gpu_baseline - _gpu_free_bytes()) / 2**20 if self.cuda else 0
            )

            self.cpu_samples.append(current_cpu)
            if current_cpu > self.cpu_peak:
                self.cpu_peak = current_cpu
            if current_gpu > self.gpu_peak:
                self.gpu_peak = current_gpu

            time.sleep(self.sample_interval)

    def _sample_baseline(self, samples=5):
        readings = []
        for _ in range(samples):
            readings.append(get_cpu_memory_mb())
            time.sleep(self.sample_interval)
        return statistics.median(readings) if readings else 0

    def start(self):
        gc.collect()
        self.gpu_baseline = _gpu_free_bytes() if self.cuda else 0

        self.cpu_baseline = self._sample_baseline()
        self.cpu_peak = self.cpu_baseline
        self.monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitor, daemon=True)
        self.monitor_thread.start()
        time.sleep(self.sample_interval)
        self.start_time = time.time()

    def stop(self):
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)

        current_cpu = get_cpu_memory_mb()
        self.cpu_samples.append(current_cpu)
        if current_cpu > self.cpu_peak:
            self.cpu_peak = current_cpu

        gc.collect()

        final_cpu_peak = self.cpu_peak
        final_gpu_peak = self.gpu_peak

        cpu_baseline = self.cpu_baseline if self.cpu_baseline is not None else 0
        cpu_p95 = _percentile(self.cpu_samples, 0.95)
        cpu_increase = max(0, cpu_p95 - cpu_baseline)
        cpu_peak_increase = max(0, final_cpu_peak - cpu_baseline)

        duration = time.time() - self.start_time if self.start_time else 0

        return {
            "cpu_peak_mb": round(final_cpu_peak, 2),
            "cpu_p95_mb": round(cpu_p95, 2),
            "cpu_increase_peak_mb": round(cpu_peak_increase, 2),
            "cpu_increase_mb": round(cpu_increase, 2),
            "gpu_peak_mb": round(final_gpu_peak, 2),
            "gpu_increase_mb": round(final_gpu_peak, 2),
            "duration_seconds": round(duration, 3),
        }


def _percentile(values, percentile):
    if not values:
        return 0
    if percentile <= 0:
        return min(values)
    if percentile >= 1:
        return max(values)
    sorted_vals = sorted(values)
    k = (len(sorted_vals) - 1) * percentile
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return sorted_vals[int(k)]
    return sorted_vals[f] * (c - k) + sorted_vals[c] * (k - f)


QUERY_LENGTH = {
    "quora": 32,
    "climate-fever": 64,
    "nq": 32,
    "msmarco": 32,
    "hotpotqa": 32,
    "nfcorpus": 32,
    "scifact": 48,
    "trec-covid": 48,
    "fiqa": 32,
    "arguana": 64,
    "scidocs": 48,
    "dbpedia-entity": 32,
    "webis-touche2020": 32,
    "fever": 32,
}


def _embedding_chunk_sort_key(path: str) -> tuple[int, int | str]:
    name = os.path.basename(path)
    if name.endswith(".doclens.npy"):
        name = name[: -len(".doclens.npy")]
    elif name.endswith(".npy"):
        name = name[: -len(".npy")]
    parts = name.rsplit("_", 1)
    if len(parts) == 2 and parts[1].isdigit():
        return (0, int(parts[1]))
    return (1, name)


def _load_documents_embeddings(embeddings_dir: Path) -> list[np.ndarray]:
    documents_embeddings = []
    sidecars = sorted(
        embeddings_dir.glob("*.doclens.npy"), key=_embedding_chunk_sort_key
    )
    for sidecar in sidecars:
        flat = np.load(
            sidecar.with_name(sidecar.name.removesuffix(".doclens.npy") + ".npy"),
            mmap_mode="r",
        )
        counter = 0
        for doc_len in np.load(sidecar):
            documents_embeddings.append(flat[counter : counter + doc_len])
            counter += doc_len
    return documents_embeddings


@contextmanager
def _document_cache(root):
    """Expose just paired document arrays to the streaming index reader."""
    with TemporaryDirectory(prefix="xtr-warp-benchmark-") as directory:
        path = Path(directory)
        for sidecar in root.glob("*.doclens.npy"):
            values = sidecar.with_name(
                sidecar.name.removesuffix(".doclens.npy") + ".npy"
            )
            for source in (values, sidecar):
                (path / source.name).symlink_to(source.resolve())
        yield path


def measure_single_query_latency(
    queries_embeddings,
    search_fn,
    *,
    num_samples: int = 200,
    warmup: int = 20,
):
    """Measure per-query latency over `num_samples` sequential 1-query searches.

    Each iteration submits exactly one query and waits for its result before
    starting the next — this is the opposite of the throughput benchmark's
    batch workload. Search returns ranked results on the host.

    `search_fn(query_tensor)` is a framework-specific closure that performs
    exactly one search — callers bind their own config (num_threads, nprobe,
    n_ivf_probe, etc.) inside the closure.

    `warmup` iterations are run first and discarded; they're noisy from
    CUDA context/JIT init, caching-allocator warmup, and cold page faults.

    Note: 200 samples gives decent p50/p95, only marginal p99 (two samples
    in the tail). Fine as a rough picture; raise `num_samples` to 1000+
    for tight p99.

    Returns a dict of stats in milliseconds.
    """
    n_queries = queries_embeddings.shape[0]
    if n_queries == 0:
        return None

    latencies_ms: list[float] = []
    total_iters = num_samples + warmup

    for i in range(total_iters):
        # Cycle through available queries so the same one isn't reused,
        # which could unfairly benefit any caching path.
        q = queries_embeddings[i % n_queries : (i % n_queries) + 1]

        t0 = time.perf_counter()
        _ = search_fn(q)
        t1 = time.perf_counter()

        if i >= warmup:
            latencies_ms.append((t1 - t0) * 1000.0)

    arr = np.array(latencies_ms)
    return {
        "samples": int(len(latencies_ms)),
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "min_ms": float(arr.min()),
        "max_ms": float(arr.max()),
    }


def run_xtr_warp(
    config,
    documents,
    queries,
    qrels,
    documents_ids,
    embeddings_source,
    queries_embeddings,
    dataset_name,
):
    print(f"\n=== 🚀 XTR-Warp Evaluation ===")

    pre_index_memory = get_stable_baseline()
    print(f"🧠 Memory before XTR-Warp index: {pre_index_memory:.2f} MB")

    index_dir = os.path.join(".indices", dataset_name)
    index = XTRWarp(index=index_dir)

    print(f"🏗️  Building index for {dataset_name}...")
    # print(f"Document shape: {documents_embeddings[0].shape}")

    index_monitor = MemoryMonitor(cuda=str(config["device"]).startswith("cuda"))
    index_monitor.start()

    start_index = time.time()
    if not config.get("reuse_index", False):
        index.create(
            embeddings_source=embeddings_source,  # embeddings_path,
            kmeans_niters=4,
            # n_samples_kmeans=10_000,
            max_points_per_centroid=256,
            nbits=4,
            seed=42,
            device=config["device"],
        )
    end_index = time.time()

    index_memory = index_monitor.stop()
    indexing_time = end_index - start_index

    print(f"\t✅ {dataset_name} indexing: {indexing_time:.2f} seconds")
    print(
        f"🧠 Indexing memory - CPU (p95): +{index_memory['cpu_increase_mb']:.2f} MB, "
        f"CPU peak: +{index_memory['cpu_increase_peak_mb']:.2f} MB, "
        f"GPU: +{index_memory['gpu_increase_mb']:.2f} MB"
    )

    print(f"🔍 Searching on {dataset_name}...")

    precision_dtype = config["precision"]
    index.load(config["device"], dtype=precision_dtype, mmap=config.get("mmap", False))

    search_monitor = MemoryMonitor(cuda=str(config["device"]).startswith("cuda"))
    search_monitor.start()

    start_search = time.time()
    scores = index.search(
        queries_embeddings=queries_embeddings,
        top_k=config["top_k"],
        num_threads=config.get("num_threads", 1),
        batch_size=4096,
        nprobe=config.get("nprobe"),
        bound=config.get("bound"),
        t_prime=config.get("t_prime"),
        max_candidates=config.get("max_candidates"),
        centroid_score_threshold=config.get("centroid_score_threshold"),
    )
    end_search = time.time()
    search_time = end_search - start_search

    search_memory = search_monitor.stop()
    print(
        f"🧠 Search memory - CPU (p95): +{search_memory['cpu_increase_mb']:.2f} MB, "
        f"CPU peak: +{search_memory['cpu_increase_peak_mb']:.2f} MB, "
        f"GPU: +{search_memory['gpu_increase_mb']:.2f} MB"
    )

    large_queries_embeddings = np.concatenate(
        ([queries_embeddings] * ((1000 // queries_embeddings.shape[0]) + 1))[:1000]
    )[:10000]

    print(
        f"🔍 {large_queries_embeddings.shape[0]} queries on {dataset_name} - {large_queries_embeddings.shape}..."
    )
    start_search = time.time()
    _ = index.search(
        queries_embeddings=large_queries_embeddings,
        top_k=config["top_k"],
        num_threads=config.get("num_threads", 1),
        nprobe=config.get("nprobe"),
        bound=config.get("bound"),
        t_prime=config.get("t_prime"),
        max_candidates=config.get("max_candidates"),
        centroid_score_threshold=config.get("centroid_score_threshold"),
        batch_size=config.get("batch_size", 8192),
    )
    end_search = time.time()
    heavy_search_time = end_search - start_search
    queries_per_second = large_queries_embeddings.shape[0] / heavy_search_time
    print(
        f"\t✅ {dataset_name} search: {heavy_search_time:.2f} seconds ({queries_per_second:.2f} QPS)"
    )

    # Single-query latency: 200 sequential searches, 20 warmup.
    print(
        f"🔬 Measuring single-query latency on {dataset_name} "
        f"(200 sequential searches, 20 warmup)..."
    )

    def _xtr_warp_single_search(q):
        return index.search(
            queries_embeddings=q,
            top_k=config["top_k"],
            num_threads=config.get("num_threads", 1),
            nprobe=config.get("nprobe"),
            bound=config.get("bound"),
            t_prime=config.get("t_prime"),
            max_candidates=config.get("max_candidates"),
            centroid_score_threshold=config.get("centroid_score_threshold"),
            batch_size=1,
        )

    latency_stats = measure_single_query_latency(
        queries_embeddings, _xtr_warp_single_search, num_samples=200, warmup=20
    )
    if latency_stats is not None:
        print(
            f"\t✅ {dataset_name} latency (ms): "
            f"p50={latency_stats['p50_ms']:.2f}  "
            f"p95={latency_stats['p95_ms']:.2f}  "
            f"p99={latency_stats['p99_ms']:.2f}  "
            f"mean={latency_stats['mean_ms']:.2f}  "
            f"min={latency_stats['min_ms']:.2f}  "
            f"max={latency_stats['max_ms']:.2f}  "
            f"(n={latency_stats['samples']})"
        )

    results = []
    for (query_id, _), query_scores in zip(queries.items(), scores, strict=True):
        results.append(
            [
                {"id": documents_ids[document_id], "score": score}
                for document_id, score in query_scores
                if documents_ids[document_id] != query_id
            ]
        )

    print(f"📊 Calculating metrics for {dataset_name}...")
    evaluation_scores = evaluate(
        scores=results,
        qrels=qrels,
        queries=list(queries.values()),
        metrics=["map", "ndcg@10", "ndcg@100", "recall@10", "recall@100"],
    )

    print(f"\n--- 📈 Final Scores for {dataset_name} ---")
    print(evaluation_scores)

    output_data = {
        "dataset": dataset_name,
        "framework": "xtr-warp",
        "config": config,
        "indexing": round(indexing_time, 3),
        "search": round(search_time, 3),
        "qps": round(queries_per_second, 2),
        "size": len(documents),
        "queries": len(queries),
        "scores": evaluation_scores,
        "latency": latency_stats,
        "memory": {
            "indexing": {
                "cpu_increase_mb": index_memory["cpu_increase_mb"],
                "cpu_increase_peak_mb": index_memory["cpu_increase_peak_mb"],
                "cpu_peak_mb": index_memory["cpu_peak_mb"],
                "cpu_p95_mb": index_memory["cpu_p95_mb"],
                "gpu_increase_mb": index_memory["gpu_increase_mb"],
            },
            "search": {
                "cpu_increase_mb": search_memory["cpu_increase_mb"],
                "cpu_increase_peak_mb": search_memory["cpu_increase_peak_mb"],
                "cpu_peak_mb": search_memory["cpu_peak_mb"],
                "cpu_p95_mb": search_memory["cpu_p95_mb"],
                "gpu_increase_mb": search_memory["gpu_increase_mb"],
            },
        },
    }

    return output_data


def run_pylate(
    config,
    documents,
    queries,
    qrels,
    documents_embeddings,
    queries_embeddings,
    dataset_name,
    output_dir,
):
    print(f"\n=== 🚀 Pylate Evaluation ===")

    from pylate import evaluation as pylate_evaluation
    from pylate import indexes, retrieve

    pre_index_memory = get_stable_baseline()
    print(f"🧠 Memory before Pylate index: {pre_index_memory:.2f} MB")

    index_dir = os.path.join(output_dir, f"{dataset_name}_pylate")
    index = indexes.PLAID(
        override=True,
        index_name=index_dir,
        embedding_size=config["embedding_size"],
        nbits=4,
        device=config["device"],
    )

    retriever = retrieve.ColBERT(index=index)

    index_monitor = MemoryMonitor(cuda=str(config["device"]).startswith("cuda"))
    index_monitor.start()

    start = time.time()
    index.add_documents(
        documents_ids=[document["id"] for document in documents],
        documents_embeddings=documents_embeddings,
    )
    end = time.time()

    index_memory = index_monitor.stop()
    indexing_time = end - start

    print(f"\t✅ {dataset_name} indexing: {indexing_time:.2f} seconds")
    print(
        f"🧠 Indexing memory - CPU (p95): +{index_memory['cpu_increase_mb']:.2f} MB, "
        f"CPU peak: +{index_memory['cpu_increase_peak_mb']:.2f} MB, "
        f"GPU: +{index_memory['gpu_increase_mb']:.2f} MB"
    )

    search_monitor = MemoryMonitor(cuda=str(config["device"]).startswith("cuda"))
    search_monitor.start()

    start = time.time()
    scores = retriever.retrieve(
        queries_embeddings=queries_embeddings, k=config["top_k"]
    )
    end = time.time()
    search_time = end - start

    search_memory = search_monitor.stop()
    print(f"🔍 Pylate search on {dataset_name}: {search_time:.2f} seconds")
    print(
        f"🧠 Search memory - CPU (p95): +{search_memory['cpu_increase_mb']:.2f} MB, "
        f"CPU peak: +{search_memory['cpu_increase_peak_mb']:.2f} MB, "
        f"GPU: +{search_memory['gpu_increase_mb']:.2f} MB"
    )

    large_queries_embeddings = np.concatenate(
        ([queries_embeddings] * ((1000 // queries_embeddings.shape[0]) + 1))[:1000]
    )

    start = time.time()
    _ = retriever.retrieve(
        queries_embeddings=large_queries_embeddings, k=config["top_k"]
    )
    end = time.time()
    heavy_search_time = end - start
    queries_per_second = large_queries_embeddings.shape[0] / heavy_search_time

    for (query_id, query), query_scores in zip(queries.items(), scores):
        for score in query_scores:
            if score["id"] == query_id:
                query_scores.remove(score)

    evaluation_scores = pylate_evaluation.evaluate(
        scores=scores,
        qrels=qrels,
        queries=list(queries.values()),
        metrics=["map", "ndcg@10", "ndcg@100", "recall@10", "recall@100"],
    )

    print(f"\n--- 📈 Final Scores for {dataset_name} (Pylate) ---")
    print(evaluation_scores)

    output_data = {
        "dataset": dataset_name,
        "framework": "pylate",
        "config": config,
        "indexing": round(indexing_time, 3),
        "search": round(search_time, 3),
        "qps": round(queries_per_second, 2),
        "size": len(documents),
        "queries": len(queries),
        "scores": evaluation_scores,
        "memory": {
            "indexing": {
                "cpu_increase_mb": index_memory["cpu_increase_mb"],
                "cpu_increase_peak_mb": index_memory["cpu_increase_peak_mb"],
                "cpu_peak_mb": index_memory["cpu_peak_mb"],
                "cpu_p95_mb": index_memory["cpu_p95_mb"],
                "gpu_increase_mb": index_memory["gpu_increase_mb"],
            },
            "search": {
                "cpu_increase_mb": search_memory["cpu_increase_mb"],
                "cpu_increase_peak_mb": search_memory["cpu_increase_peak_mb"],
                "cpu_peak_mb": search_memory["cpu_peak_mb"],
                "cpu_p95_mb": search_memory["cpu_p95_mb"],
                "gpu_increase_mb": search_memory["gpu_increase_mb"],
            },
        },
    }

    return output_data


def run_fast_plaid(
    config,
    documents,
    queries,
    qrels,
    documents_ids,
    documents_embeddings,
    queries_embeddings,
    dataset_name,
    output_dir,
):
    from fast_plaid import search

    print("\n=== 🚀 FastPlaid Evaluation ===")

    pre_index_memory = get_stable_baseline()
    print(f"🧠 Memory before FastPlaid index: {pre_index_memory:.2f} MB")

    index_dir = os.path.join(output_dir, dataset_name)
    index = search.FastPlaid(index=index_dir, device=config["device"])

    print(f"🏗️  Building index for {dataset_name}...")

    index_monitor = MemoryMonitor(cuda=str(config["device"]).startswith("cuda"))
    index_monitor.start()

    start_index = time.time()
    index.create(documents_embeddings=documents_embeddings, kmeans_niters=4)
    end_index = time.time()

    index_memory = index_monitor.stop()
    indexing_time = end_index - start_index

    print(f"\t✅ {dataset_name} indexing: {indexing_time:.2f} seconds")
    print(
        f"🧠 Indexing memory - CPU (p95): +{index_memory['cpu_increase_mb']:.2f} MB, "
        f"CPU peak: +{index_memory['cpu_increase_peak_mb']:.2f} MB, "
        f"GPU: +{index_memory['gpu_increase_mb']:.2f} MB"
    )

    print(f"🔍 Searching on {dataset_name}...")

    search_monitor = MemoryMonitor(cuda=str(config["device"]).startswith("cuda"))
    search_monitor.start()

    start_search = time.time()
    scores = index.search(
        queries_embeddings=queries_embeddings,
        top_k=config["top_k"],
        n_ivf_probe=config.get("n_ivf_probe", 8),
        n_full_scores=config.get("n_full_scores", 4096),
        n_processes=config.get("n_processes", 1),
    )
    end_search = time.time()
    search_time = end_search - start_search

    search_memory = search_monitor.stop()
    print(
        f"🧠 Search memory - CPU (p95): +{search_memory['cpu_increase_mb']:.2f} MB, "
        f"CPU peak: +{search_memory['cpu_increase_peak_mb']:.2f} MB, "
        f"GPU: +{search_memory['gpu_increase_mb']:.2f} MB"
    )

    large_queries_embeddings = np.concatenate(
        ([queries_embeddings] * ((1000 // queries_embeddings.shape[0]) + 1))[:1000]
    )

    print(f"🔍 {queries_embeddings.shape[0]} queries on {dataset_name}...")
    start_search = time.time()
    _ = index.search(
        queries_embeddings=large_queries_embeddings,
        top_k=config["top_k"],
        n_ivf_probe=config["n_ivf_probe"],
        n_processes=config.get("n_processes", 1),
    )
    end_search = time.time()
    heavy_search_time = end_search - start_search
    queries_per_second = large_queries_embeddings.shape[0] / heavy_search_time
    print(
        f"\t✅ {dataset_name} search: {heavy_search_time:.2f} seconds ({queries_per_second:.2f} QPS)"
    )

    # Single-query latency: 200 sequential searches, 20 warmup.
    print(
        f"🔬 Measuring single-query latency on {dataset_name} "
        f"(200 sequential searches, 20 warmup)..."
    )

    def _fast_plaid_single_search(q):
        return index.search(
            queries_embeddings=q,
            top_k=config["top_k"],
            n_ivf_probe=config.get("n_ivf_probe", 8),
            n_full_scores=config.get("n_full_scores", 4096),
            n_processes=config.get("n_processes", 1),
        )

    latency_stats = measure_single_query_latency(
        queries_embeddings, _fast_plaid_single_search, num_samples=200, warmup=20
    )
    if latency_stats is not None:
        print(
            f"\t✅ {dataset_name} latency (ms): "
            f"p50={latency_stats['p50_ms']:.2f}  "
            f"p95={latency_stats['p95_ms']:.2f}  "
            f"p99={latency_stats['p99_ms']:.2f}  "
            f"mean={latency_stats['mean_ms']:.2f}  "
            f"min={latency_stats['min_ms']:.2f}  "
            f"max={latency_stats['max_ms']:.2f}  "
            f"(n={latency_stats['samples']})"
        )

    results = []
    for (query_id, _), query_scores in zip(queries.items(), scores, strict=True):
        results.append(
            [
                {"id": documents_ids[document_id], "score": score}
                for document_id, score in query_scores
                if documents_ids[document_id] != query_id
            ]
        )

    print(f"📊 Calculating metrics for {dataset_name}...")
    evaluation_scores = evaluate(
        scores=results,
        qrels=qrels,
        queries=list(queries.values()),
        metrics=["map", "ndcg@10", "ndcg@100", "recall@10", "recall@100"],
    )

    print(f"\n--- 📈 Final Scores for {dataset_name} ---")
    print(evaluation_scores)

    output_data = {
        "dataset": dataset_name,
        "framework": "fast-plaid",
        "config": config,
        "indexing": round(indexing_time, 3),
        "search": round(search_time, 3),
        "qps": round(queries_per_second, 2),
        "size": len(documents),
        "queries": len(queries),
        "scores": evaluation_scores,
        "latency": latency_stats,
        "memory": {
            "indexing": {
                "cpu_increase_mb": index_memory["cpu_increase_mb"],
                "cpu_increase_peak_mb": index_memory["cpu_increase_peak_mb"],
                "cpu_peak_mb": index_memory["cpu_peak_mb"],
                "cpu_p95_mb": index_memory["cpu_p95_mb"],
                "gpu_increase_mb": index_memory["gpu_increase_mb"],
            },
            "search": {
                "cpu_increase_mb": search_memory["cpu_increase_mb"],
                "cpu_increase_peak_mb": search_memory["cpu_increase_peak_mb"],
                "cpu_peak_mb": search_memory["cpu_peak_mb"],
                "cpu_p95_mb": search_memory["cpu_p95_mb"],
                "gpu_increase_mb": search_memory["gpu_increase_mb"],
            },
        },
    }

    return output_data


def main():
    parser = argparse.ArgumentParser(
        description="Run benchmark experiments from YAML configuration files."
    )
    parser.add_argument(
        "config",
        type=str,
        help="Path to YAML configuration file (e.g., benchmark/experiments/xtr-warp_0.yaml)",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Name of the dataset to process from the BEIR benchmark.",
    )
    parser.add_argument(
        "--n-docs",
        type=int,
        default=None,
        help="Limit the number of documents to embed (useful for testing before full evaluation).",
    )
    parser.add_argument(
        "--n-queries",
        type=int,
        default=None,
        help="Limit the number of queries to test (useful for testing before full evaluation).",
    )
    parser.add_argument(
        "--docs-per-file",
        type=int,
        default=None,
        help="How many docs per tensor we want to split the dataset to. Ignored if the embeddings are already cached.",
    )
    parser.add_argument(
        "--stream",
        action="store_true",
        default=False,
        help="Whether to use streaming for efficient memory usage if possible",
    )
    parser.add_argument(
        "--reuse-index", action="store_true", help="Search an existing XTR-WARP index"
    )
    args = parser.parse_args()
    if args.reuse_index and (
        args.n_docs is not None or not Path(args.config).stem.startswith("xtr-warp_")
    ):
        parser.error(
            "--reuse-index requires an XTR-WARP config and the original document set"
        )

    config_path = Path(args.config)
    config_name = config_path.stem
    framework, experiment_id = config_name.rsplit("_", 1)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    config["reuse_index"] = args.reuse_index

    dataset_name = args.dataset
    experiments_dir = Path(config_path).parent
    results_dir = experiments_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"🚀 Starting evaluation for dataset: {dataset_name}")
    print(f"Framework: {framework}, Experiment ID: {experiment_id}")
    print(f"Config: {config}")

    print(f"📚 Loading BEIR dataset: {dataset_name}")
    documents, queries, qrels, documents_ids = load_beir(
        dataset_name=dataset_name,
        split="dev" if "msmarco" in dataset_name else "test",
    )
    print(f"📚 Loaded {len(documents)} documents and {len(queries)} queries")
    available_doc_ids = {document["id"] for document in documents}

    if args.n_docs is not None:
        print(f"🔢 Limiting documents to first {args.n_docs} documents")
        documents = documents[: args.n_docs]
        documents_ids = {
            index: document["id"] for index, document in enumerate(documents)
        }
        available_doc_ids = {document["id"] for document in documents}

    if args.n_queries is not None:
        print(f"🔢 Limiting queries to first {args.n_queries} queries")
        queries_items = list(queries.items())[: args.n_queries]
        queries = dict(queries_items)
        qrels = {
            query_text: {
                doc_id: relevance
                for doc_id, relevance in qrels[query_text].items()
                if doc_id in available_doc_ids
            }
            for query_text in queries.values()
            if query_text in qrels
        }
    else:
        qrels = {
            query_text: {
                doc_id: relevance
                for doc_id, relevance in query_docs.items()
                if doc_id in available_doc_ids
            }
            for query_text, query_docs in qrels.items()
        }

    print("-" * 150)
    print(f"📊 Processing {len(documents)} documents and {len(queries)} queries")

    embeddings_dir = Path(f"embeddings/{dataset_name}")
    embeddings_dir.mkdir(exist_ok=True)
    first_chunk = embeddings_dir / f"documents_embeddings_{dataset_name}_0.npy"
    query_path = embeddings_dir / f"queries_embeddings_{dataset_name}.npy"
    if not query_path.is_file() or (not args.reuse_index and not first_chunk.is_file()):
        if args.n_docs is not None or args.n_queries is not None:
            parser.error("Build a full embedding cache before benchmarking a subset")
        try:
            from pylate import models
        except ImportError as error:
            raise RuntimeError(
                f"Provide an NPY embedding cache at {embeddings_dir} or install the optional encoder"
            ) from error

        model = models.ColBERT(
            model_name_or_path="answerdotai/answerai-colbert-small-v1",
            query_length=QUERY_LENGTH.get(dataset_name, 32),
            document_length=300,
        )
        if not query_path.is_file():
            encoded = model.encode(
                list(queries.values()),
                batch_size=256,
                show_progress_bar=True,
                is_query=True,
            )
            np.save(
                query_path, np.asarray(encoded, dtype=np.float32), allow_pickle=False
            )

        if not first_chunk.is_file() and not args.reuse_index:
            chunk_size = args.docs_per_file or len(documents)
            for chunk, start in enumerate(range(0, len(documents), chunk_size)):
                encoded = model.encode(
                    [
                        document["text"]
                        for document in documents[start : start + chunk_size]
                    ],
                    batch_size=256,
                    show_progress_bar=True,
                    is_query=False,
                )
                path = (
                    embeddings_dir / f"documents_embeddings_{dataset_name}_{chunk}.npy"
                )
                np.save(
                    path, np.concatenate(encoded, dtype=np.float32), allow_pickle=False
                )
                np.save(
                    path.with_suffix(".doclens.npy"),
                    np.array([len(doc) for doc in encoded], dtype=np.int64),
                )

    queries_embeddings = np.load(query_path, mmap_mode="r")[: len(queries)]
    stream_documents = framework == "xtr-warp" and args.stream and args.n_docs is None
    documents_embeddings = (
        None
        if args.reuse_index or stream_documents
        else _load_documents_embeddings(embeddings_dir)[: len(documents)]
    )

    if framework == "xtr-warp":
        source = (
            _document_cache(embeddings_dir)
            if stream_documents and not args.reuse_index
            else nullcontext(documents_embeddings)
        )
        with source as embeddings_source:
            output_data = run_xtr_warp(
                config,
                documents,
                queries,
                qrels,
                documents_ids,
                embeddings_source,
                queries_embeddings,
                dataset_name,
            )
    elif framework == "pylate":
        output_data = run_pylate(
            config,
            documents,
            queries,
            qrels,
            documents_embeddings,
            queries_embeddings,
            dataset_name,
            str(experiments_dir),
        )
    elif framework == "fast-plaid":
        output_data = run_fast_plaid(
            config,
            documents,
            queries,
            qrels,
            documents_ids,
            documents_embeddings,
            queries_embeddings,
            dataset_name,
            str(experiments_dir),
        )
    else:
        raise ValueError(f"Unknown framework: {framework}")

    output_filepath = results_dir / f"{dataset_name}_{framework}_{experiment_id}.json"
    print(f"💾 Exporting results to {output_filepath}")
    with open(output_filepath, "w") as f:
        json.dump(output_data, f, indent=4)

    print(f"🎉 Finished evaluation for dataset: {dataset_name}\n")


if __name__ == "__main__":
    main()
