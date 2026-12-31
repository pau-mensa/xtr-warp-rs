"""Isolated subprocess index builder for XTR-WARP and FastPlaid."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

from datasets import DATASET_MAP, default_work_dir, docs_dir, iter_doc_shards
from metrics_mem import MIB, MemorySampler, index_disk_stats


def build_xtr_warp(args: argparse.Namespace) -> dict:
    spec = DATASET_MAP[args.dataset]
    if args.build_dir:
        sys.path.insert(0, str(Path(args.build_dir).resolve()))
    from xtr_warp import XTRWarp  # noqa: E402

    out_dir = Path(args.index_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    extra = json.loads(args.extra_kwargs) if args.extra_kwargs else {}
    with MemorySampler(use_gpu=args.device.startswith("cuda")) as mem:
        rss_before, vram_before = mem.read()
        t0 = time.perf_counter()
        idx = XTRWarp(str(out_dir))
        idx.create(
            embeddings_source=str(docs_dir(args.dataset, args.work_dir)),
            device=args.device,
            nbits=args.nbits,
            num_partitions=spec.num_partitions,
            kmeans_niters=4,
            max_points_per_centroid=256,
            seed=42,
            show_progress=False,
            **extra,
        )
        build_s = time.perf_counter() - t0
        idx.free()

    meta = json.loads((out_dir / "metadata.json").read_text())
    disk = index_disk_stats(out_dir, engine="xtr-warp")
    return {
        "engine": "xtr-warp",
        "version": args.version,
        "tag": args.tag,
        "dataset": args.dataset,
        "nbits": args.nbits,
        "device": args.device,
        "extra_kwargs": extra,
        "build_seconds": round(build_s, 3),
        "build_peak_rss_mib": round(mem.peak_rss / MIB, 2),
        "build_peak_vram_mib": round(mem.peak_vram / MIB, 2),
        "rss_before_mib": round(rss_before / MIB, 2),
        "vram_before_mib": round(vram_before / MIB, 2),
        "num_embeddings": meta.get("num_embeddings"),
        "num_passages": meta.get("num_passages"),
        "num_partitions": meta.get("num_partitions", meta.get("num_centroids")),
        **disk,
    }


def build_fast_plaid(args: argparse.Namespace) -> dict:
    import torch
    from fast_plaid.search import FastPlaid

    out_dir = Path(args.index_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    docs: list[torch.Tensor] = []
    total_toks = 0
    for tok_arr, dl_arr in iter_doc_shards(args.dataset, work_dir=args.work_dir):
        flat = torch.from_numpy(np.ascontiguousarray(tok_arr, dtype=np.float16))
        off = 0
        for L in dl_arr:
            L_int = int(L)
            docs.append(flat[off : off + L_int])
            off += L_int
        total_toks += off

    with MemorySampler(use_gpu=args.device.startswith("cuda")) as mem:
        rss_before, vram_before = mem.read()
        t0 = time.perf_counter()
        fp = FastPlaid(str(out_dir), device=args.device)
        fp.create(
            documents_embeddings=docs,
            kmeans_niters=4,
            max_points_per_centroid=256,
            nbits=args.nbits,
            seed=42,
        )
        build_s = time.perf_counter() - t0
        del fp
    del docs

    disk = index_disk_stats(out_dir, engine="fast-plaid")
    meta_path = out_dir / "metadata.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return {
        "engine": "fast-plaid",
        "version": "fast-plaid",
        "tag": args.tag,
        "dataset": args.dataset,
        "nbits": args.nbits,
        "device": args.device,
        "build_seconds": round(build_s, 3),
        "build_peak_rss_mib": round(mem.peak_rss / MIB, 2),
        "build_peak_vram_mib": round(mem.peak_vram / MIB, 2),
        "rss_before_mib": round(rss_before / MIB, 2),
        "vram_before_mib": round(vram_before / MIB, 2),
        "num_embeddings": total_toks,
        "num_passages": meta.get("num_passages"),
        "num_partitions": meta.get("num_partitions"),
        **disk,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build an index in an isolated subprocess.")
    parser.add_argument("--engine", choices=("xtr-warp", "fast-plaid"), required=True)
    parser.add_argument("--version", default="installed")
    parser.add_argument("--build-dir", default="", help="Optional path to unpacked wheel/package dir.")
    parser.add_argument("--work-dir", type=Path, default=default_work_dir())
    parser.add_argument("--tag", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--index-dir", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--nbits", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--extra-kwargs", default="")
    args = parser.parse_args()

    os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
    res = build_xtr_warp(args) if args.engine == "xtr-warp" else build_fast_plaid(args)
    rp = Path(args.report_path)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
