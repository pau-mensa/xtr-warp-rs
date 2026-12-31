"""Unified orchestrator and Markdown report renderer for XTR-WARP benchmarks.

Subcommands:
  prepare  Encode the 10-dataset, 4-regime suite and compute Exact FP32 ground truth.
  run      Build indexes and run isolated GPU/CPU search evaluations for a preset.
  report   Aggregate saved JSON reports into Markdown summary tables.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from datasets import (
    DATASETS,
    compute_exact_fp32,
    default_eval_dir,
    default_work_dir,
    prepare_dataset,
)
from metrics_mem import MIB

BENCH_DIR = Path(__file__).resolve().parent

PRESET_BUILDS: dict[str, list[tuple[str, int, dict]]] = {
    "quick": [
        ("4b_b000", 4, {"prune_beta": 0.0}),
        ("4b_b006", 4, {"prune_beta": 0.06}),
    ],
    "v310": [
        ("4b_b000", 4, {"prune_beta": 0.0}),
        ("4b_b006", 4, {"prune_beta": 0.06}),
        ("4b_b012", 4, {"prune_beta": 0.12}),
        ("2b_b000", 2, {"prune_beta": 0.0}),
        ("2b_b006", 2, {"prune_beta": 0.06}),
        ("2b_b012", 2, {"prune_beta": 0.12}),
        ("1b_b000", 1, {"prune_beta": 0.0}),
        ("1b_b006", 1, {"prune_beta": 0.06}),
        ("1b_b012", 1, {"prune_beta": 0.12}),
    ],
    "prune-sweep": [
        (f"{nb}b_b{int(round(beta * 100)):03d}", nb, {"prune_beta": beta})
        for nb in (4, 2, 1)
        for beta in (0.0, 0.04, 0.06, 0.08, 0.12)
    ],
}

SEARCH_MODES: dict[str, dict] = {
    "auto": {},
    "p16": {"nprobe": 16},
    "auto_R64": {"refine_candidates": 64},
    "p16_R64": {"nprobe": 16, "refine_candidates": 64},
}

FASTPLAID_MODES: dict[str, dict] = {
    "fast": {"n_ivf_probe": 2, "n_full_scores": 256},
    "bal": {"n_ivf_probe": 4, "n_full_scores": 1024},
    "def": {"n_ivf_probe": 8, "n_full_scores": 4096},
}


def _run_py(script: str, argv: list[str]) -> None:
    cmd = [sys.executable, str(BENCH_DIR / script), *argv]
    subprocess.run(cmd, check=True)


def cmd_prepare(args: argparse.Namespace) -> None:
    keys = args.datasets or [d.key for d in DATASETS]
    for key in keys:
        meta = prepare_dataset(
            key,
            work_dir=args.work_dir,
            eval_dir=args.eval_dir,
            preencoded_dir=args.preencoded_lotte,
            local_files_only=args.local_files_only,
        )
        print(
            f"[prepare] {key:20s}: docs={meta['num_docs']:7,d} toks={meta['num_tokens']:10,d} "
            f"q={meta['num_queries']:6,d} ||mu_D||={meta['mu_d_norm']:.4f}",
            flush=True,
        )
        if not args.skip_exact:
            compute_exact_fp32(key, work_dir=args.work_dir, eval_dir=args.eval_dir)


def cmd_run(args: argparse.Namespace) -> None:
    work_dir: Path = args.work_dir
    eval_dir: Path = args.eval_dir
    datasets = args.datasets or (
        ["lateon_scifact", "lateon_fiqa"] if args.preset == "quick" else [d.key for d in DATASETS]
    )
    modes = args.modes or (["p16_R64"] if args.preset == "quick" else ["auto_R64", "p16_R64"])
    devices = args.devices or ["cuda:0", "cpu"]

    build_specs = PRESET_BUILDS[args.preset]
    for suffix, nbits, extra in build_specs:
        tag = f"{args.label}_{suffix}"
        for ds in datasets:
            idx_dir = work_dir / "indices" / tag / ds
            build_rep = work_dir / "results" / "build" / tag / f"{ds}.json"
            if not (args.resume and build_rep.exists() and (idx_dir / "metadata.json").exists()):
                argv = [
                    "--engine", "xtr-warp",
                    "--version", args.label,
                    "--work-dir", str(work_dir),
                    "--tag", tag,
                    "--dataset", ds,
                    "--index-dir", str(idx_dir),
                    "--report-path", str(build_rep),
                    "--nbits", str(nbits),
                    "--device", args.build_device,
                    "--extra-kwargs", json.dumps(extra),
                ]
                if args.build_dir:
                    argv += ["--build-dir", str(args.build_dir)]
                _run_py("build_index.py", argv)

            for mode in modes:
                skw = SEARCH_MODES[mode]
                for dev in devices:
                    dev_key = "gpu" if dev.startswith("cuda") else "cpu"
                    rep = work_dir / "results" / "search" / tag / mode / dev_key / f"{ds}.json"
                    if args.resume and rep.exists():
                        continue
                    argv = [
                        "--engine", "xtr-warp",
                        "--version", args.label,
                        "--work-dir", str(work_dir),
                        "--eval-dir", str(eval_dir),
                        "--tag", tag,
                        "--mode", mode,
                        "--dataset", ds,
                        "--index-dir", str(idx_dir),
                        "--report-path", str(rep),
                        "--device", dev,
                        "--batch-size", str(args.batch_size),
                        "--cpu-threads", str(args.cpu_threads),
                        "--search-kwargs", json.dumps(skw),
                    ]
                    if args.build_dir:
                        argv += ["--build-dir", str(args.build_dir)]
                    if args.skip_visits:
                        argv.append("--skip-visits")
                    _run_py("search.py", argv)

    if args.with_fastplaid:
        for nb in (4, 2):
            tag = f"fastplaid_{nb}b"
            for ds in datasets:
                idx_dir = work_dir / "indices" / tag / ds
                build_rep = work_dir / "results" / "build" / tag / f"{ds}.json"
                if not (args.resume and build_rep.exists() and idx_dir.exists()):
                    _run_py(
                        "build_index.py",
                        [
                            "--engine", "fast-plaid",
                            "--work-dir", str(work_dir),
                            "--tag", tag,
                            "--dataset", ds,
                            "--index-dir", str(idx_dir),
                            "--report-path", str(build_rep),
                            "--nbits", str(nb),
                            "--device", args.build_device,
                        ],
                    )
                for mode, skw in FASTPLAID_MODES.items():
                    for dev in devices:
                        dev_key = "gpu" if dev.startswith("cuda") else "cpu"
                        rep = work_dir / "results" / "search" / tag / mode / dev_key / f"{ds}.json"
                        if args.resume and rep.exists():
                            continue
                        _run_py(
                            "search.py",
                            [
                                "--engine", "fast-plaid",
                                "--work-dir", str(work_dir),
                                "--eval-dir", str(eval_dir),
                                "--tag", tag,
                                "--mode", mode,
                                "--dataset", ds,
                                "--index-dir", str(idx_dir),
                                "--report-path", str(rep),
                                "--device", dev,
                                "--cpu-threads", str(args.cpu_threads),
                                "--search-kwargs", json.dumps(skw),
                            ],
                        )


def _load_json(path: Path) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def cmd_report(args: argparse.Namespace) -> None:
    work_dir: Path = args.work_dir
    search_root = work_dir / "results" / "search"
    build_root = work_dir / "results" / "build"
    if not search_root.exists():
        raise SystemExit(f"No results directory at {search_root}")

    tags = args.tags or sorted(p.name for p in search_root.iterdir() if p.is_dir())
    datasets = args.datasets or [d.key for d in DATASETS]

    lines = [
        "| Tag | Mode | Serving Disk | VRAM | Build | nDCG@10 | R@100 | Exact Ovl@10 | LoTTE S@5 | Visits/q | GPU QPS (p50) | CPU QPS (p50) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in tags:
        tag_dir = search_root / tag
        if not tag_dir.is_dir():
            continue
        modes = args.modes or sorted(p.name for p in tag_dir.iterdir() if p.is_dir())
        build_reps = [r for ds in datasets if (r := _load_json(build_root / tag / f"{ds}.json"))]
        build_s = sum(r["build_seconds"] for r in build_reps) if build_reps else None

        for mode in modes:
            gpu_reps = {
                ds: r
                for ds in datasets
                if (r := _load_json(tag_dir / mode / "gpu" / f"{ds}.json")) is not None
            }
            cpu_reps = {
                ds: r
                for ds in datasets
                if (r := _load_json(tag_dir / mode / "cpu" / f"{ds}.json")) is not None
            }
            primary = gpu_reps or cpu_reps
            if not primary:
                continue

            serving_mib = sum(r["disk"]["serving_disk_bytes"] for r in primary.values()) / MIB
            vram_mib = (
                sum(r["memory_mib"]["resident_vram_after_first_call"] for r in gpu_reps.values())
                if gpu_reps
                else None
            )
            ndcg = float(np.mean([r["quality_batched"]["ndcg@10"] for r in primary.values() if r["quality_batched"]]))
            r100_vals = [
                r["quality_batched"]["recall@100"]
                for r in primary.values()
                if r["quality_batched"] and "recall@100" in r["quality_batched"]
            ]
            ovl_vals = [
                r["quality_batched"]["exact_overlap@10"]
                for r in primary.values()
                if r["quality_batched"] and "exact_overlap@10" in r["quality_batched"]
            ]
            lotte_s5 = (
                primary["colbertv2_lotte"]["quality_batched"]["success@5"]
                if "colbertv2_lotte" in primary and primary["colbertv2_lotte"]["quality_batched"]
                else None
            )
            vis_vals = [r["mean_visits"] for r in gpu_reps.values() if r.get("mean_visits") is not None]
            gpu_qps = float(np.mean([r["batched_qps"] for r in gpu_reps.values()])) if gpu_reps else None
            gpu_p50 = float(np.mean([r["latency_ms"]["p50"] for r in gpu_reps.values()])) if gpu_reps else None
            cpu_qps = float(np.mean([r["batched_qps"] for r in cpu_reps.values()])) if cpu_reps else None
            cpu_p50 = float(np.mean([r["latency_ms"]["p50"] for r in cpu_reps.values()])) if cpu_reps else None

            fmt = lambda v, s: s.format(v) if v is not None else "—"
            lines.append(
                f"| `{tag}` | `{mode}` | {serving_mib:,.0f} MiB | {fmt(vram_mib, '{:,.0f} MiB')} | "
                f"{fmt(build_s, '{:.1f}s')} | {ndcg:.4f} | {fmt(np.mean(r100_vals) if r100_vals else None, '{:.4f}')} | "
                f"{fmt(np.mean(ovl_vals) if ovl_vals else None, '{:.3f}')} | {fmt(lotte_s5, '{:.4f}')} | "
                f"{fmt(np.mean(vis_vals) if vis_vals else None, '{:,.0f}')} | "
                f"{f'{gpu_qps:,.0f} ({gpu_p50:.2f}ms)' if gpu_qps is not None else '—'} | "
                f"{f'{cpu_qps:,.1f} ({cpu_p50:.1f}ms)' if cpu_qps is not None else '—'} |"
            )

    table = "\n".join(lines) + "\n"
    if args.output:
        Path(args.output).write_text(table)
    print(table, end="")


def main() -> None:
    parser = argparse.ArgumentParser(description="XTR-WARP benchmark suite orchestrator.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Encode datasets and compute Exact FP32 ground truth.")
    p_prep.add_argument("--datasets", nargs="*", default=[])
    p_prep.add_argument("--work-dir", type=Path, default=default_work_dir())
    p_prep.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    p_prep.add_argument("--preencoded-lotte", type=Path, default=None)
    p_prep.add_argument("--local-files-only", action="store_true")
    p_prep.add_argument("--skip-exact", action="store_true")
    p_prep.set_defaults(func=cmd_prepare)

    p_run = sub.add_parser("run", help="Build indexes and run GPU/CPU search evaluations.")
    p_run.add_argument("--preset", choices=tuple(PRESET_BUILDS), default="v310")
    p_run.add_argument("--label", default="v310", help="Tag prefix for this build/ref.")
    p_run.add_argument("--build-dir", default="", help="Optional unpacked wheel directory.")
    p_run.add_argument("--work-dir", type=Path, default=default_work_dir())
    p_run.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    p_run.add_argument("--datasets", nargs="*", default=[])
    p_run.add_argument("--modes", nargs="*", choices=tuple(SEARCH_MODES), default=[])
    p_run.add_argument("--devices", nargs="*", default=[])
    p_run.add_argument("--build-device", default="cuda:0")
    p_run.add_argument("--batch-size", type=int, default=128)
    p_run.add_argument("--cpu-threads", type=int, default=16)
    p_run.add_argument("--with-fastplaid", action="store_true")
    p_run.add_argument("--skip-visits", action="store_true")
    p_run.add_argument("--resume", action="store_true", help="Skip already-completed reports.")
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="Render Markdown summary tables from saved JSON reports.")
    p_rep.add_argument("--work-dir", type=Path, default=default_work_dir())
    p_rep.add_argument("--tags", nargs="*", default=[])
    p_rep.add_argument("--modes", nargs="*", default=[])
    p_rep.add_argument("--datasets", nargs="*", default=[])
    p_rep.add_argument("--output", default="")
    p_rep.set_defaults(func=cmd_report)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
