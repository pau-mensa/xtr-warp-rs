# XTR-WARP Benchmark Suite

Reproducible evaluation harness for the 10-dataset, 4-anisotropy-regime benchmark suite and cumulative v3.0.0 → v3.1.0 ablations.

## Suite Design

The suite spans 102.4M document tokens across four embedding anisotropy regimes ($\|\mu_D\|_2 \in [0.033, 0.977]$):

| Regime | Encoder | Datasets | Query Format | $\|\mu_D\|_2$ |
|---|---|---|---|---:|
| **LateOn** | `lightonai/LateOn` | `nfcorpus`, `scifact`, `arguana`, `fiqa`, `quora`, `trec-covid` | Variable-length (no `[MASK]` expansion) | `0.972–0.977` |
| **ColBERTv2** | `colbert-ir/colbertv2.0` | `lotte_lifestyle_dev_search` (logs `Success@5`) | Fixed 32 tokens (`[MASK]`-expanded) | `0.945` |
| **ModernBERT-XTR** | `robro612/ModernBERT-XTR` | `fiqa`, `scifact` | Fixed 32 tokens | `0.702–0.715` |
| **Isotropic Control** | `LateOn` tangent-sphere projection | `scifact` | Variable-length | `0.033` |

## Directory Structure

```text
benchmark/
├── datasets.py      # Dataset specs, PyLate encoding, Exact FP32 reference, & IR metrics
├── metrics_mem.py   # Subprocess RSS, per-PID NVML VRAM, and Serving vs. Mutable Disk stats
├── build_index.py   # Isolated subprocess index builder (XTR-WARP & FastPlaid)
├── search.py        # Isolated subprocess search evaluator (batched QPS, p50/p95/p99, quality, SHA-256)
├── run_suite.py     # Unified CLI orchestrator (`prepare`, `run`, `report`)
└── README.md
```

## Dependencies

Install `xtr-warp` (CPU or CUDA wheel) plus the benchmark dependencies:

```bash
pip install numpy psutil torch pylate
# Optional baseline comparison:
pip install fast-plaid
```

Raw BEIR corpora (`nfcorpus`, `scifact`, `arguana`, `fiqa`, `quora`, `trec-covid`) and LoTTE (`lotte/lifestyle/dev`) are expected under `--eval-dir` (default `./evaluation_datasets`, or set `XTR_WARP_EVAL_DIR`). All generated embeddings, Exact FP32 ground truth, built indexes, and JSON reports are written under `--work-dir` (default `./benchmark_work`, or set `XTR_WARP_BENCH_DIR`).

## 1. Prepare Datasets & Exact FP32 Ground Truth

Encodes all 10 datasets into sharded FP16 `.npy` + `.doclens.npy` files and computes Exhaustive Exact FP32 MaxSim top-100 references on GPU:

```bash
python benchmark/run_suite.py prepare \
  --eval-dir ./evaluation_datasets \
  --work-dir ./benchmark_work
```

Pass `--datasets lateon_scifact lateon_fiqa` to prepare a subset, or `--preencoded-lotte <dir>` to symlink existing LoTTE `.npy` shards.

## 2. Run the v3.1.0 Release Matrix

Builds `4-bit`, `2-bit` (`CapCodec`), and `1-bit` (`CapCodec`) indexes across `prune_beta ∈ {0.0, 0.06, 0.12}` and evaluates both `auto+R64` and `p16+R64` on GPU and CPU in isolated subprocesses:

```bash
python benchmark/run_suite.py run \
  --preset v310 \
  --label v310 \
  --work-dir ./benchmark_work \
  --eval-dir ./evaluation_datasets \
  --resume
```

Other presets:
- `--preset quick`: smoke run on `lateon_scifact` and `lateon_fiqa` (`4-bit`, `prune_beta ∈ {0.0, 0.06}`, `p16_R64`).
- `--preset prune-sweep`: full 5-beta Pareto curve (`prune_beta ∈ {0.0, 0.04, 0.06, 0.08, 0.12}`) across all three bit-widths.
- Add `--with-fastplaid` to include FastPlaid 4-bit and 2-bit (`2/256`, `4/1024`, `8/4096`) baselines.

## 3. Render Markdown Summary Tables

```bash
python benchmark/run_suite.py report --work-dir ./benchmark_work
```

## 4. Reproducing the Cumulative `v3.0.0 → v3.1.0` Ablation Ladder

Each ablation stage can be built into an unpacked wheel directory and evaluated against the exact same cached datasets via `--build-dir` and `--label`:

```bash
# Example: build a wheel from any git tag/commit and unpack it
git worktree add /tmp/wt-v300 v3.0.0
(cd /tmp/wt-v300 && maturin build --release --features native-python,cuda -o /tmp/wheels-v300)
python -m zipfile -e /tmp/wheels-v300/*.whl /tmp/builds/v300

# Run with the unpacked wheel
python benchmark/run_suite.py run \
  --preset quick \
  --label v300 \
  --build-dir /tmp/builds/v300 \
  --modes auto p16 \
  --work-dir ./benchmark_work
```

### Timing & Memory Protocol
- **Process isolation:** Every build and every `(tag, mode, dataset, device)` search runs in a fresh Python subprocess.
- **Batched throughput:** GPU uses `batch_size=128` (2 warmups + median of 5 full timed passes); CPU uses `num_threads=16` (1 warmup + median of 3–5 passes).
- **Single-query latency:** GPU runs `batch_size=1` (10 warmups + up to 200 evenly spaced queries); CPU runs `num_threads=1` (5 warmups + up to 100 queries, 40 on corpora >20M tokens).
- **Memory & storage:** Resident RSS/VRAM is measured via `psutil` + `libnvidia-ml.so.1` before/after `.load()` and after the first query (capturing lazy Stage-2 posting-map allocation). Both **Serving Disk** (compacted files needed for search) and **Mutable Disk** (full directory including uncompacted chunks for incremental updates) are recorded.
- **Parity verification:** Every search report logs `ordered_pid_sha256` and `score_sha256` over the full ranked result list for bit-for-bit regression checks.
