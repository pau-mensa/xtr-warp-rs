"""Canonical 10-dataset, 4-regime evaluation suite for XTR-WARP benchmarks.

Covers four embedding anisotropy regimes (||mu_D||_2 from ~0.03 to ~0.98):
  - 6 lightonai/LateOn datasets (variable-length queries, ||mu_D||_2 ~ 0.97)
  - 1 colbert-ir/colbertv2.0 dataset (LoTTE Lifestyle dev search, [MASK]-expanded 32-tok, ||mu_D||_2 ~ 0.945)
  - 2 robro612/ModernBERT-XTR datasets (medium anisotropy ||mu_D||_2 ~ 0.70)
  - 1 isotropic_scifact control (LateOn projected onto tangent sphere, ||mu_D||_2 ~ 0.03)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent


def default_work_dir() -> Path:
    return Path(os.environ.get("XTR_WARP_BENCH_DIR", REPO_ROOT / "benchmark_work")).resolve()


def default_eval_dir() -> Path:
    return Path(os.environ.get("XTR_WARP_EVAL_DIR", REPO_ROOT / "evaluation_datasets")).resolve()


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    eval_name: str  # BEIR dataset folder name or "lotte_lifestyle_dev_search"
    encoder: str
    regime: str  # "LateOn" | "ColBERTv2" | "XTR" | "Isotropic"
    num_partitions: int
    dim: int
    varlen_queries: bool
    max_qlen: int = 64
    max_dlen: int = 300
    encode_batch: int = 256


DATASETS: list[DatasetSpec] = [
    DatasetSpec("lateon_nfcorpus", "nfcorpus", "lightonai/LateOn", "LateOn", 8192, 128, True, max_qlen=32, max_dlen=300, encode_batch=256),
    DatasetSpec("lateon_scifact", "scifact", "lightonai/LateOn", "LateOn", 16384, 128, True, max_qlen=64, max_dlen=300, encode_batch=256),
    DatasetSpec("lateon_arguana", "arguana", "lightonai/LateOn", "LateOn", 16384, 128, True, max_qlen=128, max_dlen=300, encode_batch=256),
    DatasetSpec("lateon_fiqa", "fiqa", "lightonai/LateOn", "LateOn", 32768, 128, True, max_qlen=64, max_dlen=300, encode_batch=256),
    DatasetSpec("lateon_quora", "quora", "lightonai/LateOn", "LateOn", 32768, 128, True, max_qlen=64, max_dlen=300, encode_batch=512),
    DatasetSpec("lateon_trec-covid", "trec-covid", "lightonai/LateOn", "LateOn", 65536, 128, True, max_qlen=64, max_dlen=300, encode_batch=256),
    DatasetSpec("colbertv2_lotte", "lotte_lifestyle_dev_search", "colbert-ir/colbertv2.0", "ColBERTv2", 65536, 128, False, max_qlen=32, max_dlen=300, encode_batch=256),
    DatasetSpec("xtr_fiqa", "fiqa", "robro612/ModernBERT-XTR", "XTR", 32768, 128, False, max_qlen=32, max_dlen=512, encode_batch=256),
    DatasetSpec("xtr_scifact", "scifact", "robro612/ModernBERT-XTR", "XTR", 16384, 128, False, max_qlen=32, max_dlen=512, encode_batch=256),
    DatasetSpec("isotropic_scifact", "scifact", "LateOn tangent-sphere", "Isotropic", 16384, 128, True),
]

DATASET_MAP: dict[str, DatasetSpec] = {d.key: d for d in DATASETS}


def data_dir(work_dir: Path) -> Path:
    return work_dir / "data"


def exact_dir(work_dir: Path) -> Path:
    return work_dir / "exact_fp32"


def docs_dir(key: str, work_dir: Path | None = None) -> Path:
    return data_dir(work_dir or default_work_dir()) / key / "docs"


def queries_dir(key: str, work_dir: Path | None = None) -> Path:
    return data_dir(work_dir or default_work_dir()) / key / "queries"


def _symlink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to(src.resolve())


def _load_texts(eval_name: str, eval_dir: Path) -> tuple[list[str], list[str]]:
    if eval_name.startswith("lotte"):
        base = eval_dir / "lotte" / "lifestyle" / "dev"
        with (base / "collection.tsv").open() as f:
            docs_text = [line.rstrip("\n").split("\t", 1)[1] for line in f]
        with (base / "questions.search.tsv").open() as f:
            queries_text = [line.rstrip("\n").split("\t", 1)[1] for line in f]
        return docs_text, queries_text

    base = eval_dir / eval_name
    docs_text = []
    with (base / "corpus.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            docs_text.append(f"{title} {text}".strip() if title else text)
    q_map: dict[str, str] = {}
    with (base / "queries.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            q_map[row["_id"]] = row["text"]
    qids: list[str] = []
    seen: set[str] = set()
    with (base / "qrels" / "test.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, _, _ in reader:
            if qid not in seen:
                seen.add(qid)
                qids.append(qid)
    return docs_text, [q_map[q] for q in qids]


def _encode_pylate_dataset(
    spec: DatasetSpec,
    ddir: Path,
    qdir: Path,
    eval_dir: Path,
    *,
    local_files_only: bool = False,
) -> None:
    import torch
    from pylate import models

    t0 = time.perf_counter()
    docs_text, test_qs = _load_texts(spec.eval_name, eval_dir)
    print(
        f"[encode] {spec.key} ({spec.encoder}): {len(docs_text):,} docs, {len(test_qs):,} queries...",
        flush=True,
    )
    net = models.ColBERT(
        model_name_or_path=spec.encoder,
        document_length=spec.max_dlen,
        query_length=spec.max_qlen,
        device="cuda" if torch.cuda.is_available() else "cpu",
        local_files_only=local_files_only,
        model_kwargs={"dtype": torch.bfloat16} if torch.cuda.is_available() else {},
    )

    chunk = 32768
    for ci, st in enumerate(range(0, len(docs_text), chunk)):
        ed = min(len(docs_text), st + chunk)
        arrs = net.encode(
            docs_text[st:ed],
            batch_size=spec.encode_batch,
            is_query=False,
            show_progress_bar=False,
        )
        lens = np.array([len(a) for a in arrs], dtype=np.int64)
        flat = np.concatenate([np.asarray(a, dtype=np.float32) for a in arrs], axis=0)
        flat /= np.linalg.norm(flat, axis=-1, keepdims=True).clip(min=1e-8)
        np.save(ddir / f"{ci:04d}.npy", flat.astype(np.float16))
        np.save(ddir / f"{ci:04d}.doclens.npy", lens)
        del arrs, flat, lens

    q_arrs = net.encode(test_qs, batch_size=256, is_query=True, show_progress_bar=False)
    if spec.varlen_queries:
        qlens = np.array([len(a) for a in q_arrs], dtype=np.int64)
        qflat = np.concatenate([np.asarray(a, dtype=np.float32) for a in q_arrs], axis=0)
        qnorms = np.linalg.norm(qflat, axis=-1, keepdims=True)
        qflat = np.where(qnorms > 1e-8, qflat / np.clip(qnorms, 1e-8, None), 0.0).astype(np.float32)
        np.save(qdir / "q_flat.npy", qflat)
        np.save(qdir / "q_lens.npy", qlens)
    else:
        q_fixed = np.stack([np.asarray(a, dtype=np.float32) for a in q_arrs], axis=0)
        qnorms = np.linalg.norm(q_fixed, axis=-1, keepdims=True)
        q_fixed = np.where(qnorms > 1e-8, q_fixed / np.clip(qnorms, 1e-8, None), 0.0).astype(np.float32)
        np.save(qdir / "q_fixed.npy", q_fixed)

    del net, q_arrs
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[encode] {spec.key} finished in {time.perf_counter() - t0:.1f}s", flush=True)


def prepare_dataset(
    key: str,
    *,
    work_dir: Path | None = None,
    eval_dir: Path | None = None,
    preencoded_dir: Path | None = None,
    local_files_only: bool = False,
) -> dict:
    """Encode or stage docs/ and queries/ for dataset `key` and record corpus stats."""
    work_dir = work_dir or default_work_dir()
    eval_dir = eval_dir or default_eval_dir()
    spec = DATASET_MAP[key]
    ddir = docs_dir(key, work_dir)
    qdir = queries_dir(key, work_dir)
    ddir.mkdir(parents=True, exist_ok=True)
    qdir.mkdir(parents=True, exist_ok=True)

    meta_path = data_dir(work_dir) / key / "dataset_meta.json"
    if meta_path.exists():
        return json.loads(meta_path.read_text())

    if key == "colbertv2_lotte" and preencoded_dir is not None and preencoded_dir.exists():
        shards = [
            p
            for p in sorted(preencoded_dir.glob("documents_embeddings_*_[0-9]*.npy"))
            if not p.name.endswith(".doclens.npy")
        ]
        if shards and (preencoded_dir / "queries_embeddings_lotte_lifestyle_dev_search.npy").exists():
            for i, p in enumerate(shards):
                _symlink(p, ddir / f"{i:04d}.npy")
                _symlink(p.with_suffix(".doclens.npy"), ddir / f"{i:04d}.doclens.npy")
            _symlink(
                preencoded_dir / "queries_embeddings_lotte_lifestyle_dev_search.npy",
                qdir / "q_fixed.npy",
            )
        else:
            _encode_pylate_dataset(spec, ddir, qdir, eval_dir, local_files_only=local_files_only)
    elif spec.regime in ("LateOn", "XTR", "ColBERTv2"):
        _encode_pylate_dataset(spec, ddir, qdir, eval_dir, local_files_only=local_files_only)
    elif key == "isotropic_scifact":
        import torch

        prepare_dataset(
            "lateon_scifact",
            work_dir=work_dir,
            eval_dir=eval_dir,
            local_files_only=local_files_only,
        )
        src_d = docs_dir("lateon_scifact", work_dir)
        src_q = queries_dir("lateon_scifact", work_dir)
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        E_raw = torch.from_numpy(
            np.concatenate(
                [np.load(p) for p in sorted(src_d.glob("*.npy")) if not p.name.endswith(".doclens.npy")],
                axis=0,
            )
        ).to(dev).float()
        lens_np = np.concatenate([np.load(p) for p in sorted(src_d.glob("*.doclens.npy"))], axis=0)
        Q_raw = torch.from_numpy(np.load(src_q / "q_flat.npy")).to(dev).float()
        q_lens = np.load(src_q / "q_lens.npy")
        u1 = torch.nn.functional.normalize(E_raw.mean(0, keepdim=True), dim=-1).squeeze(0)
        E_iso = (
            torch.nn.functional.normalize(E_raw - (E_raw @ u1)[:, None] * u1[None, :], dim=-1)
            .half()
            .cpu()
            .numpy()
        )
        Q_iso = (
            torch.nn.functional.normalize(Q_raw - (Q_raw @ u1)[:, None] * u1[None, :], dim=-1)
            .float()
            .cpu()
            .numpy()
        )
        np.save(ddir / "0000.npy", E_iso)
        np.save(ddir / "0000.doclens.npy", lens_np)
        np.save(qdir / "q_flat.npy", Q_iso)
        np.save(qdir / "q_lens.npy", q_lens)
        del E_raw, Q_raw, E_iso, Q_iso
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        raise ValueError(f"Unknown dataset key {key}")

    doc_shards = sorted(p for p in ddir.glob("*.npy") if not p.name.endswith(".doclens.npy"))
    total_docs = 0
    total_toks = 0
    sum_vec = np.zeros(spec.dim, dtype=np.float64)
    for shard in doc_shards:
        dl = np.load(shard.with_suffix(".doclens.npy"))
        total_docs += int(len(dl))
        total_toks += int(dl.sum())
        arr = np.load(shard, mmap_mode="r")
        for st in range(0, len(arr), 262144):
            blk = np.asarray(arr[st : st + 262144], dtype=np.float32)
            norms = np.linalg.norm(blk, axis=1, keepdims=True)
            blk = blk / np.clip(norms, 1e-8, None)
            sum_vec += blk.astype(np.float64).sum(axis=0)
    mu_d = float(np.linalg.norm(sum_vec / max(1, total_toks)))

    _, q_lens = load_queries(key, work_dir=work_dir)
    meta = {
        "key": key,
        "eval_name": spec.eval_name,
        "encoder": spec.encoder,
        "regime": spec.regime,
        "dim": spec.dim,
        "num_partitions": spec.num_partitions,
        "num_docs": total_docs,
        "num_tokens": total_toks,
        "avg_doclen": total_toks / max(1, total_docs),
        "num_queries": len(q_lens),
        "varlen_queries": spec.varlen_queries,
        "qlen_min": int(q_lens.min()),
        "qlen_median": int(np.median(q_lens)),
        "qlen_mean": float(q_lens.mean()),
        "qlen_max": int(q_lens.max()),
        "mu_d_norm": mu_d,
    }
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_queries(
    key: str,
    *,
    work_dir: Path | None = None,
) -> tuple[list[np.ndarray] | np.ndarray, np.ndarray]:
    """Return `(queries, q_lens)`."""
    spec = DATASET_MAP[key]
    qdir = queries_dir(key, work_dir)
    if spec.varlen_queries:
        flat = np.load(qdir / "q_flat.npy").astype(np.float32, copy=False)
        qlens = np.load(qdir / "q_lens.npy").astype(np.int64, copy=False)
        qs: list[np.ndarray] = []
        off = 0
        for L in qlens:
            L_int = int(L)
            qs.append(np.ascontiguousarray(flat[off : off + L_int], dtype=np.float32))
            off += L_int
        return qs, qlens
    arr = np.ascontiguousarray(np.load(qdir / "q_fixed.npy"), dtype=np.float32)
    qlens = np.full(arr.shape[0], arr.shape[1], dtype=np.int64)
    return arr, qlens


def iter_doc_shards(key: str, *, work_dir: Path | None = None):
    """Yield `(tokens_mmap, doclens_np)` for each document shard."""
    ddir = docs_dir(key, work_dir)
    for shard in sorted(p for p in ddir.glob("*.npy") if not p.name.endswith(".doclens.npy")):
        yield np.load(shard, mmap_mode="r"), np.load(shard.with_suffix(".doclens.npy"))


@lru_cache(None)
def _load_labels_cached(eval_name: str, eval_dir_str: str) -> list[tuple[dict[int, int], int]]:
    eval_dir = Path(eval_dir_str)
    if eval_name.startswith("lotte"):
        base = eval_dir / "lotte" / "lifestyle" / "dev"
        with (base / "collection.tsv").open() as f:
            doc_ids = [line.split("\t", 1)[0] for line in f]
        with (base / "qas.search.jsonl").open() as f:
            rel = {
                str(x["qid"]): dict.fromkeys(map(str, x["answer_pids"]), 1)
                for x in map(json.loads, f)
            }
        with (base / "questions.search.tsv").open() as f:
            qids = [line.split("\t", 1)[0] for line in f]
        ix = {k: i for i, k in enumerate(doc_ids)}
        return [
            ({ix.get(k, -2 - j): v for j, (k, v) in enumerate(rel[q].items()) if v > 0}, -1)
            for q in qids
        ]
    base = eval_dir / eval_name
    with (base / "corpus.jsonl").open() as f:
        doc_ids = [json.loads(line)["_id"] for line in f]
    rel_map: dict[str, dict[str, int]] = {}
    with (base / "qrels" / "test.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for q, p, g in reader:
            rel_map.setdefault(q, {})[p] = int(g)
    qids = list(rel_map)
    ix = {k: i for i, k in enumerate(doc_ids)}
    return [
        (
            {ix.get(k, -2 - j): v for j, (k, v) in enumerate(rel_map[q].items()) if v > 0},
            ix.get(q, -1),
        )
        for q in qids
    ]


def load_labels(eval_name: str, eval_dir: Path | None = None) -> list[tuple[dict[int, int], int]]:
    """Return list of `(rel_dict[doc_idx -> grade], self_doc_idx)` in test query order."""
    return _load_labels_cached(eval_name, str((eval_dir or default_eval_dir()).resolve()))


def extract_filtered_pids(
    eval_name: str,
    results: list[list[tuple[int, float]]],
    top_k: int,
    *,
    eval_dir: Path | None = None,
) -> np.ndarray:
    """Extract post-self-filter doc IDs of shape `[Nq, top_k]` (`-1` padded)."""
    labels = load_labels(eval_name, eval_dir=eval_dir)
    assert len(results) == len(labels), f"{eval_name}: {len(results)} != {len(labels)}"
    out = np.full((len(labels), top_k), -1, dtype=np.int32)
    for qi, ((_, selfid), row) in enumerate(zip(labels, results, strict=True)):
        filtered = [int(pid) for pid, _ in row if int(pid) >= 0 and int(pid) != selfid]
        n = min(top_k, len(filtered))
        if n:
            out[qi, :n] = filtered[:n]
    return out


def evaluate_pids(
    eval_name: str,
    pids: np.ndarray,
    *,
    exact_top10: np.ndarray | None = None,
    query_indices: np.ndarray | None = None,
    eval_dir: Path | None = None,
) -> dict:
    """Compute nDCG@10, Recall@10, Success@5, Recall@100 (if K>=100), and Exact-FP32 overlap@10."""
    labels_all = load_labels(eval_name, eval_dir=eval_dir)
    if query_indices is not None:
        labels = [labels_all[int(i)] for i in query_indices]
        exact_sub = exact_top10[query_indices] if exact_top10 is not None else None
    else:
        labels = labels_all
        exact_sub = exact_top10
    assert len(pids) == len(labels), f"{eval_name}: {len(pids)} != {len(labels)}"

    disc = 1.0 / np.log2(2.0 + np.arange(10))
    K = pids.shape[1]
    ndcgs, rec10s, succ5s, rec100s, overlaps = [], [], [], [], []
    for qi, ((rel, selfid), row) in enumerate(zip(labels, pids, strict=True)):
        filtered = [int(x) for x in row if int(x) >= 0 and int(x) != selfid]
        if exact_sub is not None:
            ex_set = {int(x) for x in exact_sub[qi, :10] if int(x) >= 0}
            if ex_set:
                got_set = set(filtered[:10])
                overlaps.append(len(got_set & ex_set) / len(ex_set))
        if not rel:
            continue
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = float(np.dot(ideal, disc[: len(ideal)]))
        g10 = [rel.get(x, 0) for x in filtered[:10]]
        dcg = float(np.dot(g10, disc[: len(g10)]))
        ndcgs.append(dcg / idcg)
        rec10s.append(sum(1 for x in g10 if x > 0) / len(rel))
        succ5s.append(1.0 if any(rel.get(x, 0) > 0 for x in filtered[:5]) else 0.0)
        if K >= 100:
            g100 = [rel.get(x, 0) for x in filtered[:100]]
            rec100s.append(sum(1 for x in g100 if x > 0) / len(rel))

    out = {
        "judged_queries": len(ndcgs),
        "ndcg@10": float(np.mean(ndcgs)),
        "recall@10": float(np.mean(rec10s)),
        "success@5": float(np.mean(succ5s)),
    }
    if rec100s:
        out["recall@100"] = float(np.mean(rec100s))
    if overlaps:
        out["exact_overlap@10"] = float(np.mean(overlaps))
    return out


def compute_exact_fp32(
    key: str,
    *,
    work_dir: Path | None = None,
    eval_dir: Path | None = None,
) -> dict:
    """Compute & cache Exhaustive Exact FP32 MaxSim top-100 on GPU."""
    import torch

    work_dir = work_dir or default_work_dir()
    eval_dir = eval_dir or default_eval_dir()
    ex_dir = exact_dir(work_dir)
    ex_dir.mkdir(parents=True, exist_ok=True)
    npz_path = ex_dir / f"{key}.npz"
    json_path = ex_dir / f"{key}.json"
    if npz_path.exists() and json_path.exists():
        data = json.loads(json_path.read_text())
        if "success@5" in data:
            return data
        top100 = np.load(npz_path)["top100"]
        metrics = evaluate_pids(
            DATASET_MAP[key].eval_name, top100, exact_top10=top100[:, :10], eval_dir=eval_dir
        )
        metrics["key"] = key
        metrics["elapsed_s"] = data.get("elapsed_s", 0.0)
        json_path.write_text(json.dumps(metrics, indent=2) + "\n")
        return metrics

    with torch.no_grad():
        t0 = time.perf_counter()
        spec = DATASET_MAP[key]
        qs, q_lens = load_queries(key, work_dir=work_dir)
        if spec.varlen_queries:
            Q_flat = torch.from_numpy(np.concatenate(qs, axis=0)).cuda().float()
        else:
            Q_flat = torch.from_numpy(qs.reshape(-1, spec.dim)).cuda().float()
        q_active = Q_flat.norm(dim=-1) > 1e-6

        Nq = len(q_lens)
        q_starts = np.r_[0, np.cumsum(q_lens)[:-1]]

        shards = list(iter_doc_shards(key, work_dir=work_dir))
        Nd = sum(len(dl) for _, dl in shards)
        top_k_raw = min(105, Nd)
        top_raw = np.empty((Nq, top_k_raw), dtype=np.int32)

        tok_blk = 1_000_000
        max_qtok_super = max(256, min(4096, int(6_000_000_000 // max(1, Nd * 4))))
        super_batches: list[tuple[int, int, int, int]] = []
        qi = 0
        while qi < Nq:
            qj = qi
            tot = 0
            while qj < Nq and (qj == qi or tot + int(q_lens[qj]) <= max_qtok_super):
                tot += int(q_lens[qj])
                qj += 1
            qs0 = int(q_starts[qi])
            super_batches.append((qi, qj, qs0, qs0 + tot))
            qi = qj

        print(
            f"[exact_fp32] {key}: Nd={Nd:,} Nq={Nq:,} super_batches={len(super_batches)} "
            f"(max_qtok={max_qtok_super})",
            flush=True,
        )

        for qi0, qi1, qs0, qs1 in super_batches:
            tot_qt = qs1 - qs0
            Qb = Q_flat[qs0:qs1]
            Qb_act = q_active[qs0:qs1]
            M = torch.full((tot_qt, Nd), -1e9, device="cuda", dtype=torch.float32)

            doc_offset = 0
            for tok_arr, dl_arr in shards:
                lens_t = torch.from_numpy(dl_arr.astype(np.int64, copy=False))
                doc_of_tok_shard = torch.repeat_interleave(
                    torch.arange(doc_offset, doc_offset + len(dl_arr), dtype=torch.int64),
                    lens_t,
                )
                n_tok_shard = len(tok_arr)
                for st in range(0, n_tok_shard, tok_blk):
                    ed = min(n_tok_shard, st + tok_blk)
                    E_blk = torch.from_numpy(
                        np.array(tok_arr[st:ed], dtype=np.float32, copy=True)
                    ).cuda(non_blocking=True)
                    idx = doc_of_tok_shard[st:ed].cuda(non_blocking=True)
                    for qst in range(0, tot_qt, 256):
                        qed = min(tot_qt, qst + 256)
                        S = torch.mm(Qb[qst:qed], E_blk.T)
                        M[qst:qed].scatter_reduce_(
                            1,
                            idx.unsqueeze(0).expand(qed - qst, -1),
                            S,
                            reduce="amax",
                            include_self=True,
                        )
                    del E_blk, idx
                doc_offset += len(dl_arr)

            if not bool(Qb_act.all()):
                M[~Qb_act] = 0.0

            off = 0
            for qk in range(qi0, qi1):
                ql = int(q_lens[qk])
                sc = M[off : off + ql].sum(dim=0)
                top_raw[qk] = sc.topk(top_k_raw).indices.cpu().numpy().astype(np.int32)
                off += ql
            del M
            torch.cuda.empty_cache()

        labels = load_labels(spec.eval_name, eval_dir=eval_dir)
        top100 = np.full((Nq, 100), -1, dtype=np.int32)
        for qi, ((_, selfid), row) in enumerate(zip(labels, top_raw, strict=True)):
            filt = [int(x) for x in row if int(x) >= 0 and int(x) != selfid][:100]
            top100[qi, : len(filt)] = filt

        metrics = evaluate_pids(
            spec.eval_name, top100, exact_top10=top100[:, :10], eval_dir=eval_dir
        )
        metrics["key"] = key
        metrics["elapsed_s"] = round(time.perf_counter() - t0, 2)
        np.savez_compressed(npz_path, top100=top100)
        json_path.write_text(json.dumps(metrics, indent=2) + "\n")
        print(
            f"[exact_fp32] {key}: nDCG@10={metrics['ndcg@10']:.4f} R@10={metrics['recall@10']:.4f} "
            f"S@5={metrics['success@5']:.4f} R@100={metrics['recall@100']:.4f} ({metrics['elapsed_s']:.1f}s)",
            flush=True,
        )
        return metrics


def load_exact_top10(key: str, *, work_dir: Path | None = None) -> np.ndarray | None:
    path = exact_dir(work_dir or default_work_dir()) / f"{key}.npz"
    if not path.exists():
        return None
    return np.load(path)["top100"][:, :10]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare benchmark datasets & Exact FP32 ground truth.")
    parser.add_argument("datasets", nargs="*", default=[d.key for d in DATASETS])
    parser.add_argument("--work-dir", type=Path, default=default_work_dir())
    parser.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    parser.add_argument("--preencoded-lotte", type=Path, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--skip-exact", action="store_true")
    args = parser.parse_args()

    for key in args.datasets:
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


if __name__ == "__main__":
    main()
