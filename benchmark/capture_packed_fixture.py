"""Capture a small packed-residual reference from an existing CUDA index."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def main():
    """Use the first saved query token and the best nonempty centroid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=["quora", "lotte_lifestyle_dev_search"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    index = Path(".indices") / args.dataset
    query_path = (
        Path("embeddings") / args.dataset / f"queries_embeddings_{args.dataset}.pt"
    )
    query = (
        torch.load(query_path, map_location="cpu", weights_only=True)[0, 0]
        .float()
        .cuda()
    )
    centroids = torch.from_numpy(np.load(index / "centroids.npy")).float().cuda()
    centroid_scores = torch.einsum("cd,d->c", centroids, query)
    sizes = np.load(index / "sizes.compacted.npy")
    offsets = np.load(index / "offsets.compacted.npy")
    cid = next(
        c for c in centroid_scores.topk(32).indices.cpu().tolist() if sizes[c] > 0
    )
    count = min(32, int(sizes[cid]))
    start = int(offsets[cid])
    nbits = json.loads((index / "metadata.json").read_text())["nbits"]
    packed = np.load(index / "residuals.compacted.npy", mmap_mode="r")[
        start : start + count
    ].copy()
    # The encoder stores each bucket's least significant bit first, within
    # the usual most-significant-byte-bit-first NPY representation.
    bits = np.unpackbits(packed, axis=1).reshape(count, len(query), nbits)
    bucket_ids = (bits * (1 << np.arange(nbits))).sum(axis=-1)
    weights = np.load(index / "bucket_weights.npy").astype(np.float32)
    decoded = torch.from_numpy(weights[bucket_ids]).cuda()
    expected = centroid_scores[cid] + torch.einsum(
        "nd,nd->n", decoded, query.expand(count, -1)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    for key, value in {
        "query": query.cpu().numpy(),
        "weights": weights,
        "centroid_id": np.array([cid], np.int64),
        "centroid_score": centroid_scores[cid].cpu().numpy().reshape(1),
        "packed": packed,
        "scores": expected.cpu().numpy(),
    }.items():
        np.save(args.output / (key + ".npy"), value)


if __name__ == "__main__":
    main()
