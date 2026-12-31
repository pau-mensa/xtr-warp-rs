"""Build, load, and search XTR-WARP indexes with the native backends."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import shutil
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from . import xtr_warp_rs
from .device_planner import compute_device_ratios, warn_on_vram_overflow
from .embedding_input import as_float_array, embedding_path, is_cuda_dlpack, query_batch
from .filtering import MetadataStore
from .hyperparams import optimize as _optimize_hyperparams
from .hyperparams import resolve as _resolve_hyperparams

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)


def _cuda_available() -> bool:
    try:
        return xtr_warp_rs.cuda_device_count() > 0
    except RuntimeError:
        return False


def _device_name(device: str) -> str:
    name = str(device).lower()
    if name == "auto":
        return "cuda:0" if _cuda_available() else "cpu"
    if name == "cpu":
        return name
    if name == "cuda":
        return "cuda:0"
    if name.startswith("cuda:") and name[5:].isascii() and name[5:].isdigit():
        return f"cuda:{int(name[5:])}"
    raise ValueError(f"Unsupported device {device!r}")


class XTRWarp:
    """Create, mutate, and search a persistent XTR-WARP index."""

    def __init__(self, index: str, device: str | None = None) -> None:
        self.index = os.fspath(index)
        self.device = device
        self.devices: list[str] | None = None
        self.dtype = None
        self._searcher = None
        self._metadata: dict | None = None
        self._metadata_store: MetadataStore | None = None
        self._device_arg: str | list[str] | dict[str, float] | None = None
        self._mmap = True

    def free(self) -> None:
        """Release the loaded index and its metadata connection."""
        self._searcher = None
        if self._metadata_store is not None:
            self._metadata_store.close()
            self._metadata_store = None

    @contextmanager
    def _with_reload(self, *, reload: bool = True) -> Iterator[None]:
        was_loaded = self._searcher is not None
        if was_loaded:
            self.free()
        try:
            yield
        finally:
            self._metadata = None
            if reload and was_loaded:
                self.load(device=self._device_arg, dtype=self.dtype, mmap=self._mmap)

    def create(  # noqa: PLR0913
        self,
        embeddings_source: list | np.ndarray | str | Path,
        device: str,
        kmeans_niters: int = 4,
        max_points_per_centroid: int = 256,
        nbits: int = 4,
        n_samples_kmeans: int | None = None,
        seed: int = 42,
        use_triton_kmeans: bool | None = None,
        metadata: list[dict] | None = None,
        show_progress: bool = True,
        sample_workers: int | None = None,
        num_partitions: int | None = None,
        kmeans_sample_max_bytes: int | None = 2 * 1024**3,
        kmeans_data_chunk_size: int = 32_768,
        kmeans_centroid_chunk_size: int = 8_192,
        indexing_chunk_size: int = 256,
        compression_batch_size: int = 32_768,
        codec_sample_max_tokens: int = 1_000_000,
        resume: bool = False,
        *,
        angular_kmeans: str = "auto",
        polar_prune: bool = False,
        polar_alpha_thresh: float = 0.988,
        polar_max_drop_frac: float = 0.25,
        codec: str = "auto",
        residual_dim_scales: bool = False,
    ) -> "XTRWarp":
        """Train a codebook and encode a NumPy, DLPack, or NPY input.

        A durable NPY source can resume after interruption. Disk embeddings use
        token rows in a two-dimensional array with a matching doclens sidecar.
        ``device`` selects the clustering backend. The legacy
        ``use_triton_kmeans`` argument is accepted for compatibility.
        """
        device = _device_name(device)
        if angular_kmeans not in {"auto", "always", "never"}:
            raise ValueError(
                f"angular_kmeans must be 'auto', 'always', or 'never', got {angular_kmeans!r}"
            )
        if codec not in {"auto", "cap", "standard"}:
            raise ValueError(
                f"codec must be 'auto', 'cap', or 'standard', got {codec!r}"
            )
        if nbits not in {1, 2, 4}:
            raise ValueError(f"nbits must be 1, 2, or 4, got {nbits!r}")
        if not math.isfinite(polar_alpha_thresh) or not (-1.0 <= polar_alpha_thresh <= 1.0):
            raise ValueError("polar_alpha_thresh must be finite and in [-1.0, 1.0]")
        if not math.isfinite(polar_max_drop_frac) or not (0.0 <= polar_max_drop_frac < 1.0):
            raise ValueError("polar_max_drop_frac must be finite and in [0.0, 1.0)")
        source_signature = self._build_source_signature(
            embeddings_source, resume=resume
        )
        self.free()
        self.device = device
        self._metadata = None
        options = dict(
            device=device,
            nbits=nbits,
            seed=seed,
            num_partitions=num_partitions,
            n_samples_kmeans=n_samples_kmeans,
            kmeans_niters=kmeans_niters,
            max_points_per_centroid=max_points_per_centroid,
            kmeans_sample_max_bytes=(
                kmeans_sample_max_bytes
                if kmeans_sample_max_bytes is not None
                else (1 << (np.dtype(np.uintp).itemsize * 8)) - 1
            ),
            kmeans_data_chunk_size=kmeans_data_chunk_size,
            kmeans_centroid_chunk_size=kmeans_centroid_chunk_size,
            codec_sample_max_tokens=codec_sample_max_tokens,
            num_threads=sample_workers or 1,
            indexing_chunk_size=indexing_chunk_size,
            compression_batch_size=compression_batch_size,
            cuda_kmeans=bool(use_triton_kmeans and device.startswith("cuda")),
            angular_kmeans=angular_kmeans,
            polar_prune=bool(polar_prune),
            polar_alpha_thresh=float(polar_alpha_thresh),
            polar_max_drop_frac=float(polar_max_drop_frac),
            codec=codec,
            residual_dim_scales=bool(residual_dim_scales),
        )
        with embedding_path(embeddings_source, indexing_chunk_size) as source:
            if source is None:
                raise ValueError("No embeddings provided")
            config = {"source": source_signature, "options": options}
            if metadata is not None and len(metadata) != xtr_warp_rs.embedding_count(
                source
            ):
                raise ValueError("Expected one metadata row per document")
            self._prepare_index_directory(self.index, resume=resume)
            path = Path(self.index)
            state_path = path / "build_state.json"
            published = False
            if resume and state_path.is_file():
                state = json.loads(state_path.read_text(encoding="utf-8"))
                if state["stage"] == "complete":
                    raise ValueError(
                        "This index finished building. Restart with resume=False."
                    )
                if state.get("configuration") != config:
                    raise ValueError(
                        "Resume configuration differs from the checkpoint."
                    )
                published = (path / "metadata.json").is_file() and not (
                    path / ".native-build"
                ).exists()

            stage = "metadata" if published else "encoding"
            self._write_build_state(stage, config)
            try:
                if published:
                    xtr_warp_rs.estimate_index_memory(path)
                else:
                    xtr_warp_rs.build_index(source, path, resume=resume, **options)
                    stage = "metadata"
                    self._write_build_state(stage, config)
                if metadata is not None:
                    store = MetadataStore(self.index)
                    try:
                        store.create(metadata, start_pid=0)
                    finally:
                        store.close()
            except BaseException as error:
                self._write_build_state(stage, config, error=repr(error))
                raise
            self._write_build_state("complete", config)
        return self

    def _build_source_signature(
        self, embeddings_source, *, resume: bool
    ) -> dict | None:
        if not isinstance(embeddings_source, (str, os.PathLike)):
            if resume:
                message = "resume=True requires a durable disk embedding source"
                raise ValueError(message)
            return None

        # A fresh build clears the index directory, including NPY payloads.
        # Check both the source path and its target before touching the index.
        source = Path(embeddings_source)
        root = Path(self.index).resolve()
        resolved = source.resolve()
        if source.parent.resolve() == root or resolved.is_relative_to(root):
            message = "Store embedding files outside the output index directory"
            raise ValueError(message)
        return self._disk_source_signature(source)

    @staticmethod
    def _prepare_index_directory(index_path: str, *, resume: bool) -> None:
        path = Path(index_path)
        path.mkdir(parents=True, exist_ok=True)
        xtr_warp_rs.recover_compaction(path)
        if resume:
            return
        checkpoint = path / ".native-build"
        if checkpoint.is_dir():
            shutil.rmtree(checkpoint)
        for pattern in ("*.json", "*.npy", "*.duckdb*"):
            for stale in path.glob(pattern):
                stale.unlink()

    def _write_build_state(
        self, stage: str, configuration: dict, *, error: str | None = None
    ) -> None:
        path = Path(self.index, "build_state.json")
        temporary = path.with_suffix(".json.tmp")
        state = {"stage": stage, "configuration": configuration}
        if error is not None:
            state["error"] = error
        temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _disk_source_signature(path: Path) -> dict:
        """Fingerprint cache metadata without rereading every embedding byte."""
        resolved = path.resolve()
        if resolved.is_file():
            files = [resolved]
            sidecar = resolved.with_suffix(".doclens.npy")
            if sidecar.is_file():
                files.append(sidecar)
            manifest_candidates = (
                resolved.parent / "manifest.json",
                resolved.parent.parent / "manifest.json",
            )
        else:
            files = sorted(resolved.glob("*.npy"))
            manifest_candidates = (resolved.parent / "manifest.json",)
        digest = hashlib.sha256()
        total_bytes = 0
        for file_path in files:
            stat = file_path.stat()
            total_bytes += stat.st_size
            digest.update(file_path.name.encode())
            digest.update(f":{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        for manifest_path in manifest_candidates:
            if manifest_path.is_file():
                digest.update(manifest_path.read_bytes())
                break
        return {
            "kind": "disk",
            "path": str(resolved),
            "file_count": len(files),
            "total_bytes": total_bytes,
            "metadata_sha256": digest.hexdigest(),
        }

    def delete(
        self,
        passage_ids: list[int],
        compact_threshold: float | None = 0.2,
    ) -> "XTRWarp":
        """Delete passages by ID. O(1) tombstone operation.

        Search automatically filters deleted passages. To physically
        remove deleted data, call ``compact()`` afterward, or set
        ``compact_threshold`` to trigger compaction when the tombstone
        ratio exceeds the ratio.

        Args:
        ----
        passage_ids:
            List of passage IDs to mark as deleted.
        compact_threshold:
            Fraction of deleted passages that triggers auto-compaction
            (default 0.2 = 20%). If set to None the compaction does not run

        """
        xtr_warp_rs.delete_passages(self.index, passage_ids)
        if self._searcher is not None:
            self._searcher.update_tombstones(passage_ids)

        if self._metadata_store is not None:
            self._metadata_store.delete(passage_ids)
        elif Path(self.index, "metadata.duckdb").is_file():
            store = MetadataStore(self.index)
            try:
                store.delete(passage_ids)
            finally:
                store.close()

        if compact_threshold is not None:
            meta = self._load_metadata()
            if meta and meta.get("num_passages", 0) > 0:
                deleted_path = os.path.join(self.index, "deleted_pids.npy")
                num_deleted = (
                    len(np.load(deleted_path)) if os.path.exists(deleted_path) else 0
                )
                total = meta["num_passages"] + num_deleted
                ratio = num_deleted / total if total > 0 else 0.0
                if ratio >= compact_threshold:
                    logger.warning(
                        "Tombstone ratio %.1f%% >= %.0f%% threshold, running auto-compaction",
                        ratio * 100,
                        compact_threshold * 100,
                    )
                    self.compact()

        return self

    def add(
        self,
        embeddings_source: list | np.ndarray | str | Path,
        reload: bool = True,
        min_outliers: int = 50,
        max_growth_rate: float = 0.1,
        max_points_per_centroid: int = 256,
        metadata: list[dict] | None = None,
        show_progress: bool = True,
    ) -> list[int]:
        """Append passages and return their newly allocated stable IDs.

        For in-memory inputs, sufficiently many outliers can grow the codebook
        within the configured growth rate. Disk inputs use the existing codebook.
        """
        with embedding_path(embeddings_source) as source:
            if source is None:
                return []
            device = self._resolve_device(None)
            if metadata is not None and len(metadata) != xtr_warp_rs.embedding_count(
                source
            ):
                raise ValueError("Expected one metadata row per document")
            with self._with_reload(reload=reload):
                growth = (
                    None
                    if isinstance(embeddings_source, (str, os.PathLike))
                    else (min_outliers, max_growth_rate, max_points_per_centroid)
                )
                new_ids = xtr_warp_rs.add_from_npy(
                    source, self.index, device=device, growth=growth
                )
                if metadata is not None and new_ids:
                    store = MetadataStore(self.index)
                    try:
                        store.add(metadata, start_pid=new_ids[0])
                    finally:
                        store.close()
        return new_ids

    def update(
        self,
        passage_ids: list[int],
        embeddings_source: list | np.ndarray | str | Path,
        reload: bool = True,
        show_progress: bool = True,
    ) -> "XTRWarp":
        """Replace the embeddings for existing passage IDs."""
        with embedding_path(embeddings_source) as source:
            if source is None:
                if passage_ids:
                    raise ValueError("Expected one document per passage ID")
                return self
            device = self._resolve_device(None)
            with self._with_reload(reload=reload):
                xtr_warp_rs.update_from_npy(
                    source, self.index, passage_ids, device=device
                )
        return self

    def compact(self, reload: bool = True, show_progress: bool = True) -> "XTRWarp":
        """Rebuild index excluding deleted passages.

        Use after ``delete()`` to physically reclaim space.

        Args:
        ----
        reload:
            If True (default), automatically re-load after mutation.

        """
        with self._with_reload(reload=reload):
            # Read tombstones before compact (it clears the tombstone file).
            metadata_db = os.path.join(self.index, "metadata.duckdb")
            deleted_path = os.path.join(self.index, "deleted_pids.npy")
            tombstones: list[int] = []
            if os.path.exists(metadata_db) and os.path.exists(deleted_path):
                tombstones = np.load(deleted_path).tolist()

            device = "cpu" if self.device is None else _device_name(self.device)
            xtr_warp_rs.compact_index(self.index, device=device)

            # Delete metadata after successful compact.
            if tombstones:
                store = MetadataStore(self.index)
                store.delete(tombstones)
                store.close()

        return self

    def _resolve_device(self, device: str | None) -> str:
        """Return *device* if given, otherwise fall back to ``self.device``."""
        if device is not None:
            return _device_name(device)
        if self.device is not None:
            return _device_name(self.device)
        raise ValueError(
            "No device specified. Pass device= or set it via __init__/load()."
        )

    def _load_metadata(self) -> dict | None:
        """Load index metadata from disk if available."""
        if self._metadata is not None:
            return self._metadata

        metadata_path = os.path.join(self.index, "metadata.json")
        try:
            with open(metadata_path) as f:
                self._metadata = json.load(f)
        except FileNotFoundError:
            logger.warning(
                "metadata.json not found in %s; using heuristic defaults", self.index
            )
            self._metadata = None
        except OSError as exc:
            logger.warning("Failed to load metadata from %s: %s", metadata_path, exc)
            self._metadata = None

        return self._metadata

    def _prepare_subsets(
        self,
        n_queries: int,
        subset: list[list[int]] | list[int],
    ) -> list[list[int]]:
        """Validate and normalize subsets for search."""
        if len(subset) == 0:
            return [[]]

        # Shared subset: list[int] → wrap for broadcast.
        if isinstance(subset[0], Integral):
            return [list(subset)]  # type: ignore[arg-type]

        # Per-query subsets: list[list[int]].
        if len(subset) != n_queries:
            error = (
                f"When passing per-query subsets, the number of subset lists "
                f"({len(subset)}) must match the number of queries ({n_queries})"
            )
            raise ValueError(error)
        return [list(s) for s in subset]  # type: ignore[arg-type]

    def load(
        self,
        device: str | list[str] | dict[str, float] = "auto",
        dtype=np.float32,
        mmap: bool = True,
    ) -> "XTRWarp":
        """Load a snapshot on a device or place whole posting lists across devices.

        A list of devices uses their available memory to choose a placement.
        A dictionary specifies relative placement weights. CPU postings can
        be memory-mapped with ``mmap=True``.
        """
        if self._searcher is not None:
            logger.warning(
                "Index is already loaded, use free() before calling load() again."
            )
            return self

        if isinstance(device, dict):
            ratios = {
                _device_name(name): float(ratio) for name, ratio in device.items()
            }
            if len(ratios) != len(device):
                raise ValueError("Duplicate physical devices in shard map")
        elif isinstance(device, list):
            ratios = self.recommend_device_map(device)
        else:
            ratios = {_device_name(device): 1.0}
        if any(not math.isfinite(ratio) or ratio < 0 for ratio in ratios.values()):
            raise ValueError("Device ratios must be finite and nonnegative")
        total = sum(ratios.values())
        if not math.isfinite(total) or total <= 0:
            raise ValueError("Device ratios must sum to a finite positive number")
        cuda_devices = [name for name in ratios if name.startswith("cuda:")]
        precision = str(dtype).split(".")[-1]
        if precision not in {"float32", "float16", "bfloat16", "float64"}:
            precision = np.dtype(dtype).name
        if precision not in {"float32", "float16", "bfloat16", "float64"}:
            raise ValueError(f"Unsupported search dtype {dtype!r}")
        if not cuda_devices:
            searcher = xtr_warp_rs.CpuSearcher(self.index, mmap=mmap)
            name = "cpu"
        else:
            if not hasattr(xtr_warp_rs, "CudaSearcher"):
                raise RuntimeError("This build does not include CUDA support")
            warn_on_vram_overflow(ratios, self.index)
            if len(ratios) == 1:
                searcher = xtr_warp_rs.CudaSearcher(
                    self.index, int(cuda_devices[0][5:])
                )
            else:
                searcher = xtr_warp_rs.CudaSearcher.sharded(
                    self.index, list(ratios.items()), mmap=mmap
                )
            name = searcher.scoring_device
        self._metadata = json.loads(searcher.metadata_json())
        self._searcher = searcher
        self._device_arg = device
        self._mmap = mmap
        self.dtype = dtype
        self._precision = precision
        self.devices = list(ratios)
        self.device = name

        if Path(self.index, "metadata.duckdb").is_file():
            self._metadata_store = MetadataStore(self.index)
        return self

    def estimate_index_memory(self) -> dict[str, int]:
        """Estimate resident memory per index component from the NPY headers."""
        return xtr_warp_rs.estimate_index_memory(self.index)

    def recommend_device_map(self, devices: list[str]) -> dict[str, float]:
        """Suggest a device map for loading this index."""
        return compute_device_ratios(
            [_device_name(name) for name in devices], self.index
        )

    def optimize_hyperparams(
        self, top_k: int, queries_embeddings: np.ndarray
    ) -> tuple[int, int, float, int, int] | None:
        """Choose search hyperparameters using index density and query length."""
        return _optimize_hyperparams(
            metadata=self._load_metadata(),
            top_k=top_k,
            num_query_tokens=queries_embeddings.shape[-2],
        )

    def filter(
        self,
        condition: str,
        parameters: list | tuple | None = None,
    ) -> list[int]:
        """Return passage IDs matching a metadata filter condition.

        Requires metadata to have been provided during ``create()`` or ``add()``.

        Args:
        ----
        condition:
            SQL WHERE clause fragment, e.g. ``"category = ? AND age > ?"``.
            DuckDB native functions are supported (``list_contains``, struct
            dot-notation, etc.).
        parameters:
            Values for ``?`` placeholders in *condition*.

        Returns:
        -------
        List of matching passage IDs.

        """
        if self._metadata_store is None:
            raise RuntimeError(
                "No metadata available. Ensure metadata was provided during "
                "create() or add(), and that the index is loaded."
            )
        return self._metadata_store.filter(condition, parameters)

    def search(
        self,
        queries_embeddings: np.ndarray | list,
        top_k: int,
        num_threads: int | None = 1,
        bound: int | None = None,
        t_prime: int | None = None,
        nprobe: int | None = None,
        max_candidates: int | None = None,
        centroid_score_threshold: float | None = None,
        batch_size: int | None = 8192,
        subset: list[list[int]] | list[int] | None = None,
        cuda_streams: int | None = None,
        show_progress: bool = True,
        *,
        cuda_workspace_bytes: int | None = None,
        refine_candidates: int | None = None,
        probe_weighting: str = "rq2",
        stage1_skip_frac: float = 0.0,
    ) -> list[list[tuple[int, float]]]:
        """Search with a padded array or a list of variable-length queries.

        Native search accepts ``cuda_streams`` and ``show_progress`` for
        compatibility and ignores both arguments.

        CUDA search sizes its scratch against the currently available VRAM.
        Set `cuda_workspace_bytes` to an optional per-device cap for
        retrieval scratch. Smaller budgets may require rescanning postings
        for separate passage ID ranges. Rankings and search parameters stay
        the same. The loaded index and prepared query tensors are separate
        from the scratch budget.
        """
        if self._searcher is None:
            raise RuntimeError("Index not loaded, call load() first")
        if cuda_workspace_bytes is not None and (
            self.device == "cpu" or cuda_workspace_bytes <= 0
        ):
            message = "cuda_workspace_bytes requires a positive CUDA search budget"
            raise ValueError(message)
        if refine_candidates is not None and refine_candidates < 0:
            message = "refine_candidates must be nonnegative"
            raise ValueError(message)
        if probe_weighting not in {"uniform", "rq2"}:
            message = f"probe_weighting must be 'uniform' or 'rq2', got {probe_weighting!r}"
            raise ValueError(message)
        if not math.isfinite(stage1_skip_frac) or not (0.0 <= stage1_skip_frac < 1.0):
            message = "stage1_skip_frac must be finite and in [0.0, 1.0)"
            raise ValueError(message)
        round_half = self._precision == "float16"
        ragged = isinstance(queries_embeddings, (list, tuple))
        use_cuda_input = self.device != "cpu" and (
            any(is_cuda_dlpack(query) for query in queries_embeddings)
            if ragged
            else is_cuda_dlpack(queries_embeddings)
        )
        if use_cuda_input:
            values = (
                [
                    query if is_cuda_dlpack(query) else as_float_array(query)
                    for query in queries_embeddings
                ]
                if ragged
                else queries_embeddings
            )
            queries = self._searcher.prepare_queries(values, round_half)
        else:
            queries = query_batch(queries_embeddings, self._searcher.dim)
            if round_half:
                queries = queries.astype(np.float16).astype(np.float32)
        subsets = (
            None if subset is None else self._prepare_subsets(queries.shape[0], subset)
        )
        resolved = _resolve_hyperparams(
            metadata=self._load_metadata(),
            top_k=top_k,
            num_query_tokens=queries.shape[-2],
            bound=bound,
            nprobe=nprobe,
            centroid_score_threshold=centroid_score_threshold,
            max_candidates=max_candidates,
            t_prime=t_prime,
        )
        if resolved is None:
            raise RuntimeError("Index metadata could not be accessed")
        bound, nprobe, threshold, max_candidates, t_prime = resolved
        kwargs = dict(
            top_k=top_k,
            nprobe=nprobe,
            bound=bound,
            t_prime=t_prime,
            centroid_score_threshold=threshold,
            max_candidates=max_candidates,
            subsets=subsets,
            refine_candidates=refine_candidates,
            probe_weighting=probe_weighting,
            stage1_skip_frac=float(stage1_skip_frac),
        )
        if self.device == "cpu":
            return self._searcher.search(
                queries,
                num_threads=1 if num_threads is None else num_threads,
                int8=os.environ.get("XTR_WARP_INT8") != "0",
                **kwargs,
            )
        return self._searcher.search(
            queries,
            batch_size=32 if batch_size is None else batch_size,
            cuda_workspace_bytes=cuda_workspace_bytes,
            **kwargs,
        )
