"""Process-tree RSS, per-PID NVML GPU VRAM, and Serving vs. Mutable Disk stats."""

from __future__ import annotations

import ctypes
import threading
from pathlib import Path

import numpy as np
import psutil

MIB = 1024**2

# Files required at search/serving time for an XTR-WARP index (excludes per-chunk
# mutable staging files `<chunk>.codes.npy`, `<chunk>.residuals.npy`, `<chunk>.passage_ids.npy`,
# `<chunk>.metadata.json`, `doclens.<chunk>.npy`, and `build_state.json`).
_XTR_WARP_SERVING_EXACT = {
    "metadata.json",
    "centroids.npy",
    "bucket_cutoffs.npy",
    "bucket_weights.npy",
    "avg_residual.npy",
    "cluster_threshold.npy",
    "pole_u1.npy",
    "deleted.npy",
    "tombstones.npy",
    "residual_dim_scales.npy",
}


def _is_xtr_warp_serving_file(path: Path) -> bool:
    name = path.name
    if name in _XTR_WARP_SERVING_EXACT:
        return True
    if ".compacted." in name:
        return True
    if name.startswith("posting_map") or name.startswith("inv_norm") or name.startswith("cap_scales"):
        return True
    return False


class _NvmlProcessInfo(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class MemorySampler:
    """Sample process-tree RSS and per-PID GPU VRAM via libnvidia-ml.so.1."""

    def __init__(self, use_gpu: bool) -> None:
        self.process = psutil.Process()
        self.nvml = None
        self.handles: list[ctypes.c_void_p] = []
        if use_gpu:
            try:
                nvml = ctypes.CDLL("libnvidia-ml.so.1")
                if nvml.nvmlInit_v2() == 0:
                    self.nvml = nvml
                    count = ctypes.c_uint(0)
                    if nvml.nvmlDeviceGetCount_v2(ctypes.byref(count)) == 0:
                        for i in range(count.value):
                            h = ctypes.c_void_p()
                            if nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)) == 0:
                                self.handles.append(h)
            except OSError:
                self.nvml = None
        self.peak_rss = 0
        self.peak_vram = 0
        self._stopped = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def read(self) -> tuple[int, int]:
        procs = [self.process, *self.process.children(recursive=True)]
        rss = 0
        pids = set()
        for p in procs:
            pids.add(p.pid)
            try:
                rss += p.memory_info().rss
            except psutil.NoSuchProcess:
                pass
        vram = 0
        if self.nvml is not None:
            for h in self.handles:
                cnt = ctypes.c_uint(64)
                arr = (_NvmlProcessInfo * 64)()
                rc = self.nvml.nvmlDeviceGetComputeRunningProcesses_v3(
                    h, ctypes.byref(cnt), arr
                )
                if rc == 0:
                    for i in range(cnt.value):
                        if arr[i].pid in pids:
                            vram += int(arr[i].usedGpuMemory)
        return rss, vram

    def sample(self) -> tuple[int, int]:
        rss, vram = self.read()
        if rss > self.peak_rss:
            self.peak_rss = rss
        if vram > self.peak_vram:
            self.peak_vram = vram
        return rss, vram

    def _run(self) -> None:
        while not self._stopped.wait(0.005):
            self.sample()

    def __enter__(self) -> MemorySampler:
        self.sample()
        self._thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self._stopped.set()
        self._thread.join()
        self.sample()
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
            self.nvml = None


def index_disk_stats(index_dir: Path, engine: str = "xtr-warp") -> dict:
    files = [p for p in index_dir.rglob("*") if p.is_file()]
    total = sum(p.stat().st_size for p in files)
    if engine == "xtr-warp":
        serving = sum(p.stat().st_size for p in files if _is_xtr_warp_serving_file(p))
    else:
        serving = total  # FastPlaid indexes are immutable; all files are serving files
    out: dict = {
        "disk_bytes": total,
        "serving_disk_bytes": serving,
    }
    codes_path = index_dir / "codes.compacted.npy"
    if codes_path.exists():
        arr = np.load(codes_path, mmap_mode="r")
        out["codes_compacted_bytes"] = codes_path.stat().st_size
        out["codes_compacted_dtype"] = str(arr.dtype)
    return out
