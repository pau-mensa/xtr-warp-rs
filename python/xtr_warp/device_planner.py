"""VRAM-aware placement of complete posting lists."""

from __future__ import annotations

import logging

from . import xtr_warp_rs

logger = logging.getLogger(__name__)


def _free_cuda_bytes(device: str) -> int:
    ordinal = int(device.split(":", 1)[1]) if ":" in device else 0
    if not hasattr(xtr_warp_rs, "cuda_free_bytes"):
        raise RuntimeError("This build does not include CUDA support")
    return xtr_warp_rs.cuda_free_bytes(ordinal)


def compute_device_ratios(devices: list[str], index: str) -> dict[str, float]:
    """Fill CUDA devices in order up to their budgets and place the rest on CPU."""
    if not devices:
        message = "At least one device is required"
        raise ValueError(message)
    if len(set(devices)) != len(devices):
        message = "Duplicate physical devices in shard map"
        raise ValueError(message)

    free_bytes: list[tuple[str, int]] = []
    for device in devices:
        normalized = device.lower()
        if normalized == "cpu":
            free_bytes.append((device, 0))
        elif normalized == "cuda" or normalized.startswith("cuda:"):
            try:
                free_bytes.append((device, _free_cuda_bytes(device)))
            except (RuntimeError, ValueError, AssertionError) as error:
                logger.warning("Could not query free VRAM on %s. %s", device, error)
        else:
            message = f"Unsupported device for shard planning: {device}"
            raise ValueError(message)

    if len(free_bytes) == 1 and free_bytes[0][0].lower() == "cpu":
        return {free_bytes[0][0]: 1.0}

    return dict(xtr_warp_rs.plan_gpu_shards(index, free_bytes))


def warn_on_vram_overflow(ratios: dict[str, float], index: str) -> None:
    """Compare VRAM with the rounded shard layout and reference workspace."""
    if not any(device.lower().startswith("cuda") for device in ratios):
        return
    try:
        estimates = xtr_warp_rs.estimate_gpu_shards(index, list(ratios.items()))
    except RuntimeError as error:
        logger.debug("Could not estimate shard memory. %s", error)
        return

    for device, (resident, workspace) in zip(ratios, estimates, strict=True):
        if not device.lower().startswith("cuda"):
            continue
        try:
            free = _free_cuda_bytes(device)
        except (RuntimeError, ValueError, AssertionError) as error:
            logger.debug("Could not query free VRAM on %s. %s", device, error)
            continue
        if resident + workspace > free:
            logger.warning(
                "%s has %.1f MiB free, with %.1f MiB resident data and %.1f MiB "
                "estimated search workspace",
                device,
                free / 2**20,
                resident / 2**20,
                workspace / 2**20,
            )
