"""XTR-WARP bindings for ColBERT-style late interaction retrieval."""

from importlib import import_module
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version
from types import ModuleType
from typing import TYPE_CHECKING
from warnings import warn

from .evaluation import evaluate, load_beir

if TYPE_CHECKING:
    from . import xtr_warp_rs
    from .search import XTRWarp


def _load_extension() -> ModuleType | None:
    for module_name in (f"{__name__}.xtr_warp_rs", "xtr_warp_rs"):
        try:
            return import_module(module_name)
        except ModuleNotFoundError as error:
            if error.name != module_name:
                raise
        except ImportError:
            # Legacy wheels may require Torch's shared libraries to be loaded
            # before importing the extension. Native wheels import directly.
            import_module("torch")
            return import_module(module_name)

    warn(
        "xtr_warp_rs module not found. Please build the Rust extension with "
        "maturin develop --release",
        ImportWarning,
        stacklevel=2,
    )
    return None


def __getattr__(name: str) -> type | ModuleType | None:
    exported: type | ModuleType | None
    if name == "XTRWarp":
        from .search import XTRWarp

        exported = XTRWarp
    elif name == "xtr_warp_rs":
        exported = _load_extension()
    else:
        message = f"module {__name__!r} has no attribute {name!r}"
        raise AttributeError(message)

    globals()[name] = exported
    return exported


try:
    __version__ = _pkg_version("xtr-warp-rs")
except PackageNotFoundError:
    __version__ = "0.1"

__all__ = ["XTRWarp", "evaluate", "load_beir", "xtr_warp_rs"]
