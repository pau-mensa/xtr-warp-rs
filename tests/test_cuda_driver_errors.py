"""Exercise the installed wheel's lazy CUDA error handling in Linux subprocesses."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from xtr_warp import xtr_warp_rs

# Build tiny test-only shared libraries in an isolated temporary directory.
# The production extension still uses the real driver's dynamically loaded API.
HIDE_DRIVER = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
void *dlopen(const char *path, int flags) {
    void *(*real_dlopen)(const char *, int) = dlsym(RTLD_NEXT, "dlopen");
    if (path && strstr(path, "libcuda.so")) {
        return real_dlopen("/xtr-warp-tests/no-driver/libcuda.so", flags);
    }
    return real_dlopen(path, flags);
}
"""
DRIVER_STUB = "int cuDriverGetVersion(int *version) { *version = %d; return 0; }"

CHECK_FALLBACK = """
from xtr_warp.xtr_warp_rs import PackedDecoder, cuda_device_count
assert PackedDecoder('cpu').decode(bytes([0x12]), 4) == bytes([8, 4])
assert PackedDecoder('auto').device == 'cpu'
for call in (cuda_device_count, lambda: PackedDecoder('cuda:0')):
    try:
        call()
    except RuntimeError as error:
        assert EXPECTED in str(error), str(error)
        print(error)
    else:
        raise AssertionError('Explicit CUDA call unexpectedly succeeded')
"""


@unittest.skipUnless(
    sys.platform == "linux"
    and shutil.which("cc")
    and hasattr(xtr_warp_rs, "CudaSearcher"),
    "requires Linux, cc, and the CUDA extension",
)
class DriverErrors(unittest.TestCase):
    """The CPU fallback and explicit CUDA errors must survive a bad driver."""

    def compile_library(self, directory: Path, source: str, name: str) -> Path:
        """Compile an isolated stub used only by the child Python process."""
        path = directory / "driver.c"
        path.write_text(source)
        library = directory / name
        subprocess.run(
            ["cc", "-shared", "-fPIC", str(path), "-o", str(library), "-ldl"],
            check=True,
        )
        return library

    def run_child(self, expected: str, **environment: str) -> None:
        """Test importing, selecting CPU, and surfacing driver diagnostics."""
        code = f"EXPECTED = {expected!r}\n{CHECK_FALLBACK}"
        subprocess.run(
            [sys.executable, "-c", code], env=os.environ | environment, check=True
        )

    def test_driver_absent(self) -> None:
        """Hide driver libraries from dlopen without changing the machine."""
        with tempfile.TemporaryDirectory() as directory:
            library = self.compile_library(Path(directory), HIDE_DRIVER, "hide.so")
            self.run_child("CUDA driver library unavailable", LD_PRELOAD=str(library))

    def test_old_driver(self) -> None:
        """Report a major-version mismatch from the pinned driver loader."""
        with tempfile.TemporaryDirectory() as directory:
            self.compile_library(Path(directory), DRIVER_STUB % 12080, "libcuda.so.1")
            self.run_child("CUDA driver too old", LD_LIBRARY_PATH=directory)

    def test_driver_missing_symbol(self) -> None:
        """A compatible-version driver missing cuInit reports a lookup failure."""
        with tempfile.TemporaryDirectory() as directory:
            self.compile_library(Path(directory), DRIVER_STUB % 13000, "libcuda.so.1")
            self.run_child("DriverError(500", LD_LIBRARY_PATH=directory)


if __name__ == "__main__":
    unittest.main()
