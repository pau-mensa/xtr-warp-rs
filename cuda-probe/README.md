# Native CUDA diagnostic wheel

This independent PyO3 wheel exercises the first CUDA Rust kernel and CPU fallback without installing the production Python package. It uses the actual `xtr_warp_rs` Rust CUDA backend with default features disabled. The wheel has no Python dependencies, embeds the compiled PTX and dynamically loads the CUDA driver when requested.

Build from the repository root with CUDA Toolkit 13.0+ headers and libclang installed. The device artifact is generated as described in [cuda-kernels](../cuda-kernels/README.md).

```bash
maturin build --manifest-path cuda-probe/Cargo.toml --release --locked --strip --out /tmp/xtr-probe-wheels
uv venv /tmp/xtr-probe-env
uv pip install --python /tmp/xtr-probe-env/bin/python --no-deps /tmp/xtr-probe-wheels/*.whl
```

A wheel install needs neither the CUDA Toolkit nor Torch. For an explicit CUDA request, driver initialization, unsupported devices and module load failures surface as Python errors. The auto setting uses a compatible CUDA device if one can be initialized and otherwise selects CPU. A decoder retains its native runtime across calls.

```python
from xtr_warp_cuda_probe import PackedDecoder

decoder = PackedDecoder("auto")
assert decoder.decode(bytes([0x12]), 4) == bytes([8, 4])
print(decoder.device)
```

Run the installed-wheel tests from a directory outside the source checkout. Set `XTR_CUDA_PROBE_REQUIRE_GPU=1` to require an actual GPU launch rather than allow CPU fallback. On Linux, the additional driver-error tests simulate absent and older drivers and missing symbols in isolated subprocesses.

```bash
XTR_CUDA_PROBE_REQUIRE_GPU=1 /tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_probe.py
/tmp/xtr-probe-env/bin/python /path/to/xtr-warp-rs/cuda-probe/tests/test_driver_errors.py
cargo test --release --no-default-features --features cuda -- --include-ignored
```

The probe is a migration test package. The main Python package continues to use its existing API through the legacy backend until its search and indexing entry points are migrated.
