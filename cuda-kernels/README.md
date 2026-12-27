# CUDA Rust device kernels

This standalone crate compiles device code with cuda-oxide from NVIDIA's cuda-rust revision `42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e`. The host crate uses `cuda-core` from the same revision. Compile the device code separately using Rust 1.99.1, the rustc-dev, rust-src and llvm-tools components, and CUDA Toolkit 13.0 or newer.

From the repository root, with the toolkit root set to `CUDA_TOOLKIT_PATH`:

```bash
rustup toolchain install 1.99.1 --profile minimal --component rust-src --component rustc-dev --component llvm-tools
scripts/build_cuda_kernels.sh
```

The script fetches the pinned compiler into `target/cuda-rust`, builds cargo-oxide, compiles the kernels with the pinned LLVM, and validates the image with `ptxas`. Pass a path to an existing checkout at the pinned revision to reuse it. The generated `packed.ptx` and `build-info.txt` in `rust/backend/cuda/artifacts` are committed alongside the host runtime, so they are included in Cargo source packages. The normal Cargo build with `--features cuda` embeds the PTX directly in the host library, so a wheel build can use the prebuilt artifact without running the device compiler.

The portable image targets `sm_80` and uses PTX 7.0. It is forward-compatible on newer NVIDIA GPUs with a compatible CUDA driver. The diagnostic runtime checks compute capability before loading the module.

| Entry point | Launch ABI | Output |
|---|---|---|
| `xtr_decode_2bit` | input device address (u64), output device address (u64), packed byte count (u32) | Four bucket IDs per byte, in dimension order |
| `xtr_decode_4bit` | input device address (u64), output device address (u64), packed byte count (u32) | Two bucket IDs per byte, in dimension order |

Each CUDA thread reads one input byte and writes a disjoint output range. The host checks the quantization width and sizes and retains both device allocations until completion.

The fused scoring entries `xtr_score_{2bit,4bit}_d128`, `xtr_score_{2bit,4bit}_d128_warp` and `xtr_score_{2bit,4bit}_generic` take four u64 device addresses (packed rows, raw-code LUTs, tile descriptors, FP32 output) followed by the u32 packed row width. Each block consumes one 32-byte tile descriptor (u64 source row, u64 output row, u32 count, u32 token, f32 centroid score, u32 padding) and emits up to 256 scores into its disjoint output segment. The D=128 specialization stages each token's LUT in shared memory; the generic thread kernel reads the LUT directly. The warp specialization changes the accumulation order through warp shuffles.

Ranked search uses `xtr_scatter_{2bit,4bit}_shared` for dimensions up to 128
with packed row widths divisible by eight. Each block stages the token's lookup
table and loads aligned 64-bit words. Other widths use the generic byte loop.
Both accumulate in packed byte order and update token maxima directly.
