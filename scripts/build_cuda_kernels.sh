#!/usr/bin/env bash
# Build portable device artifacts independently of the application's host build.
set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
revision=42786cc8aaf83bbaa2dafc9eedb1a82eb366f88e
toolchain=1.99.1
checkout=${1:-"$repo/target/cuda-rust"}
export CUDA_TOOLKIT_PATH=${CUDA_TOOLKIT_PATH:-${CUDA_HOME:-/usr/local/cuda}}
export PATH="$CUDA_TOOLKIT_PATH/bin:$PATH"

if [[ ! -d "$checkout/.git" ]]; then
    mkdir -p "$checkout"
    git -C "$checkout" init
    git -C "$checkout" remote add origin https://github.com/NVIDIA/cuda-rust.git
    git -C "$checkout" fetch --depth 1 origin "$revision"
    git -C "$checkout" checkout --detach FETCH_HEAD
fi
checkout=$(cd "$checkout" && pwd)
if [[ $(git -C "$checkout" rev-parse HEAD) != "$revision" ]] || ! git -C "$checkout" diff HEAD --quiet; then
    echo "Expected an unmodified cuda-rust checkout at $revision" >&2
    exit 1
fi

sysroot=$(rustc +"$toolchain" --print sysroot)
host=$(rustc +"$toolchain" -vV | sed -n 's/^host: //p')
export CUDA_OXIDE_LLC="$sysroot/lib/rustlib/$host/bin/llc"
# The device crate pins the same dependency revision as the host runtime.
# Let cargo-oxide resolve its backend from that pinned source.
unset CUDA_OXIDE_BACKEND

compiler_target="$repo/target/cuda-oxide-driver"
(
    cd "$checkout/cuda-oxide"
    CARGO_TARGET_DIR="$compiler_target" cargo +"$toolchain" build --release --locked -p cargo-oxide
)

kernel_target="$repo/target/cuda-kernel-build"
artifact_dir="$repo/rust/backend/cuda/artifacts"
(
    cd "$repo/cuda-kernels"
    # The backend emits a sidecar during compilation. Force just this package's
    # device compilation even when Cargo has cached the rest of the graph.
    CARGO_TARGET_DIR="$kernel_target" cargo +"$toolchain" clean --release -p xtr-warp-cuda-kernels
    rm -f xtr_warp_cuda_kernels.ptx
    "$compiler_target/release/cargo-oxide" oxide build --arch sm_80 --no-fmad \
        --cargo-target-dir "$kernel_target" -- --release --locked

    grep -q '^\.target sm_80' xtr_warp_cuda_kernels.ptx
    # Validate that the selected toolkit can assemble the portable image.
    ptxas -arch=sm_80 xtr_warp_cuda_kernels.ptx -o "$kernel_target/packed.cubin"
    install -m 644 xtr_warp_cuda_kernels.ptx "$artifact_dir/packed.ptx"
    {
        echo "cuda-rust revision $revision"
        rustc +"$toolchain" -V
        "$CUDA_OXIDE_LLC" --version | sed -n '2p'
        nvcc --version
        sed -n '/^\.version /p; /^\.target /p; /^\.address_size /p' "$artifact_dir/packed.ptx"
        (cd "$repo" && sha256sum cuda-kernels/Cargo.toml cuda-kernels/Cargo.lock cuda-kernels/src/main.rs rust/backend/cuda/artifacts/packed.ptx)
    } > "$artifact_dir/build-info.txt"
)
