#!/usr/bin/env bash
# Build the complete DeepSeek-V4.1-Flash-1214 4x DGX Spark stack:
#   1. C++/CUDA engine (dsgb10_rank, dsw_convert, dsw_verify, engram_pack) for GB10 sm_121a
#   2. Rust HTTP frontend (dsfront) with /v1/chat/completions, /v1/completions, /tokenize
#   3. Hardware CRC32C shared library for the 1 GB Blackfrost v2 weight patcher
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 16)}"
[[ -d "$HOME/.cargo/bin" ]] && export PATH="$HOME/.cargo/bin:$PATH"

# Detect nvcc (CUDA 13.5+ recommended for GB10 sm_121a)
if [[ -n "${CUDA_COMPILER:-}" ]]; then
  NVCC="$CUDA_COMPILER"
elif [[ -n "${CUDA_HOME:-}" && -x "${CUDA_HOME}/bin/nvcc" ]]; then
  NVCC="${CUDA_HOME}/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
  NVCC="$(command -v nvcc)"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
  NVCC="/usr/local/cuda/bin/nvcc"
else
  echo "ERROR: nvcc not found. Install CUDA Toolkit (13.5+ recommended) or set CUDA_HOME / CUDA_COMPILER." >&2
  exit 1
fi

echo "=== [1/3] Building C++/CUDA engine (sm_121a) with $NVCC (jobs=$JOBS) ==="
"$NVCC" --version | tail -n 2
cmake -S "$ROOT/engine" -B "$ROOT/engine/build" \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$NVCC"
cmake --build "$ROOT/engine/build" -j "$JOBS" \
  --target dsgb10_rank dsw_convert dsw_verify engram_pack

echo "=== [2/3] Building Rust frontend (dsfront) ==="
(cd "$ROOT/frontend" && cargo build --release)

echo "=== [3/3] Building hardware CRC32C helper for Blackfrost v2 patcher ==="
mkdir -p "$ROOT/scripts/blackfrost_v2/build"
CRC_ARCH="-march=native"
[[ "$(uname -m)" == "aarch64" ]] && CRC_ARCH="-march=armv8-a+crc"
g++ -O3 -shared -fPIC "$CRC_ARCH" \
  "$ROOT/scripts/blackfrost_v2/crc32c_lib.cpp" \
  -o "$ROOT/scripts/blackfrost_v2/build/libcrc32c.so"

echo ""
echo "Build complete:"
echo "  Engine   : $ROOT/engine/build/server/dsgb10_rank"
echo "  Weights  : $ROOT/engine/build/weights/dsw_convert"
echo "  Engram   : $ROOT/engine/build/engram/engram_pack"
echo "  Frontend : $ROOT/frontend/target/release/dsfront"
echo "  CRC32C   : $ROOT/scripts/blackfrost_v2/build/libcrc32c.so"
