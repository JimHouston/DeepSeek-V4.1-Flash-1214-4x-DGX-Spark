#!/usr/bin/env bash
# Optional CPU-pinned wrapper for dsfront on NVIDIA DGX Spark (20-core Grace ARM64).
# Pins HTTP/tokenizer threads away from CUDA/RDMA polling cores.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DSFRONT_BIN="${DSFRONT_RAW_BIN:-$ROOT/frontend/target/release/dsfront}"
DSFRONT_CPUS="${DSFRONT_CPUS:-0-4,10-14,17-19}"

if command -v taskset >/dev/null 2>&1 && [[ -n "$DSFRONT_CPUS" ]]; then
  exec taskset -c "$DSFRONT_CPUS" "$DSFRONT_BIN" "$@"
else
  exec "$DSFRONT_BIN" "$@"
fi
