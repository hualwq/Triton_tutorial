#!/usr/bin/env bash
# Run one tutorial example while retaining every NVIDIA compilation stage.

set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-$ROOT/../.venv/bin/python}"
EXAMPLE="${1:-examples/01_vector_add.py}"

if [[ "$EXAMPLE" != /* ]]; then
  EXAMPLE="$ROOT/$EXAMPLE"
fi
if [[ ! -f "$EXAMPLE" ]]; then
  echo "Example not found: $EXAMPLE" >&2
  exit 2
fi
if [[ ! -x "$PYTHON" ]]; then
  echo "Python executable not found: $PYTHON" >&2
  exit 2
fi

shift || true
mkdir -p "$ROOT/artifacts/cache" "$ROOT/artifacts/dump"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$ROOT/artifacts/cache}"
export TRITON_DUMP_DIR="${TRITON_DUMP_DIR:-$ROOT/artifacts/dump}"
export TRITON_KERNEL_DUMP=1
export TRITON_ALWAYS_COMPILE=1

echo "TRITON_DUMP_DIR=$TRITON_DUMP_DIR"
"$PYTHON" "$EXAMPLE" "$@"
"$PYTHON" "$ROOT/tools/inspect_artifacts.py" "$TRITON_DUMP_DIR"
