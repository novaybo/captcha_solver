#!/usr/bin/env bash
set -euo pipefail

# Wrapper to run training with XLA_FLAGS pointing to project libdevice symlink directory (if present)
if [ -f "$(pwd)/libdevice.10.bc" ]; then
  export XLA_FLAGS="--xla_gpu_cuda_data_dir=$(pwd)"
  echo "Exported XLA_FLAGS=$XLA_FLAGS"
else
  echo "Warning: local libdevice.10.bc not found in project root."
  echo "Run: scripts/setup_libdevice.sh"
fi

# Use project virtualenv's python if available, otherwise fall back to system python
if [ -x "/home/dante/VSCode/.virtual_env/bin/python3" ]; then
  PYTHON="/home/dante/VSCode/.virtual_env/bin/python3"
elif [ -x "$(cd "$(pwd)/../../" && pwd)/bin/python3" ]; then
  PYTHON="$(cd "$(pwd)/../../" && pwd)/bin/python3"
else
  PYTHON="$(which python3)"
fi

echo "Using python: $PYTHON"
"$PYTHON" main.py "$@"
