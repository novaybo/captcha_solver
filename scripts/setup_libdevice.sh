#!/usr/bin/env bash
set -euo pipefail

# Project-local helper: find system libdevice.10.bc and create a project symlink ./libdevice.10.bc
# This is a non-invasive, project-only fix.

candidates=(
  "/usr/lib/nvidia-cuda-toolkit/libdevice/libdevice.10.bc"
  "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc"
  "/usr/local/cuda/lib/nvvm/libdevice/libdevice.10.bc"
)

# Try to discover triton-installed libdevice (if present)
triton_path=""
if python3 -c "import importlib,sys
try:
    m=importlib.import_module('triton')
    import os
    p=os.path.join(os.path.dirname(m.__file__), 'backends','nvidia','lib','libdevice.10.bc')
    print(p)
except Exception:
    pass" >/tmp/_triton_search 2>/dev/null; then
  triton_path=$(cat /tmp/_triton_search)
  rm -f /tmp/_triton_search
  if [ -n "$triton_path" ]; then
    candidates+=("$triton_path")
  fi
fi

for f in "${candidates[@]}"; do
  if [ -f "$f" ]; then
    echo "Found libdevice at: $f"
    if [ -e "libdevice.10.bc" ]; then
      echo "Project-local libdevice.10.bc already exists (skipping creation)."
      echo "Target: $(readlink -f libdevice.10.bc)"
    else
      ln -s "$f" ./libdevice.10.bc
      echo "Created symlink: ./libdevice.10.bc -> $f"
    fi
    exit 0
  fi
done

echo "libdevice.10.bc not found in usual locations."
echo "You can either install the CUDA toolkit, or place a copy/symlink of the appropriate libdevice.10.bc file in the project root."
exit 1
