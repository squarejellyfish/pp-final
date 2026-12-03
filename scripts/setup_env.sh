#!/usr/bin/env bash
# Create the pinned Impl-A GPU environment in ./.venv (Linux + CUDA 12.x driver + CUDA 12.8 toolkit).
#
#   bash scripts/setup_env.sh            # create/update .venv
#   source scripts/env.sh                # export CUDA_HOME/PATH for FlashInfer JIT
#
# FlashInfer 0.7.5.post1 JIT-compiles attention kernels on first use (~1-2 min per
# (dtype, mask-mode) variant; cached under ~/.cache/flashinfer).  It needs nvcc from a
# CUDA 12.x toolkit; set CUDA_HOME if it is not /usr/local/cuda.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="${PYTHON:-python3}"
cd "$ROOT"
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
# Install torch first from the cu128 index, then the rest with --no-deps-safe pins.
.venv/bin/pip install -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -q -r requirements-gpu.txt
.venv/bin/pip uninstall -y -q pynvml 2>/dev/null || true   # deprecated shim; nvidia-ml-py provides pynvml
.venv/bin/pip check
.venv/bin/python -c "import torch, flashinfer; print('torch', torch.__version__, 'cuda', torch.version.cuda, '| flashinfer', flashinfer.__version__)"
