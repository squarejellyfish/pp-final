#!/usr/bin/env bash
# Plan A, rented 2x RTX 3090 box: E0 on the new target -> E2 (3090 target) -> E3 strong/weak scaling P=1,2.
#   CUDA_HOME=/usr/local/cuda-12.8 bash scripts/run_host_3090x2.sh
# Ship results_raw/{E0_rtx3090,E2_rtx3090,E3_rtx3090} back (results_raw/ is gitignored).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" PATH="${CUDA_HOME}/bin:$ROOT/.venv/bin:$PATH"
[ -d .venv ] || bash scripts/setup_env.sh
MAN=traces_generated/manifest_v1
mkdir -p results_raw/E3_rtx3090
nvidia-smi topo -m | tee results_raw/E3_rtx3090/topology.txt     # NVLink vs PCIe, for the paper
lscpu | tee results_raw/E3_rtx3090/lscpu.txt   # F7: small cells are host-bound on weak CPUs

echo "##### E0 on sm_86 (gates P1-P4)";   CUDA_VISIBLE_DEVICES=0 bash scripts/run_e0.sh --out-dir results_raw/E0_rtx3090
echo "##### cal + held_out traces"
[ -d "$MAN/cal" ] && [ -d "$MAN/held_out" ] || python src/trace_gen.py manifest --out-dir "$MAN" --oracle small --splits cal,held_out
echo "##### E2 target sweep (GPU 0 only)"
CUDA_VISIBLE_DEVICES=0 bash scripts/run_sweep.sh --exp-id E2 --splits cal,held_out --manifest "$MAN" --out-dir results_raw/E2_rtx3090
echo "##### E3 request-shard scaling P=1,2 (both GPUs, nothing else running)"
CUDA_VISIBLE_DEVICES=0,1 ALLOCATION_NOTE="rented 2x RTX 3090, CUDA_VISIBLE_DEVICES=0,1" \
  bash scripts/run_e3.sh "1 2" results_raw/E3_rtx3090
