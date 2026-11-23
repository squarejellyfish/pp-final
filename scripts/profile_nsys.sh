#!/usr/bin/env bash
# E4 timeline + dispatched kernel names for one arm segment (NVTX ranges per component).
#   bash scripts/profile_nsys.sh compact 4 32768 16 [out-prefix]
# Standalone job: never mix with latency runs.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; source "$ROOT/scripts/env.sh"
ARM="$1"; B="$2"; L="$3"; H="$4"; OUT="${5:-$ROOT/results_raw/E4/nsys_${ARM}_b${B}_l${L}_h${H}}"
mkdir -p "$(dirname "$OUT")"
nsys profile --capture-range=cudaProfilerApi --trace=cuda,nvtx,osrt --force-overwrite=true -o "$OUT" \
  python "$ROOT/src/bench_runner.py" profile --arm "$ARM" --B "$B" --L "$L" --H "$H" --exp-id E4 \
  --out-dir "$ROOT/results_raw/E4"
nsys stats --report cuda_gpu_kern_sum --format csv -o "$OUT" "$OUT.nsys-rep" >/dev/null
echo "kernel summary -> ${OUT}_cuda_gpu_kern_sum.csv"
