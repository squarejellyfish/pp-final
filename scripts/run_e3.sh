#!/usr/bin/env bash
# E3 physical multi-GPU request-shard scaling on identical GPUs (spec Section 5.3).
#   bash scripts/run_e3.sh "1 2 4" [out-dir]
# Strong: B_tot=8 (8/P per GPU); weak: B_per_gpu=2; L=32k, r=0.25, H=16; NCCL; every GPU billed.
# Pin the GPUs with CUDA_VISIBLE_DEVICES and record the allocation in --allocation-note.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/env.sh"
PS="${1:-1 2 4}"; OUT="${2:-$ROOT/results_raw/E3}"
LAYERS="${LAYERS_PER_PLAN:-36}"
NOTE="${ALLOCATION_NOTE:-CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}}"
for P in $PS; do
  for MODE in strong weak; do
    torchrun --standalone --nproc_per_node "$P" "$ROOT/src/bench_runner.py" -- scale --mode "$MODE" \
      --B-tot 8 --B-per-gpu 2 --L 32768 --r 0.25 --H 16 --layers-per-plan "$LAYERS" --repeats 10 --exp-id E3 \
      --out-dir "$OUT" --allocation-note "$NOTE" | grep "\[scale\]"
  done
done
