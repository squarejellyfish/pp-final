#!/usr/bin/env bash
# Rebuttal ablation: compact vs masked vs masked_nosync (sync-free mask) vs indexed (keep, page size 1)
# on every cal + held_out synthetic trace, same paired protocol as E1/E2.
#   bash scripts/run_rebuttal_arms.sh results_raw/R1_rtx5070ti_arms
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; OUT="${1:?out dir}"; MAN="$ROOT/traces_generated/manifest_v1"
for split in cal held_out; do
  for npz in "$MAN/$split"/*.npz; do
    echo "== $split $(basename "$npz" .npz)"
    "$ROOT/.venv/bin/python" "$ROOT/src/bench_runner.py" latency --device cuda:0 --exp-id E5 --out-dir "$OUT/$split" \
      --trace-npz "$npz" --trace-prefix "" --split "$split" --M-budget-gib 0.194 \
      --arms compact,masked,masked_nosync,indexed | grep -E "validation|wrote|@H(1|8|64):"
  done
done
