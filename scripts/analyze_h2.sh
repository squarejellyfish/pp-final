#!/usr/bin/env bash
# H2 for one target: low-rank adapt the frozen 4090 model on target cal, then evaluate on target held_out.
#   bash scripts/analyze_h2.sh results_raw/E1_rtx4090 results_raw/E2_rtx5070ti
#   bash scripts/analyze_h2.sh results_raw/E1_rtx4090 results_raw/E2_rtx3090
#   BUDGET=2.0 bash scripts/analyze_h2.sh ...   (loose budget: every held-out trace is feasible)
# C_cal_s = billed wall time of the target cal split; bw-ratio = STREAM_4090 / STREAM_target.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"; export PATH="$ROOT/.venv/bin:$PATH"
SRC="$1"; TGT="$2"; MAN="${MANIFEST:-traces_generated/manifest_v1/manifest_v1.json}"
BUDGET="${BUDGET:-0.194}"   # tight (Qwen3-8B 24 GiB envelope); BUDGET=2.0 gives the loose run
read -r CCAL BW < <(python - "$SRC" "$TGT" <<'PY'
import csv, glob, json, sys
src, tgt = sys.argv[1:]
bw = lambda d: json.load(open(sorted(glob.glob(f"{d}/*/stream.json"))[-1]))["d2d_copy_gbps_read_plus_write"]
ccal = sum(float(r["wall_s"]) for r in csv.DictReader(open(f"{tgt}/cal/gpu_ledger.csv")))
print(f"{ccal:.1f} {bw(src) / bw(tgt):.4f}")
PY
)
echo "C_cal_s=$CCAL bw_ratio=$BW"
python src/evaluation.py adapt --source "$SRC/model_4090.json" --results "$TGT/cal/results.csv" --manifest "$MAN" \
  --out "$TGT/model_adapted.json"
python src/evaluation.py evaluate --results "$TGT/held_out/results.csv" --memory "$TGT/held_out/memory_isolated.csv" \
  --manifest "$MAN" --source "$SRC/model_4090.json" --adapted "$TGT/model_adapted.json" --budget-gib "$BUDGET" \
  --c-cal-s "$CCAL" --bw-ratio "$BW" --out-dir "$TGT/eval_budget$BUDGET"
