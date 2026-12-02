#!/usr/bin/env bash
# E1/E2 trace sweep on one GPU: STREAM + paired latency + isolated memory for every trace of the
# chosen splits. Output goes to one subdir per split (<out>/<split>/), so each split has its own
# gpu_ledger.csv (sum of <out>/cal/gpu_ledger.csv wall_s = C_cal_s for H2), and merged
# results.csv / memory_isolated.csv per split, validated with result_export.
#   bash scripts/run_sweep.sh --exp-id E1 --splits dev,held_out,cal --out-dir results_raw/E1_rtx4090
#   bash scripts/run_sweep.sh --exp-id E2 --splits cal,held_out     --out-dir results_raw/E2_rtx3090
# Traces: python src/trace_gen.py manifest --out-dir traces_generated/manifest_v1 --oracle small [--splits ...]
# M_budget is the 24 GiB-envelope reference (0.194 GiB/layer) on every GPU, so all GPUs solve the
# same decision problem (a 16 GiB card has no Qwen3-8B-derived budget of its own).
# Never run two latency sweeps on one host at once: the harness is host-bound (F4).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" PATH="${CUDA_HOME}/bin:$ROOT/.venv/bin:$PATH"
DEVICE=cuda:0; OUT=""; MAN="$ROOT/traces_generated/manifest_v1"; BUDGET=0.194; EXP=E2; SPLITS=cal,held_out; EXTRA=()
while [ $# -gt 0 ]; do case "$1" in
  --device) DEVICE="$2"; shift 2;; --out-dir) OUT="$2"; shift 2;; --manifest) MAN="$2"; shift 2;;
  --M-budget-gib) BUDGET="$2"; shift 2;; --exp-id) EXP="$2"; shift 2;; --splits) SPLITS="$2"; shift 2;;
  --allow-mismatch) EXTRA+=("--allow-mismatch"); shift;;
  *) echo "unknown arg $1"; exit 2;; esac; done
[ -n "$OUT" ] || { echo "--out-dir required"; exit 2; }
mkdir -p "$OUT"
python "$ROOT/scripts/check_env.py" --device "${DEVICE#cuda:}" --out "$OUT/check_env.json" >/dev/null
python "$ROOT/src/bench_runner.py" stream --device "$DEVICE" --exp-id "$EXP" --out-dir "$OUT" | grep gbps
for split in ${SPLITS//,/ }; do
  shopt -s nullglob; traces=("$MAN/$split"/*.npz); shopt -u nullglob
  [ ${#traces[@]} -gt 0 ] || { echo "no traces in $MAN/$split" >&2; exit 1; }
  for npz in "${traces[@]}"; do
    echo "== $EXP $split $(basename "$npz" .npz)"
    common=(--device "$DEVICE" --exp-id "$EXP" --out-dir "$OUT/$split" --trace-npz "$npz" --trace-prefix ""
            --split "$split" --M-budget-gib "$BUDGET")
    python "$ROOT/src/bench_runner.py" latency "${common[@]}" "${EXTRA[@]}" | grep -E "validation|wrote|@H(1|64):"
    python "$ROOT/src/bench_runner.py" memory  "${common[@]}" | grep -E "^\[memory\] (compact|masked)  H= 64"
  done
  python - "$OUT/$split" <<'PY'
import csv, glob, sys
d = sys.argv[1]
for name in ("results.csv", "memory_isolated.csv"):
    rows = [r for f in sorted(glob.glob(f"{d}/*/{name}")) for r in csv.DictReader(open(f))]
    with open(f"{d}/{name}", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"merged {len(rows)} rows -> {d}/{name}")
PY
  python "$ROOT/src/result_export.py" validate --results "$OUT/$split/results.csv" \
      --memory "$OUT/$split/memory_isolated.csv" --ledger "$OUT/$split/gpu_ledger.csv" --aggregate
done
