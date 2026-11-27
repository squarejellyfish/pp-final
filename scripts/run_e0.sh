#!/usr/bin/env bash
# E0 blocking pilot (Impl-A side) on one GPU.  Gates P1-P4 (spec Section 3.5):
#   P1/P2  pytest GPU self-check + Impl-B fixture equivalence (if fixtures/pilot_tiny_v1.npz exists)
#   P3     isolated-subprocess peak memory on the two large corners
#   P4     core GPU-hour forecast from the ledger
#
# Exit status: nonzero if any gate fails.  P1/P2 failures (including a missing Impl-B fixture)
# abort immediately; P3 and P4 are both evaluated and reported, then the script exits 1 if
# either failed.
#   bash scripts/run_e0.sh [--device cuda:0] [--out-dir results_raw/E0] [--dtype bfloat16] [--layers-per-plan 36] [--quick]
#
# --quick: R=3 pairs, H<=16, small corners (plumbing check only; never use for the gate decision).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
source "$ROOT/scripts/env.sh"
DEVICE=cuda:0; OUT="$ROOT/results_raw/E0"; DTYPE=bfloat16; LAYERS=36; QUICK=0
while [ $# -gt 0 ]; do case "$1" in
  --device) DEVICE="$2"; shift 2;; --out-dir) OUT="$2"; shift 2;; --dtype) DTYPE="$2"; shift 2;;
  --layers-per-plan) LAYERS="$2"; shift 2;;
  --quick) QUICK=1; shift;; *) echo "unknown arg $1"; exit 2;; esac; done
mkdir -p "$OUT"
BR=(python "$ROOT/src/bench_runner.py")
if [ $QUICK = 1 ]; then PAIRS=(--pairs 3 --max-pairs 3); HG=1,4,16; CORNERS=("1 8192" "4 16384");
else PAIRS=(--pairs 10 --max-pairs 30); HG=1,2,4,8,16,32,64; CORNERS=("1 8192" "4 65536"); fi

echo "== env manifest";  python "$ROOT/scripts/check_env.py" --device "${DEVICE#cuda:}" --out "$OUT/check_env.json" >/dev/null
echo "== P1/P2: GPU self-check";  python -m pytest -q "$ROOT/tests/test_gpu_adapters.py" --device "$DEVICE" | tail -1
FIXTURE="$ROOT/fixtures/pilot_tiny_v1.npz"
[ -f "$FIXTURE" ] || { echo "GATE P1 FAIL: $FIXTURE not found" >&2; exit 1; }
echo "== P1/P2: Impl-B fixture";  python -m pytest -q -rs "$ROOT/tests/test_pilot_equivalence.py" --fixture "$FIXTURE" --device "$DEVICE" | tail -2
echo "== STREAM D2D";             "${BR[@]}" stream --device "$DEVICE" --exp-id E0 --out-dir "$OUT" | grep gbps
for c in "${CORNERS[@]}"; do
  set -- $c
  echo "== corner B=$1 L=$2: paired latency (layers_per_plan=$LAYERS)"
  "${BR[@]}" latency --device "$DEVICE" --exp-id E0 --out-dir "$OUT" --B "$1" --L "$2" --r 0.25 \
      --pattern scattered --dtype "$DTYPE" --layers-per-plan "$LAYERS" --H-grid "$HG" "${PAIRS[@]}" | grep -E "^\s+(compact|masked)@|wrote"
  echo "== corner B=$1 L=$2: isolated memory"
  "${BR[@]}" memory --device "$DEVICE" --exp-id E0 --out-dir "$OUT" --B "$1" --L "$2" --r 0.25 \
      --pattern scattered --dtype "$DTYPE" --H-grid "$HG" | grep -E "^\[memory\] (compact|masked)"
done
echo "== P3: headroom check (largest corner must leave >= 15% of VRAM)"
GATE_FAIL=0
python - "$OUT" <<'PY' || { echo "GATE P3 FAIL" >&2; GATE_FAIL=1; }
import csv, glob, sys, torch
vram = torch.cuda.get_device_properties(0).total_memory / 2**30
rows = [r for f in glob.glob(sys.argv[1] + "/*/memory_isolated.csv") for r in csv.DictReader(open(f))]
if not rows:
    print("no memory_isolated.csv rows found -> FAIL")
    sys.exit(1)
worst = max(float(r["nvml_process_peak_gib"]) for r in rows)
ok = worst <= 0.85 * vram
print(f"worst nvml process peak {worst:.3f} GiB of {vram:.2f} GiB -> headroom {(1 - worst / vram):.1%}",
      "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
PY
echo "== P4: core budget forecast"
P4_LOG="$OUT/e0_forecast.txt"
python "$ROOT/scripts/e0_forecast.py" --out-dir "$OUT" > "$P4_LOG" 2>&1 || { GATE_FAIL=1; P4_FAIL=1; }
tail -14 "$P4_LOG"
[ "${P4_FAIL:-0}" = 1 ] && echo "GATE P4 FAIL (see $P4_LOG)" >&2
exit $GATE_FAIL
