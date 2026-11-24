#!/usr/bin/env bash
# E4 DRAM bytes / sector efficiency for one arm segment (spec Table 3 metrics).
#   bash scripts/profile_ncu.sh masked 4 32768 4 [out-prefix]
# Keep H small: ncu replays every kernel.  Standalone job (ncu locks clocks).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; source "$ROOT/scripts/env.sh"
ARM="$1"; B="$2"; L="$3"; H="$4"; OUT="${5:-$ROOT/results_raw/E4/ncu_${ARM}_b${B}_l${L}_h${H}}"
mkdir -p "$(dirname "$OUT")"
METRICS=dram__bytes_read.sum,dram__bytes_write.sum,gpu__time_duration.sum,lts__t_sectors_srcunit_tex_op_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed
ncu --profile-from-start off --metrics "$METRICS" --csv --log-file "$OUT.csv" \
  python "$ROOT/src/bench_runner.py" profile --arm "$ARM" --B "$B" --L "$L" --H "$H" --exp-id E4 \
  --out-dir "$ROOT/results_raw/E4"
echo "metrics -> $OUT.csv"
