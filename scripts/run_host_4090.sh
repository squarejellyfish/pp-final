#!/usr/bin/env bash
# Plan A, reference host (Impl-A local RTX 4090): E0 re-check -> Qwen3-8B capture -> E1 -> E4 -> source fit.
#   CUDA_HOME=/usr/local/cuda-12.8 bash scripts/run_host_4090.sh
# Needs ~12 GB disk for traces + HF download of Qwen/Qwen3-8B (~16 GB). Ship results_raw/E1_rtx4090*
# and results_raw/E4 back to the team (results_raw/ is gitignored).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" PATH="${CUDA_HOME}/bin:$ROOT/.venv/bin:$PATH"
[ -d .venv ] || bash scripts/setup_env.sh
mkdir -p results_raw && lscpu > results_raw/lscpu_rtx4090.txt   # F7: record the host CPU
MAN=traces_generated/manifest_v1; REAL=traces_generated/qwen3_real_v1; OUT=results_raw/E1_rtx4090

echo "##### E0 (gates P1-P4)";            bash scripts/run_e0.sh --out-dir results_raw/E0_rtx4090
echo "##### Qwen3-8B real-trace capture"
python -c "import transformers, datasets" 2>/dev/null || pip install -q "transformers>=4.51" datasets
[ -f "$REAL/manifest_qwen3_real.json" ] || python scripts/capture_qwen3_traces.py \
    --dataset Salesforce/wikitext --dataset-config wikitext-103-raw-v1 --dataset-split test \
    --lengths 8192,32768 --batch-sizes 1 --ratios 0.25,0.5 --layers 0,17,35 --out-dir "$REAL"
echo "##### manifest_v1 traces (all splits)"
[ -f "$MAN/manifest_v1.json" ] && [ -d "$MAN/dev" ] || python src/trace_gen.py manifest --out-dir "$MAN" --oracle small
echo "##### E1 synthetic sweep";          bash scripts/run_sweep.sh --exp-id E1 --splits dev,held_out,cal --manifest "$MAN" --out-dir "$OUT"
echo "##### E1 real Qwen3 traces"
# F10: l35 (final decoder layer) real-trace held_out cell is a borderline bf16 oracle-tolerance
# case (masked fails strict allclose on this one cell while cross-path compact/masked agreement
# holds); --allow-mismatch keeps the row (with its oracle_ok=False recorded) instead of aborting
# the sweep. See docs/impl-a-runtime.md F10 for the investigation and scope.
bash scripts/run_sweep.sh --exp-id E1 --splits held_out --manifest "$REAL" --out-dir "${OUT}_real" --allow-mismatch
echo "##### E4 profiling (standalone)"
if command -v nsys >/dev/null; then for a in compact masked; do bash scripts/profile_nsys.sh $a 4 32768 16; done; else echo "nsys missing, skip"; fi
if command -v ncu  >/dev/null; then for a in compact masked; do bash scripts/profile_ncu.sh  $a 4 32768 4;  done; else echo "ncu missing, skip"; fi
echo "##### H1 crossover + frozen source model"
python src/evaluation.py crossover --results "$OUT/dev/results.csv" --manifest "$MAN/manifest_v1.json" --out "$OUT/crossover_dev.csv"
python src/evaluation.py fit --results "$OUT/dev/results.csv" --manifest "$MAN/manifest_v1.json" --out "$OUT/model_4090.json"
echo "done: freeze $OUT/model_4090.json before anyone opens target held-out results"
