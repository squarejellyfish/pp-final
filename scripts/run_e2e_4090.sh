#!/usr/bin/env bash
# Rebuttal promise #3 (zwvH W4, end-to-end) + promise #1 arms, on one RTX 4090 (24 GB) box.
#   CUDA_HOME=/usr/local/cuda-12.8 bash scripts/run_e2e_4090.sh [out_dir]
# Steps, all on the same host (the replay is host-bound, F4/F7, so W and T must share a host):
#   1. arms: compact/masked/masked_nosync/indexed on the 12 cal+held_out traces (~15-20 min)
#   2. nonattn: synthetic Qwen3-8B non-attention step (rebuttal's 18.6/19.0 ms on the 5070 Ti)
#   3. realstep: real HF Qwen3-8B decode step at a 128-token context (~16 GB HF download; fits in 24 GB)
#   4. project: whole-step Compact-vs-Masked gain at H=64 with each W (synthetic = upper bound,
#      eager HF = lower bound: it over-counts launch overhead)
#   5. e2e: real Qwen3-8B decoding (SnapKV eviction per layer, all 36 layers through FlashInfer),
#      compact / masked / dense, 8K B=1,4 and 32K B=1, r=0.25,0.5 (~15 min; scripts/e2e_decode.py)
# Ship <out_dir> back (results_raw/ is gitignored). Don't run other GPU jobs on the box meanwhile.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}" PATH="${CUDA_HOME}/bin:$ROOT/.venv/bin:$PATH"
OUT="${1:-results_raw/R2_rtx4090_e2e}"; MAN=traces_generated/manifest_v1
[ -d .venv ] || bash scripts/setup_env.sh
python -c "import transformers" 2>/dev/null || pip install -q "transformers>=4.51"
mkdir -p "$OUT"; lscpu > "$OUT/lscpu.txt"; nvidia-smi > "$OUT/nvidia-smi.txt"; git rev-parse HEAD > "$OUT/git_sha.txt"
[ -f "$MAN/manifest_v1.json" ] || python src/trace_gen.py manifest --out-dir "$MAN" --oracle small

echo "##### 1. arms";     bash scripts/run_rebuttal_arms.sh "$OUT/arms" 2>&1 | tee "$OUT/arms.log"
echo "##### 2. nonattn";  python scripts/rebuttal_extras.py nonattn | tee "$OUT/nonattn.json"
echo "##### 3. realstep"; python scripts/rebuttal_extras.py realstep | tee "$OUT/realstep.json"
echo "##### 4. project"
for w in nonattn realstep; do
  python scripts/rebuttal_extras.py project "$OUT/arms" "$OUT/$w.json" 64 > "$OUT/projection_$w.csv" 2> "$OUT/projection_$w.json"
  echo "$w: $(cat "$OUT/projection_$w.json")"
done
echo "##### 5. e2e";      python scripts/e2e_decode.py --out-dir "$OUT/e2e" 2>&1 | grep -v -i -E "warn|layout|cutlass" | tee "$OUT/e2e.log"
