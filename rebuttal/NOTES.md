# Rebuttal numbers: where they come from

Build: `cd rebuttal && pdflatex rebuttal.tex` (run twice). Paper #35.

| Rebuttal claim | Source |
|---|---|
| Table 1 (masked / masked no-sync / keep page-size-1 vs compact), CIs, per-step slope | `bash scripts/run_rebuttal_arms.sh results_raw/R1_rtx5070ti_arms` (RTX 5070 Ti, 12 cal+held_out traces, 2026-12-08); arms in `src/layout_indexed.py` and `masked_nosync` (= `MaskedArm(mask_format="packed_nosync")`) in `src/bench_runner.py` |
| T_ctrl 0.47 ms median / 0.65 ms max (168 cells) | `python scripts/rebuttal_extras.py ctrl` (5070 Ti host) |
| Charged-T_ctrl regret 1.0-2.3% median, 12.3% / 53.3% max | E2 `eval_budget{0.194,2.0}/decisions.csv`, unchanged_source, +0.47 ms per decision |
| Non-attention step 18.6 / 19.0 ms; projected step gain 1.05-2.10x (median 1.26) at H=64 | `python scripts/rebuttal_extras.py nonattn` + R1 medians: (64 W + T_masked(64)) / (64 W + T_compact(64)) |
| Budget sweep: compact first ruled out below 0.192 GiB; 20-38% of 280 cells masked-only at 0.150-0.185 GiB | E1 `memory_isolated.csv` (synthetic + real), incremental peak = peak_alloc - baseline_alloc |
| 14 of 28 held-out cells masked-only; controller 0 violations; max regret 0 / 2.8 / 29.9% | `src/evaluation.py evaluate` on E1/E2 held_out at budgets 0.15, 0.17, 0.185 with the source model |
| wGj6: held-out traces, Masked wins only at H=1 (4 of 8), Compact faster from H<=4 | `src/evaluation.py crossover --results results_raw/E1_rtx4090/held_out/results.csv` (pointwise 95% CIs) |
| qGZe: in-place compaction peak ~0.157 GiB at 32K, B=1, 50% (not measured) | Paper memory model: R(L_orig) S_tok (0.125 GiB) + one staging temporary of N_kept S_tok / 2 (0.031 GiB); appends fit in the freed slots |
| (Revised paper, promise #3) Real end-to-end Qwen3-8B decode, RTX 4090: gain 1.03-1.18x at H=64, Compact faster from H=1 (r=0.25) / H=2 (r=0.5) | `bash scripts/run_e2e_4090.sh` step 5 = `python scripts/e2e_decode.py --out-dir results_raw/R2_rtx4090_e2e/e2e` (2026-12-17); `summary.csv` gain_masked_over_compact, `checks.json` |
| (Revised paper) 4090 projections: 1.05-2.07x (median 1.25) synthetic W 16.4/17.2 ms; 1.04-1.90x (median 1.21) eager-HF W 20.5/22.4 ms | `results_raw/R2_rtx4090_e2e/projection_{nonattn,realstep}.{csv,json}` |
