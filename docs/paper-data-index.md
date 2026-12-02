# Data freeze 2026-12-02: what feeds each part of paper/sections/evaluation.tex
Data: `pp-final-results-20261202.tar.gz` (the `results_raw/` tree, gitignored, shared out of band; paths below are relative to `results_raw/`). Write numbers from these CSVs only, never by hand.

## Read first: Plan A changed the hardware (2026-12-01)
The CSIE workstation (RTX 4090 ×N + RTX 3090 ×2) became unavailable, so the paper draft's hardware and setup text is out of date. What actually ran:

| Role | Hardware | Experiments |
|---|---|---|
| Source / reference GPU | Impl-A local RTX 4090 (24 GB) | E0, E1 (synthetic + real Qwen3-8B traces), E4, source cost-model fit |
| Target #1 | rented RTX 3090 (24 GB), GPU 0 of a 2-GPU box | E0, E2 |
| Target #2 | **desktop** RTX 5070 Ti **16 GB** (not the 12 GB laptop part in the spec) | E0, E2 |
| Scaling | rented 2× RTX 3090, NVLink | E3 with **P ∈ {1, 2}** on identical **3090s** (not 4090s) |

Consequences the paper must state:
1. **E3 covers P = 1, 2 only, on RTX 3090s.** This is the spec 5.3 `{1,2}` fallback. Strong E(2) is 94.4% for compact and 98.1% for masked; weak E(2) is about 100%.
2. **One memory budget on every GPU.** `M_budget = 0.194 GiB/layer` (the 24 GiB Qwen3-8B envelope) is passed explicitly everywhere. 16 GB cannot hold the 15.26 GiB bf16 weights, so this keeps every GPU solving the same decision problem.
3. **The adaptation absorbs platform differences, not only GPU differences.** Source and targets ran on different host machines, and the 1-layer harness is host-bound (F4, F7). Describe the low-rank adaptation as absorbing **platform (GPU + host CPU)** differences.
4. **H2 is reported at two budgets.** At the tight budget (0.194), 4 of the 8 held-out traces are infeasible for both arms. H2 is therefore reported at both the tight budget and a loose budget (2.0).
5. **Laptop → desktop.** Every mention of the "RTX 5070 Ti Laptop / 12 GB / WSL" target becomes the "desktop RTX 5070 Ti, 16 GB".

## Findings to cite (details in docs/impl-a-runtime.md, docs/impl-b.md)
- **F1:** `packed_custom_mask` is broken in flashinfer 0.7.5.post1, so only the boolean mask is used.
- **F4 / F7:** the 1-layer replay is host-bound. On rented hosts, small cells measure the host CPU, not the GPU.
- **F10:** in one real-trace cell (l35/8k/r25/snapkv), the masked arm fails the strict bf16 oracle gate. The compact arm passes, and cross-path agreement holds.
- **F11:** there is no `ncu` data (container perf-counter policy), so Table 3 uses nsys kernel summaries only.
- **F12:** on the 4090, `init_masked` costs a constant ~1 ms, so it has no feature dependence and the 2-parameter adaptation is rank 1. For that one component, scale is pinned to 1 and only the shift is fitted.
- **H2 is a negative result.** The adapted controller has median regret 0 and 0% feasibility violations. The unchanged 4090 model and the BW-rescaled model match it at no calibration cost: worst case on the 3090 is 8.7% for them vs 18.8% adapted, and N_amort is ∞ on the 3090.

## Which file feeds which figure

| Paper item | Files |
|---|---|
| Table 2 (hardware/env) | `*/*/env_manifest.json`, `*/check_env.json`, `E3_rtx3090x2/{nvidia-smi,topology,lscpu}.txt`, `E2_rtx3090/{nvidia-smi,topology,lscpu}.txt`, `lscpu_rtx4090.txt`, STREAM: `*/*/stream.json` |
| Setup: GPU-hours | `*/gpu_ledger.csv`, `*/*/gpu_ledger.csv` |
| E0 correctness | `E0_rtx4090/`, `E0_rtx4090_rented_20261128/`, `E0_rtx3090/`, `E0_rtx3090x2/`, 5070 Ti: `E2_rtx5070ti/run_e2.log`; `*/e0_forecast.txt` |
| Fig 2: H1 crossover (E1) | `E1_rtx4090/crossover_dev.csv`, `E1_rtx4090/{dev,cal,held_out}/results.csv`; real traces: `E1_rtx4090_real/held_out/results.csv` (F10: masked arm fails oracle at l35/8k/r25/snapkv) |
| Fig 3: cost breakdown + peak memory | `E1_rtx4090/*/results.csv`, `*/memory_isolated.csv`; source model: `E1_rtx4090/model_4090.json` |
| Fig 4: H2 regret (E2) | `E2_{rtx3090,rtx5070ti}/eval_budget{0.194,2.0}/{regret_summary,amortization,decisions}.csv`, `E2_*/model_adapted.json` (F12 shift-only `init_masked`) |
| Fig 5: scaling (E3) | `E3_rtx3090x2/scaling.csv` (P=1,2, 2x RTX 3090 NVLink) |
| Table 3: profiling (E4) | `E4/nsys_*_cuda_gpu_kern_sum.csv`; `ncu_*.csv` contain only the permission error (F11, ERR_NVGPUCTRPERM) |

Findings F1–F12: `docs/impl-a-runtime.md`, `docs/impl-b.md`. Scope changes (Plan A: no CSIE box, desktop 5070 Ti 16 GB, E3 on 3090s): see the top of `docs/architecture-spec-v1.2.md`.
