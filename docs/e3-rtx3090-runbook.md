# E3 on a rented 2× RTX 3090 — Runbook and Run Record (2026-12-01)

**Scope:** E0 gates (GPU 0 smoke, re-confirming sm_86) + E3 physical multi-GPU request-shard
scaling (`P=1,2`, strong + weak, Compact & Masked) on **both** GPUs via `torchrun`/NCCL.
**Code:** `main@dad3e16` (+ a one-line `run_e3.sh` fix, see Finding F9 below), run in place in the
checked-out working tree (no `git archive` needed — the agent session already had the repo).
**Results:** not in git (`results_raw/` is gitignored). `E0_rtx3090x2/` and `E3_rtx3090x2/`
(scaling.csv, gpu_ledger.csv, env_manifest.json per run, nvidia-smi/topology/lscpu) stay on the box;
copy out before shutdown.
**Budget:** E3 billed **0.0115 GPU-hours** total across all 4 runs (cap `0.75`, spec 5.1 row P3).

## Host

| item | value |
|---|---|
| GPUs | 2× RTX 3090 24 GiB, **both visible and usable** (unlike the E2 box, which exposed GPU 0 only) |
| GPU interconnect | `NV4` — bonded 4-link NVLink between GPU0/GPU1 (`nvidia-smi topo -m`), not PCIe-only |
| CPU | AMD Ryzen Threadripper PRO 3945WX, 12 cores / 24 threads (same model as the E2 3090 box) |
| Driver / toolkit | 595.71.05 / CUDA 12.8 at `/usr/local/cuda-12.8` (not on `PATH`) |
| Python stack | Python 3.10.12, torch 2.11.0+cu128, flashinfer 0.7.5.post1 (`setup_env.sh`, `pip check` clean) |

## Finding F9: `torchrun` + `--r` is ambiguous on torch 2.11

`scripts/run_e3.sh` passed `bench_runner.py scale --mode ... --B-tot 8 --B-per-gpu 2 --L 32768 --r 0.25 ...`
directly after the script path. torch 2.11's `torchrun` argparser does **not** stop classifying
`--xxx`-shaped tokens as its own (abbreviation-matched) options once it reaches the
`training_script_args` `REMAINDER` positional — `--r` is an ambiguous prefix of `--rdzv-backend`,
`--role`, `--run-path`, `--redirects`, etc., and torchrun exits before launching anything:

```
torchrun: error: ambiguous option: --r could match --rdzv-backend, --rdzv_backend, --rdzv-endpoint, ...
```

Fix: insert a literal `--` between the training-script path and its own arguments, which argparse
treats as "stop parsing options" and strips before building `sys.argv` for the child process —
confirmed with a throwaway script that two tokens that were swallowed as torchrun's own options
without `--` print correctly as plain positional/optional args to the child with it. Applied as a
one-line change to `scripts/run_e3.sh` (`"$ROOT/src/bench_runner.py" -- scale ...`). No other script
in this repo chains `torchrun` with `bench_runner.py` flags, so this is the only call site affected.

## Steps

```bash
# already in /workspace/pp-final on the box (2x RTX 3090, confirmed via nvidia-smi)
export CUDA_HOME=/usr/local/cuda-12.8
bash scripts/setup_env.sh                      # ~4 min: torch 2.11.0+cu128, flashinfer 0.7.5.post1, pip check clean
source scripts/env.sh

# E0 gate smoke on GPU 0 (fresh container -> re-confirm sm_86 before any sweep, per F4/F7 precedent)
CUDA_VISIBLE_DEVICES=0 bash scripts/run_e0.sh --out-dir results_raw/E0_rtx3090x2

# E3: both GPUs, strong + weak, P=1,2 (after the run_e3.sh -- fix above)
CUDA_VISIBLE_DEVICES=0,1 \
  ALLOCATION_NOTE='CUDA_VISIBLE_DEVICES=0,1 (rented 2x RTX 3090, container, NCCL)' \
  bash scripts/run_e3.sh "1 2" results_raw/E3_rtx3090x2

nvidia-smi -q > results_raw/E3_rtx3090x2/nvidia-smi.txt
nvidia-smi topo -m > results_raw/E3_rtx3090x2/topology.txt
lscpu > results_raw/E3_rtx3090x2/lscpu.txt
```

## Outcome

**E0 (GPU 0):** P1/P2 151 self-check + 18/18 Impl-B fixture pass on sm_86; STREAM D2D 842.5 GB/s
(same box family as the E2 3090 rental); P3 printed PASS but NVML returned `-1` in the container
(F8, same as the earlier 3090 run) — torch incremental peak 1.26 GiB of 23.56 GiB; P4 core forecast
**2.4155 GPU-h <= 6.75**. `EXIT=0`.

**E3 (both GPUs, `B_tot=8`/strong, `B_per_gpu=2`/weak, `L=32768, r=0.25, H=16`, `layers_per_plan=36`,
10 repeats, median of paired `t_segment_host_wall_ms`, slowest rank):**

| mode | P | arm | median wall (ms) | median `t_coord_ms` |
|---|---|---|---|---|
| strong (`B_tot=8`) | 1 | compact | 211.224 | 0.246 |
| strong (`B_tot=8`) | 1 | masked | 719.625 | 0.292 |
| strong (`B_tot=8`) | 2 | compact | 111.872 | 0.177 |
| strong (`B_tot=8`) | 2 | masked | 366.866 | 0.525 |
| weak (`B_per_gpu=2`) | 1 | compact | 61.289 | 0.178 |
| weak (`B_per_gpu=2`) | 1 | masked | 193.231 | 0.182 |
| weak (`B_per_gpu=2`) | 2 | compact | 61.328 | 0.165 |
| weak (`B_per_gpu=2`) | 2 | masked | 193.299 | 0.179 |

**Strong scaling** $S_{\text{strong}}(2) = T(P{=}1)/T(P{=}2)$, $E_{\text{strong}}(2) = S_{\text{strong}}(2)/2$:
- compact: $S=1.888$, $E=94.4\%$
- masked: $S=1.962$, $E=98.1\%$

**Weak scaling** $E_{\text{weak}}(2) = T(w_0, P{=}1)/T(w_0 \cdot 2, P{=}2)$:
- compact: $E=99.9\%$
- masked: $E=100.0\%$

Coordination/collective cost (`t_coord_ms`, barrier + `all_gather`/`all_gather_object`) is 2-4 orders
of magnitude below segment wall time in every row (<0.6 ms vs 61-720 ms) — on this NVLink-connected
pair, $T_{\text{coord}}(P)$ is not a meaningful fraction of $T_{\text{seg}}(P)$, and both strong- and
weak-scaling efficiencies land close to ideal. Report honestly in the paper: this is a 2-GPU
NVLink-backed portability/scaling point (the frozen protocol's CSIE `1/2/4`x RTX 4090 topology was
unavailable; see README "Plan A"), not a 4-GPU or PCIe-only result — label accordingly (spec 5.3
labeling guardrail) and do not extrapolate to $P=4$.

Total GPU-hours billed: **0.0115** (4 runs, `wall_s` 13.29 + 4.31 + 7.46 + 4.43 s, each × its active
GPU count) — far under the `0.75` GPU-hour E3 cap.
