# E2 on rented 2× RTX 3090 — Runbook and Run Record (2026-12-01)

**Scope:** E0 (3090 gates) + E2 (3090 target, `cal` + `held_out`) on **GPU 0 only**. E3 was not run.
**Code:** `main@18af4b7`, shipped as `git archive` (no code changes on the box).
**Results:** not in git (`results_raw/` is gitignored). `E0_rtx3090/`, `E2_rtx3090/` and the logs
(119 files, 5.4 MB, md5-verified against the box before shutdown) are held by LFA-2 (Impl-B); ask for a copy.
**Blinding:** `held_out` latencies have not been analysed; wait until `model_4090.json` is frozen.

## Host

| item | value |
|---|---|
| GPUs | 2× RTX 3090 24 GB (container; NVML per-process usage unavailable, F8) |
| CPU | AMD Ryzen Threadripper PRO 3945WX, 12 cores / 24 threads |
| Driver / toolkit | 595.71.05 / CUDA 12.8 at `/usr/local/cuda-12.8` (not on `PATH`) |
| Python stack | Python 3.10.12, torch 2.11.0+cu128, flashinfer 0.7.5.post1 (`setup_env.sh`, `pip check` clean) |
| Extras installed | none (tmux and python3-venv present) |

## Steps

Placeholders: `BOX_HOST=<user>@<host>`, `BOX="ssh -p <port> $BOX_HOST"`, `RES=<local results dir>`.

```bash
# 0. local, before boot
git archive --format=tar.gz -o /tmp/ppf.tgz main

# 1. inspect the box
$BOX 'nvidia-smi; lscpu | grep -E "Model name|^CPU\(s\)"; ls /usr/local | grep cuda; df -h /root'

# 2-3. upload and build the env (~5 min)
scp -P <port> /tmp/ppf.tgz $BOX_HOST:/root/
$BOX 'mkdir -p /root/pp-final && cd /root/pp-final && tar xzf ~/ppf.tgz'
$BOX 'cd /root/pp-final && tmux new -d -s setup "export CUDA_HOME=/usr/local/cuda-12.8; bash scripts/setup_env.sh > setup.log 2>&1"'

# 4. traces (CPU, ~1.5 min; finished before E0 reached the latency corners)
$BOX 'cd /root/pp-final && tmux new -d -s tg "export CUDA_HOME=/usr/local/cuda-12.8; source scripts/env.sh; \
  python src/trace_gen.py manifest --out-dir traces_generated/manifest_v1 --oracle small --splits cal,held_out > trace_gen.log 2>&1"'

# 5. E0 (~10 min)
$BOX 'cd /root/pp-final && tmux new -d -s e0 "export CUDA_HOME=/usr/local/cuda-12.8; \
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_e0.sh --out-dir results_raw/E0_rtx3090 > e0.log 2>&1"'

# 6. E2 (~18 min; only after E0 finished, F4)
$BOX 'cd /root/pp-final && tmux new -d -s e2 "export CUDA_HOME=/usr/local/cuda-12.8; \
  CUDA_VISIBLE_DEVICES=0 bash scripts/run_sweep.sh --exp-id E2 --splits cal,held_out \
  --manifest traces_generated/manifest_v1 --out-dir results_raw/E2_rtx3090 > e2.log 2>&1"'

# 7. host info, download, verify
$BOX 'cd /root/pp-final; lscpu > results_raw/E2_rtx3090/lscpu.txt; cp results_raw/E2_rtx3090/lscpu.txt results_raw/E0_rtx3090/; \
  nvidia-smi -q > results_raw/E2_rtx3090/nvidia-smi.txt; nvidia-smi topo -m > results_raw/E2_rtx3090/topology.txt'
scp -P <port> -r $BOX_HOST:/root/pp-final/results_raw/{E0_rtx3090,E2_rtx3090} $RES/
scp -P <port> $BOX_HOST:/root/pp-final/{e0,e2,trace_gen,setup}.log $RES/
# compare md5sum of every file in results_raw/ on the box with the local copy, then shut down
```

For E3 on a similar box, repeat steps 0–3, then run
`CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e3.sh "1 2" results_raw/E3_rtx3090` with nothing else running.

## Decision point after E0 (F7)

Check `B1/8k compact@H64` in `e0.log`: ~60 ms (5070 Ti) means fine, ~400 ms (rented 4090) means
host-bound. This box gave **149 ms** (`t_append` 50 ms vs 14 ms on the 5070 Ti); B4/64k was 777 ms,
GPU-bound. We continued: a new box would cost a rebuild and might not have a faster CPU, and Plan A
already reports H2 as platform (GPU + host) transfer. Record the CPU model with the results.

## Outcome

| item | result |
|---|---|
| E0 P1/P2 | 151 self-check + 18/18 fixture (bf16 + fp16), first pass on sm_86 |
| E0 STREAM | 842 GB/s D2D |
| E0 P3 | printed PASS, but NVML = -1 (F8); torch incremental peak 1.26 GiB of 23.56 GiB |
| E0 P4 | core forecast 2.45 GPU-h <= 6.75 |
| E2 | 12 traces (4 cal + 8 held_out), 0.199 GPU-h; no NaN/Inf 12/12, cross-path OK 12/12, oracle OK 4/4 (8k traces with oracle) |
| E2 merge | cal 630 latency / 56 memory rows (56 joined); held_out 1120 / 112 (112 joined) |
| C_cal | 411.5 s (sum of `cal/gpu_ledger.csv` `wall_s`) |
| Timeline | login 15:15 UTC, env ready ~15:22, E0 15:22–15:33, E2 15:33–15:51 |
