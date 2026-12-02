# Copy or Keep? Cost-Aware KV-Cache Compaction Across Commodity GPUs

**NTU CSIE5213 Parallel Programming — MiniConf 2026 Final Project**

## Overview

After a frozen KV-cache eviction policy selects surviving tokens, an inference runtime must choose between two numerically equivalent physical storage strategies for the next $H$ attention steps (preserving identical surviving token IDs and original logical positions, with no re-RoPE):

1. **Copy (Compact):** Physically gather surviving K/V vectors into contiguous paged slots using FlashInfer's tuple layout `(k_pool, v_pool)` (`kv_layout="NHD"`). Reduces per-step attention DRAM reads at the cost of initial copy traffic and a temporary peak-VRAM spike (`M_old + M_new + scratch`).
2. **Keep (Masked):** Retain surviving K/V vectors in original physical slots and mask evicted slots before softmax via FlashInfer `BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")` (`causal=False`, `pos_encoding_mode="NONE"`). Avoids copy traffic and peak-VRAM spikes, but does not free physical pages and scans larger cached spans per step.

We build a deterministic replay harness aligned to **`Qwen/Qwen3-8B`** (`H_q=32, H_kv=8, d=128, 36 layers`, native `bfloat16` with `float16` fallback — hybrid 1-layer replay combining controlled synthetic sweeps with real frozen post-QK-Norm/post-RoPE Qwen3-8B eviction traces and 36-layer-derived `M_budget`), an independent `float64` CPU oracle, a peak-memory-constrained cost controller with low-rank 4-configuration cross-GPU adaptation, and multi-GPU identical-RTX-4090 request-shard scaling experiments.

> **Important (Double-Blind Submission — Dec 4, 2026):** Keep this repository private until the Dec 18 camera-ready code release, and do **not** include this repository URL or any author/lab identifiers in the anonymous Dec 4 submission PDF.

## Authoritative Design Documents

- [`docs/architecture-spec-v1.2.md`](docs/architecture-spec-v1.2.md) — Master technical specification (v1.2): primary literature audit, module contracts, 4-coordinate & two-stage page-table addressing rules, FlashInfer API contract, 9 blocking pilot fixtures, cost/memory model, statistical rules, `6.75 + 1.25 = 8.00` GPU-hour budget, and multi-GPU scaling protocol.
- [`docs/proposal.md`](docs/proposal.md) — Original project proposal summary.

## Impl-A GPU Runtime (Status & Quickstart)

Implemented: `attn_common`, `layout_compact`, `layout_masked`, `bench_runner` (paired latency with `--layers-per-plan 36` + anti-L2 pool ring, isolated single-layer subprocess memory, `torchrun` scaling, STREAM, profiling), `result_export`, `scripts/capture_qwen3_traces.py`; see [`docs/impl-a-runtime.md`](docs/impl-a-runtime.md) for the design, timing boundaries, pilot findings F1–F6, and closed decisions D1–D3 (2026-11-27).

```bash
bash scripts/setup_env.sh && source scripts/env.sh       # pinned torch 2.11.0+cu128 / flashinfer 0.7.5.post1
pytest -v tests/test_gpu_adapters.py --device cuda:0     # Impl-A GPU self-check (9 pilot cases, fp16+bf16)
bash scripts/run_e0.sh --out-dir results_raw/E0          # E0 pilot: gates P1-P4 + core GPU-hour forecast
```

## Repository Layout (Target)

```text
pp-final/
├── docs/
│   ├── architecture-spec-v1.2.md   # Master architecture & experimental contract
│   └── proposal.md                 # Project proposal
├── src/
│   ├── trace_gen.py                # Deterministic trace & immutable manifest_v1 generator (Impl-B)
│   ├── trace_io.py                 # Split/SHA-256 validator & N:1 join checker (Impl-B)
│   ├── cpu_oracle.py               # Strictly independent float64 CPU reference (Impl-B)
│   ├── layout_compact.py           # Tuple (k_pool, v_pool) src/dst page-table gather (Impl-A)
│   ├── layout_masked.py            # Boolean custom_mask + optional bit-packed mask (Impl-A)
│   ├── attn_common.py              # FlashInfer FA2 paged wrapper + query-time empty guard (Impl-A)
│   ├── cost_controller.py          # Cumulative cost curves, multi-crossing brackets, low-rank cal (Impl-B)
│   ├── bench_runner.py             # Paired interleaved latency + isolated peak memory + E3 scaling (Impl-A)
│   └── result_export.py            # Versioned CSV, env_manifest.json & gpu_ledger.csv exporter
├── tests/
│   ├── test_pilot_equivalence.py   # Blocking E0 integration test (all 9 fixtures + negative fault tests)
│   └── test_controller.py          # Standard, reverse, and multi-crossing regression tests
├── fixtures/                       # Small deterministic golden fixtures (pilot_tiny_v1.npz)
├── scripts/                        # E0..E5 run scripts, nsys/ncu captures, CSV->figure plotting
└── paper/                          # Anonymous PPoPP 2026 LaTeX source (<= 10 main pages, line numbers)
```

## Parallel Kick-Off Tickets (Start Immediately)

All teammates have confirmed roles and OpenReview accounts; `Impl-A` and `Impl-B` verify real CSIE/laptop hardware access and can sign off gates directly with peer cross-checks (no single-person bottleneck):

- **ENG-1 (`Impl-A` — GPU Runtime & Scaling):** Verify CSIE RTX 4090/3090 topology (`nvidia-smi`), installed FlashInfer wheels, and Laptop RTX 5070 Ti Linux/WSL support. Implement `layout_compact`, `layout_masked` (boolean-first), `attn_common`, paired latency runner, isolated-subprocess memory runner, and `E3` `torchrun` scaling driver.
- **ENG-2 (`Impl-B` — Independent CPU Oracle, Traces & Controller):** No GPU required. Implement `cpu_oracle` (zero shared code with `Impl-A`), `trace_gen` (`max_steps=64`), `manifest_v1.json`, `fixtures/pilot_tiny_v1.npz` (all 9 fixtures incl. ragged destination page-table padding and repeated-eviction per-arm ID resolution), and `cost_controller` (all 3 crossover regression tests + rank-2 low-rank adaptation).
- **PAPER (`Paper-A` & `Paper-B` — LaTeX & Figures):** Set up anonymous PPoPP 2026 template (`<= 10` main pages, line numbers), draft Sec. 1–5 + Table 1 (`arXiv:2609.33889` included), and build automated CSV-to-figure scripts on synthetic schema-compliant CSVs.

## Plan A Execution (2026-12-01 — CSIE workstation unavailable)

See the scope amendment at the top of [`docs/architecture-spec-v1.2.md`](docs/architecture-spec-v1.2.md).

| Exp | Hardware | Command | Status |
| :--- | :--- | :--- | :--- |
| E0 | each host | `scripts/run_e0.sh` | 4090 passed (11/24, 11/28); 5070 Ti P1 18/18 + 151 GPU self-checks (12/01); 3090 passed (12/01: 151 + 18/18, P4 2.45 GPU-h); 3090x2 box passed (12/01: 151 + 18/18, P4 2.4155 GPU-h) |
| E1 + E4 + capture | Impl-A local RTX 4090 | `CUDA_HOME=... bash scripts/run_host_4090.sh` | **done 12/02** (E0 re-pass 151+18/18, P4 2.064 GPU-h; Qwen3-8B capture ok after fixing the `wikitext`→`Salesforce/wikitext` dataset id, F10 real-trace oracle mismatch at `l35` noted; E1 synthetic dev/held_out/cal + real held_out all merged, 0.75 GPU-h total; E4 `nsys` kernel-dispatch contrast captured, `ncu` blocked by container perf-counter policy, F11; `model_4090.json` frozen) |
| E2 target | desktop RTX 5070 Ti 16 GB | `bash scripts/run_sweep.sh --exp-id E2 --splits cal,held_out --out-dir results_raw/E2_rtx5070ti` | **done 12/01** (12 traces, 0.20 GPU-h, all validations pass) |
| E2 target | rented 2× RTX 3090 (GPU 0 only) | see [`docs/e2-rtx3090-runbook.md`](docs/e2-rtx3090-runbook.md) | **done 12/01** (12 traces, 0.199 GPU-h, all validations pass; small cells partly host-bound, F7) |
| E3 (P=1,2) | rented 2× RTX 3090 (both GPUs, NVLink) | see [`docs/e3-rtx3090-runbook.md`](docs/e3-rtx3090-runbook.md) | **done 12/01** (0.0115 GPU-h; strong `E(2)` 94.4%/98.1% compact/masked, weak `E(2)` ~100%; F9: `run_e3.sh` needed a `--` before the script args for torch 2.11's `torchrun`) |
| H2 analysis | CPU | `bash scripts/analyze_h2.sh results_raw/E1_rtx4090 results_raw/E2_<gpu>` (+ `BUDGET=2.0`) | **done 12/02** (both targets, tight 0.194 + loose 2.0; F12 shift-only fallback for host-bound `init_masked`). Adapted: median regret 0, 0% feasibility violations on both; worst case 0.07% (5070 Ti) / 18.8% (3090) vs 29.9% / 8.7% for unchanged-source = BW-rescaled; `N_amort` vs unchanged source ≈1.2e7 (5070 Ti) / ∞ (3090) → H2 is the **negative result**: cheap comparators match it |

Never run two latency sweeps on one host concurrently (the harness is host-bound, F4). `results_raw/` and `traces_generated/` are gitignored; ship result directories to the team out of band.

## Blocking Pilot Gate (`E0` — Target Nov 24)

Do not launch `E1–E5` sweeps until all four gates pass:
1. `pytest -v tests/test_pilot_equivalence.py --fixture fixtures/pilot_tiny_v1.npz --device cuda:0` passes all 9 fixtures (including both deliberate fault-injection tests failing as designed). **Passed 2026-11-24 on a local RTX 4090 (18/18 bf16+fp16 prefixes); golden peer sign-off completed 2026-11-27 (Architecture Lead, CPU suite pass); re-confirmed 2026-11-28 on a second non-CSIE RTX 4090 (rented Ubuntu 22.04 host, `scripts/run_e0.sh` full run — P1/P2/P3/P4 all pass, P3 headroom 91.7%, P4 core forecast 3.95 GPU-h); CSIE 4090 re-run still pending (CSIE host unavailable).**
2. Boolean `custom_mask` passes on reference RTX 4090 (pre-packed `packed_custom_mask` enabled only if it passes `unequal_batch_non_mult8_ragged_dst`).
3. Isolated subprocess peak memory (`memory_isolated.csv`) fits target VRAM with `>= 15%` headroom and logs `scratch_planes_coexist_bool`.
4. Extrapolated core (`E0–E4`) runtime forecast is **`<= 6.75` GPU-hours** (preserving the `1.25` GPU-hour `E5` reserve inside the **`8.00` GPU-hour hard cap**, billing every active GPU).

## Impl-B Oracle, Traces & Controller (Status & Quickstart)

Implemented (CPU only, zero shared code with Impl-A): `trace_io`, `cpu_oracle`, `trace_gen` (+ manifest plan and real-capture converter), `fixtures/pilot_tiny_v1.npz` (9 Gate-P1 cases × {bf16, fp16} with `o_ref`), `cost_controller` (3 mandatory regressions, low-rank adaptation with rank check), and `evaluation` (bootstrap crossover classes, regret, amortization). See [`docs/impl-b.md`](docs/impl-b.md) for the frozen step semantics, the D3 answer, fixture contents and open items.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-cpu.txt
.venv/bin/pytest -q tests                                   # CPU suites (GPU suites skip without CUDA)
python src/trace_gen.py pilot                               # regenerate fixtures/pilot_tiny_v1.npz
python src/trace_gen.py manifest --out-dir traces_generated/manifest_v1 --oracle small
```
