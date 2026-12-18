<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg">
    <img src="docs/assets/banner-light.svg" alt="Copy or Keep? Cost-aware KV-cache compaction across commodity GPUs. After evicting 3 of 6 tokens, Copy gathers the survivors, Mask scans all six slots, and Index reads only the survivors without a copy." width="100%">
  </picture>
</p>

NTU Parallel Programming MiniConf 2026, paper 35. After a KV-cache eviction, should a runtime **copy** the surviving tokens into dense pages, **keep** them in place behind an attention mask, or keep them in place and read them through a **token-level index**? This repository is the replay harness, the float64 oracle, the cost controller, the experiment scripts and the paper source.

## Findings

Host wall time of whole segments, same survivors and positions in every arm, `Qwen/Qwen3-8B` geometry (8 KV heads, d = 128, 36 layers), FlashInfer FA2, bfloat16.

| Question | Result |
| :--- | :--- |
| Compact vs Masked (16-token pages) | Masked wins only within H <= 2 decode steps. Compact is faster in all 28 regimes from H = 8 and 1.66-3.73x faster at H = 64 on an RTX 4090 (1.18-3.70x on an RTX 3090, 1.79-3.79x on an RTX 5070 Ti, held-out traces). |
| Keep-Indexed (page size 1, no mask, no copy) | 0.43x of Compact's time at H = 1 and 0.97x at H = 64 (median over 12 traces, RTX 4090); 0.38x and 0.96x on the RTX 5070 Ti. The copy is not needed when the backend reads token-level page tables. |
| End to end, real Qwen3-8B decode (RTX 4090) | Compact is 1.03-1.18x faster than Masked over 64 steps; 64K contexts and 32K at B = 4 do not fit next to the weights. |
| Memory budget | Compact raises the isolated peak by 24-50%. At the derived 0.194 GiB per-layer budget no cell fits only Masked (0 of 280), but at 0.150-0.185 GiB 20-38% of cells do, and the controller then picks Masked with no violation. |
| Cost controller | One decision takes 0.47 ms (median, RTX 5070 Ti host). The source model transfers to other GPUs without calibration; fitted adaptation brings no median benefit (reported as a finding). |
| Scaling | Request-sharded replay on 2x RTX 3090: 94.4% (Compact) and 98.1% (Masked) strong-scaling efficiency. |

The camera-ready paper is in [`paper/`](paper/) (`paper/main.pdf`): 10 pages of main text, with the details behind Sections 5.2-5.8 in an appendix after the references. Its numbers are generated from the frozen results by `paper/figures/make_figures.py` and indexed in [`docs/paper-data-index.md`](docs/paper-data-index.md).

## Layout

```text
src/            arm_base, attn_common (FlashInfer wrapper), layout_compact, layout_masked,
                layout_indexed, bench_runner, result_export, telemetry   (GPU runtime)
                trace_gen, trace_io, cpu_oracle, cost_controller, evaluation   (CPU side)
tests/          133 CPU tests pass; GPU suites (test_gpu_adapters, test_pilot_equivalence) need CUDA
scripts/        run_e0.sh (gates), run_sweep.sh, run_e3.sh, run_host_*.sh, analyze_h2.sh,
                e2e_decode.py + run_e2e_4090.sh (end to end), profile_nsys.sh, rebuttal_extras.py
fixtures/       pilot_tiny_v1.npz, the nine golden fixtures
docs/           architecture-spec-v1.2.md, impl-a-runtime.md, impl-b.md, runbooks, paper-data-index.md
paper/          LaTeX source (acmart, sigplan), figures, references
rebuttal/       one-page rebuttal source
```

## Quickstart

CPU only (oracle, traces, controller, statistics; no torch):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-cpu.txt
.venv/bin/pytest -q tests          # GPU suites skip without CUDA
```

GPU runtime (pinned torch 2.11.0+cu128, flashinfer 0.7.5.post1):

```bash
bash scripts/setup_env.sh && source scripts/env.sh
pytest -v tests/test_gpu_adapters.py --device cuda:0          # 9 pilot fixtures, fp16 + bf16
bash scripts/run_e0.sh --out-dir results_raw/E0               # gates P1-P4 and GPU-hour forecast
bash scripts/run_sweep.sh --exp-id E1 --splits dev,held_out,cal --out-dir results_raw/E1_rtx4090
bash scripts/analyze_h2.sh results_raw/E1_rtx4090 results_raw/E2_<gpu>
CUDA_HOME=/usr/local/cuda-12.8 bash scripts/run_e2e_4090.sh   # end-to-end Qwen3-8B, about 1 h
CUDA_VISIBLE_DEVICES=0,1 bash scripts/run_e3.sh "1 2" results_raw/E3   # request-shard scaling
bash scripts/profile_nsys.sh compact 4 32768 16                # Nsight Systems profile (E4)
bash scripts/run_rebuttal_arms.sh results_raw/R1_<gpu>_arms    # Masked no-sync and Keep-Indexed arms
```

Never run two latency sweeps on one host at once: the harness is host-bound. `results_raw/` and `traces_generated/` are gitignored; the frozen result files are shared out of band.

## Hardware and environment

| GPU | Memory | Host CPU | Driver | Used for |
| :--- | :--- | :--- | :--- | :--- |
| RTX 4090 (sm_89), local | 24 GiB | Intel Core i9-14900 | 595.91.07 | E1 reference and real-trace sweeps, E4 profiling, end-to-end Qwen3-8B run, Keep-Indexed arms |
| RTX 3090 (sm_86), rented | 24 GiB | AMD Threadripper PRO 3945WX | 595.71.05 | E2 cross-GPU target |
| 2x RTX 3090 (sm_86, NVLink), rented | 2x 24 GiB | AMD Threadripper PRO 3945WX | 595.71.05 | E3 multi-GPU scaling |
| RTX 5070 Ti (sm_120), desktop | 16 GiB | not recorded | 610.43.02 | E2 cross-GPU target, rebuttal arms, controller timing |

A rented RTX 4090 ran only the E0 correctness fixtures.

Software on every GPU host: Linux x86_64 (the RTX 4090 host: kernel 7.0, glibc 2.35), Python 3.10, CUDA toolkit 12.8, PyTorch 2.11.0+cu128, FlashInfer 0.7.5.post1, NumPy 2.2.6, SciPy 1.15.3, and transformers 5.20.2 for the end-to-end run. The versions are pinned in [`requirements-gpu.txt`](requirements-gpu.txt) and installed by `scripts/setup_env.sh`; install torch from the cu128 index, because `flashinfer-python` alone pulls a CUDA 13 torch wheel. The CPU-only parts need Python 3 and [`requirements-cpu.txt`](requirements-cpu.txt). Every run writes an `env_manifest.json` next to its results with the GPU, driver, CUDA and library versions it saw.

## Paper

```bash
cd paper && latexmk -pdf main.tex     # camera-ready; \submissiontrue in main.tex gives the anonymous version
```

The committed `main.pdf` lists names only. Student IDs and emails for the OpenReview version go in an untracked `paper/authors.local.tex` (ignored by git), which `main.tex` loads when it exists.

### Reviews and the camera-ready

| Review point | Where the camera-ready answers it |
| :--- | :--- |
| Meta-review: build the paper around the page-size-1 result; add an end-to-end run | Abstract, Introduction, Sections 5.3 and 5.4, Conclusion |
| zwvH: is Masked a fair keep? does the budget ever bind? end to end? | Section 5.3 (Masked without host sync, Keep-Indexed), 5.2 (budget sweep), 5.4, 5.8 (Compact as the safe default) |
| rg8L: controller time, host vs device, Nsight Compute | Sections 5.5 (T_ctrl), 5.3 and 5.2, 5.7 |
| wGj6: configurations missing from Fig. 2 | Table 7 in Appendix B (all 28 regimes) |
| qGZe: compacting into the evicted slots | Section 5.8 and Appendix H (memory-model estimate, not measured) |

The rebuttal source and the origin of each of its numbers are in [`rebuttal/`](rebuttal/).

## Design and status

[`docs/architecture-spec-v1.2.md`](docs/architecture-spec-v1.2.md) (contracts and statistics), [`docs/impl-a-runtime.md`](docs/impl-a-runtime.md) (GPU runtime, findings F1-F12), [`docs/impl-b.md`](docs/impl-b.md) (oracle, traces, controller), [`docs/e2-rtx3090-runbook.md`](docs/e2-rtx3090-runbook.md) and [`docs/e3-rtx3090-runbook.md`](docs/e3-rtx3090-runbook.md). Experiments E0-E4 were run on a local RTX 4090, a desktop RTX 5070 Ti and rented RTX 4090 and RTX 3090 hosts.
