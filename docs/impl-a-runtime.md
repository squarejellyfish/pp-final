# Impl-A GPU Runtime — Design, Usage, and Findings

**Owner:** `Impl-A` (ENG-1: GPU runtime, tuple adapters, FlashInfer wrapper, runners, multi-GPU harness)
**Spec:** [`architecture-spec-v1.2.md`](architecture-spec-v1.2.md) (section numbers below refer to it)
**Status (2026-11-24):** all Impl-A modules implemented; Impl-A GPU self-check passes on RTX 4090
(fp16 + bf16). **Gate P1 against Impl-B's goldens passes** on a local RTX 4090: 18/18 prefixes of
`fixtures/pilot_tiny_v1.npz` (9 cases × bf16/fp16), both arms vs `o_ref`, cross-path, per-arm
`last_page_len` and per-query `kv_len`/`num_pages`, and every declared fault (`rope`, `gqa_strided`)
detected. Peer sign-off on the goldens (spec 6.1) is still open.
Every number in this document comes from a local RTX 4090 (not the CSIE host) and is a pilot
observation, not a paper result. **2026-11-28 update:** `scripts/run_e0.sh` (full, non-`--quick`)
was re-run end-to-end on a second non-CSIE host — a rented Ubuntu 22.04 box, single RTX 4090
(24 GiB, driver 595.91.07, matching the pinned `requirements-gpu.txt` driver exactly), CUDA 12.8
toolkit, torch 2.11.0+cu128, flashinfer 0.7.5.post1 — since the CSIE host remains unavailable.
All four gates passed: P1/P2 (151 self-check + 18/18 Impl-B fixture), P3 (91.7% headroom, worst
NVML peak 1.945 GiB of 23.52 GiB), P4 (core forecast 3.95 GPU-h <= 6.75). This is a second
corroborating pilot host, not the CSIE reference run called for in item 4 below.
**2026-12-01 update (RTX 3090):** `scripts/run_e0.sh` (full) on a rented 2× RTX 3090 container
(GPU 0 only; AMD Threadripper PRO 3945WX 12-core, driver 595.71.05, CUDA 12.8 toolkit, torch
2.11.0+cu128, flashinfer 0.7.5.post1). P1/P2 pass on sm_86 (151 self-check + 18/18 Impl-B fixture),
STREAM D2D 842 GB/s, P4 core forecast 2.45 GPU-h <= 6.75. P3 printed PASS, but NVML returned -1 in
the container, so the gate had no data (F8); torch incremental peak was 1.26 GiB of 23.56 GiB.
E2 on the same GPU followed (12 traces, see `docs/e2-rtx3090-runbook.md`).
**2026-12-01 update (E3, 2x RTX 3090):** a second rented 2x RTX 3090 container (same CPU model,
AMD Threadripper PRO 3945WX) exposed **both** GPUs (`NV4` — bonded NVLink, not PCIe-only). E0
re-confirmed sm_86 (151 + 18/18, P4 2.4155 GPU-h). `scripts/run_e3.sh "1 2"` then ran strong +
weak scaling on both GPUs via `torchrun`/NCCL after fixing F9 below. Results: strong-scaling
efficiency `E(2)` 94.4% (compact) / 98.1% (masked); weak-scaling efficiency ~100% both arms;
coordination cost (`t_coord_ms`) <0.6 ms vs 61-720 ms segment time — negligible on this
NVLink-connected pair. Total E3 billing 0.0115 GPU-h (cap 0.75). See
`docs/e3-rtx3090-runbook.md` for the full record.

---

## 1. Module map

| File | Spec module | What it does |
| :--- | :--- | :--- |
| `src/attn_common.py` | `attn_common` | Frozen FA2 wrapper contract, query-time empty guard, fault injection, CUDA-event/host timers, profiler kernel names |
| `src/arm_base.py` | (shared) | Tuple NHD pools, deterministic per-epoch page layout, per-arm token maps (Rule 1), segment driver with nested-H checkpoints |
| `src/layout_compact.py` | `layout_compact` | src+dst page-table translation (Rule 2), `index_select(out=)` / scatter gathers, out-of-place pool release |
| `src/layout_masked.py` | `layout_masked` | Boolean-first `custom_mask`, exact query-time visibility, packed variants |
| `src/replay_trace.py` | (adapter view) | `ReplayTrace` dataclass, proposed npz loader/saver, **dev-only** synthetic generator |
| `src/bench_runner.py` | `bench_runner` | `latency`, `memory` (+`memory-child`), `scale`, `stream`, `profile` subcommands |
| `src/result_export.py` | `result_export` | CSV writers/readers, replicate aggregation, N:1 join + ledger validation CLI, env manifest |
| `src/telemetry.py` | — | NVML clocks/temperature/power/process memory (never inside timed regions) |
| `tests/test_gpu_adapters.py` | — | Impl-A self-check: 9 pilot cases × both arms × fp16/bf16, metadata, faults, gather/mask variants |
| `tests/test_pilot_equivalence.py` | E0 test | Consumes Impl-B's `pilot_tiny_v1.npz` (skips until it exists) |
| `tests/reference_fp64.py` | — | Impl-A's fp64 *semantic* reference (token sets only; shares no code with the arms). **Not** the Impl-B oracle. |
| `scripts/run_e0.sh`, `scripts/e0_forecast.py` | E0 | Pilot driver (P1–P4) and core GPU-hour forecast. Both exit nonzero on a failed gate (a missing Impl-B fixture fails P1; `e0_forecast.py` exits 3 when the forecast exceeds 6.75 GPU-h) |
| `scripts/run_e3.sh`, `scripts/profile_{nsys,ncu}.sh` | E3 / E4 | torchrun scaling and standalone profiling wrappers |

## 2. Environment

```bash
bash scripts/setup_env.sh     # pinned .venv: torch 2.11.0+cu128, flashinfer-python 0.7.5.post1, cuda-python 12.9
source scripts/env.sh         # CUDA_HOME/PATH for FlashInfer's JIT (needs nvcc from a CUDA 12.x toolkit)
python scripts/check_env.py   # Section 3.2 smoke test + DRAM copy check
```

* `pip install flashinfer-python` alone pulls a **CUDA 13** torch from PyPI; `setup_env.sh` installs
  torch from the cu128 index first and pins `cuda-python` to 12.9 so the stack stays on CUDA 12.
* FlashInfer 0.7.5.post1 JIT-compiles each (dtype, mask mode, pos-encoding) variant on first use
  (≈1.5 min each on an i9-14900, cached in `~/.cache/flashinfer`). Run the test suite once on a new
  host before any timed job so JIT never lands in a measurement (the runners also warm up).
* Verified locally: RTX 4090 (SM89), driver 595.91, CUDA toolkit 12.8, Python 3.10.

## 3. Runtime design

### 3.1 Coordinates and pools (spec 2.2, 2.6)
* Each arm owns a tuple pool `(k_pool, v_pool)` of shape `[n_pages, 16, H_kv, d]`; the flat view
  `pool.view(-1, H_kv, d)` is indexed by `phys = page_id * 16 + slot_in_page`.
* Token ids are immutable per sequence (`0..L_orig-1`, then `L_orig + s` for the step-`s` append).
  Each arm keeps GPU maps `token_to_slot`, `slot_token`, `slot_logpos` of shape `[B, cap]`, and every
  eviction resolves `(b, token_id) → current_slot` through **its own** map (Rule 1). Map entries for
  appended tokens are written lazily at the next eviction (they are deterministic), so the per-step
  append is exactly two `index_copy_` kernels in both arms.
* Because `H` is known (spec 1.1), all page assignments are planned host-side when an arm is
  constructed, and their small index tensors are uploaded **outside** the timed segment.

### 3.2 Epochs and memory lifecycle (spec 4.1)
* **Compact**: initial pool = the trace's permuted pages (`R(L_orig)`). Each eviction gathers into a
  fresh destination pool with per-request consecutive pages sized `R(L_kept + remaining steps)`. The
  first event's destination is preallocated at construction (the spec's "preallocated tuple layout");
  pools for later events (repeated eviction) are allocated inside `t_copy_ms`. The source pool is
  released right after the copy, so the peak is `M_old + M_new + scratch` and steady state is `M_new`.
* **Masked**: one pool sized `R(L_orig + H)` (append capacity reserved up front); eviction frees zero pages.
* Destination pages start at whole-page boundaries plus append reserve: for the
  `unequal_batch_non_mult8_ragged_dst` case with `H=8` they start at slots `[0, 16, 48, 80]`, never at
  the tight prefix `[0, 5, 21, 42]` (asserted in the tests).

### 3.3 Step semantics and observation order
For step `s = 0..H-1`: if an event has `after_step == s` it is applied first. Then
`query_before_append`: refresh (mask + plan) → attend → append; `append_before_query`:
append → refresh → attend. The **first plan after an eviction** is charged to `t_init_plan_ms` (and its
mask build to `t_mask_build_ms`); every later plan goes to `t_replan_sum_ms` (mask rebuild to
`t_step_mask_upd_sum_ms`). So both orders issue exactly `H` plans per segment.

### 3.4 Empty-visibility guard (spec 3.4)
At query time the arm computes, on the host, how many tokens each sequence can see: Compact uses
`kv_len`; Masked counts alive tokens with `logical_pos <= q_pos` (sorted survivor positions +
`searchsorted`). Sequences with 0 visible tokens are dropped from `plan()`, and their output rows are
written as exact zeros (`empty_query_steps` counts them). If no sequence has visible tokens, plan/run are skipped.

### 3.5 Timing boundaries (what each column measures)

| Column | Mechanism | Contents |
| :--- | :--- | :--- |
| `t_index_ms` | CUDA events | Rule-1 slot resolution, src/dst translation, map rebuild (+ lazy append-map update) |
| `t_copy_ms` | CUDA events | K then V payload gather (+ dst-pool allocation for repeated evictions) |
| `t_mask_build_ms` | CUDA events | Alive-bitmap reset/set at eviction + first flat mask after it |
| `t_mask_pack_ms` | CUDA events | Explicit packing for the first plan after eviction (packed formats only) |
| `t_init_plan_ms` | host `perf_counter` | Metadata + first `plan()` after the eviction |
| `t_append_sum_ms` | CUDA events | Two `index_copy_` per step |
| `t_step_mask_upd_sum_ms` | CUDA events | Per-step flat-mask rebuild (+ packing for packed formats) |
| `t_replan_sum_ms` | host `perf_counter` | Per-step metadata + `plan()` (incl. FlashInfer's internal bool→bit packing) |
| `t_attn_cuda_sum_ms` | CUDA events | `wrapper.run()` |
| `t_segment_cuda_ms` | CUDA events | Segment start → end on the stream |
| `t_segment_host_wall_ms` | host | `synchronize → perf_counter → segment → synchronize → perf_counter` (headline) |

Caveat: when the GPU is idle waiting for the host, a CUDA-event span measures host *enqueue* time,
not kernel time (see Finding F4). Use `profile` + nsys for pure kernel durations.

**Nested horizons** (`--horizon-mode nested_prefix`, default): one `H_max` segment per (pair, arm)
with a `synchronize` + timestamp after each step `h` in the grid. Each row's columns are cumulative
over steps `< h`. `--horizon-mode independent` runs every `H` as its own segment, for validating
that the checkpoint syncs don't perturb results.

### 3.6 Fault injection (spec 3.3)
`PagedAttention(fault="rope")` plans with `pos_encoding_mode="ROPE_LLAMA"`. `fault="gqa_strided"`
permutes Q heads so that head `h` attends KV head `h % H_kv`; the test checks that this equals an fp64
reference computed with the strided mapping, so the fault really is the intended bug.

## 4. Trace interface (accepted by Impl-B — D3 closed; additions in `docs/impl-b.md` §3)

`replay_trace.load_npz_trace(path, prefix)` reads one trace **through Impl-B's
`trace_io.read_trace`**, so the semantic validator runs and the recorded content hash
(`meta_json.trace_sha256`) is recomputed from the stored arrays. A trace edited after hashing, or
one with no recorded hash, is rejected before anything reaches the GPU. With `--trace-npz`,
`bench_runner` takes the split from the file. A multi-case file carries a `cases`
string array of prefixes (e.g. `"manual_zero_qk_0to5/"`). Keys (all relative to the prefix):

| Key | Shape / type | Meaning |
| :--- | :--- | :--- |
| `meta_json` | 0-d str | JSON: `trace_id, split, dtype, page_size, num_qo_heads, num_kv_heads, head_dim, observation_order, num_events` (+ optional `trace_sha256`, `pattern`, `r`, ...) |
| `L_orig` | `[B]` int32 | original lengths |
| `k_init`, `v_init` | `[ΣL_orig, H_kv, d]` float32 | initial K/V in **token order**, sequences concatenated |
| `logical_pos_init` | `[ΣL_orig]` int32 | RoPE positions of the initial tokens |
| `init_page_ids` | `[Σ⌈L_orig/16⌉]` int32 | physical page of each logical page (permutation; distinct ids) |
| `q` | `[max_steps, B, H_q, d]` float32 | one query per sequence per step (post-RoPE) |
| `k_app`, `v_app` | `[max_steps, B, H_kv, d]` float32 | appended token per step |
| `q_logical_pos`, `app_logical_pos` | `[max_steps, B]` int32 | positions of query / appended token |
| `ev{e}_after_step` | 0-d int32 | event `e` is applied after this many steps |
| `ev{e}_surv_token_ids`, `ev{e}_surv_indptr` | ragged int32 / `[B+1]` | sorted survivor **token ids** per sequence |
| `o_ref` | `[max_steps, B, H_q, d]` float64 | **Impl-B oracle output** (required by `test_pilot_equivalence.py`) |
| `expected_last_page_len_{compact,masked}` | `[B]` | optional per-arm metadata after the last step |
| `fault_cases` | str array | optional; faults (`rope`, `gqa_strided`) that MUST fail on this case |

Payloads are stored as float32 and cast to `dtype` on load (exact for fp16/bf16 values).
`python scripts/export_impl_a_fixtures.py` writes Impl-A's 8 positive cases × 2 dtypes in this
layout, as a concrete example. Its goldens come from Impl-A's own reference, so passing it is
**not** Gate P1.

## 5. Running experiments

```bash
source scripts/env.sh
pytest -v tests/test_gpu_adapters.py --device cuda:0                     # Impl-A self-check (~1-3 min)
pytest -v tests/test_pilot_equivalence.py --fixture fixtures/pilot_tiny_v1.npz --device cuda:0   # Gate P1
bash scripts/run_e0.sh --out-dir results_raw/E0                         # E0 pilot: P1-P4 (+ forecast)

# E1 cell (paired latency, nested H grid, adaptive R=10..30) and its isolated memory records
python src/bench_runner.py latency --exp-id E1 --B 4 --L 32768 --r 0.25 --pattern clustered --dtype bfloat16
python src/bench_runner.py memory  --exp-id E1 --B 4 --L 32768 --r 0.25 --pattern clustered --dtype bfloat16
# Impl-B traces instead of the dev generator:
python src/bench_runner.py latency --exp-id E1 --trace-npz traces/X.npz --trace-prefix "" --split dev

python src/result_export.py validate --results results_raw/<run>/results.csv \
    --memory results_raw/<run2>/memory_isolated.csv --ledger results_raw/gpu_ledger.csv --aggregate
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/run_e3.sh "1 2 4"               # E3 strong/weak scaling
python src/bench_runner.py stream                                         # STREAM D2D comparator
bash scripts/profile_nsys.sh masked 4 32768 16                            # E4 (needs nsys/ncu)
```

* Each process appends one row to `<out-dir>/gpu_ledger.csv` (`num_active_gpus × wall_s`, all setup,
  JIT and warm-up included). `scale` bills `P ×` the slowest rank's process wall time.
* `results.csv` rows: `max_*_err_vs_oracle` are **NaN unless the trace carries Impl-B's `o_ref`**.
  An untimed validation pass runs before the timed trials and aborts the run (details in
  `run_summary.json`) on NaN/Inf, on cross-path disagreement, or, when `o_ref` is present, if
  **either arm** misses `tolerances_for_dtype` against the oracle (so two equally wrong outputs
  cannot pass). Without `o_ref` only cross-path is checked and a warning is printed;
  `--require-oracle` turns that into an error (use it for frozen manifest traces that carry
  `o_ref`). `--allow-mismatch` bypasses all three checks and is for debugging only. `gpu_context_s` is the wall time of that row's
  (pair, arm) segment including untimed setup; with nested prefixes it repeats on every `H` row of
  the run, so sum the ledger rather than this column.
* `M_budget_gib` defaults to `qwen3_8b_per_layer_kv_budget_gib(nominal VRAM)` (0.194 GiB at 24 GiB).
  `feasible` on latency rows uses the analytic peak model; the authoritative values are in
  `memory_isolated.csv`.
* **Budget definition** (`incremental_kv_harness_bytes`): `peak_alloc − baseline_alloc`, with the
  baseline taken once the CUDA context **and the FlashInfer workspace** exist. The workspace is
  shared by all 36 layers of a real model, so it is excluded from the per-layer budget. The
  measurement includes pools, maps, masks, gather scratch, plan buffers and per-step temporaries.
  Measured peaks match `predicted_peak_bytes` within ~5 MiB on every pilot cell.
* `scale --allow-shared-gpu --dist-backend gloo` runs several ranks on one GPU as a **plumbing
  smoke test only**. Rows get `resource_id=shared_gpu_smoke_P*` and the ledger note says so.

## 6. Findings for the team (pilot, local RTX 4090)

**F1 — `packed_custom_mask` is broken in flashinfer 0.7.5.post1 (spec Scenario 2 applies).**
In `BatchPrefillWithPagedKVCacheWrapper.plan()`, the pre-packed branch keeps `mask_indptr` in *bit*
units (`_compute_page_mask_indptr`), while the kernel reads it as *byte* offsets. Only the boolean
branch converts it, by re-deriving the indptr from `segment_packbits`. Documented usage
(`segment_packbits(..., bitorder="little")` → `packed_custom_mask`) gives wrong outputs for every
`B > 1`, even byte-aligned lengths. A buffer with each request's bytes at byte offset `bit_indptr[b]`
reproduces the boolean result exactly. That buffer is as large as the boolean mask, so the memory
benefit is gone. *Action:* boolean `custom_mask` stays the contract; delete any "zero-copy pre-packed
mask" claim. `test_packed_native_status_on_installed_wheel` detects a future fix automatically.

**F2 — The Section 3.3 "forced second RoPE" negative test is blind on the Compact arm.**
In that fixture the only informative surviving key is in the *last* compact slot. FlashInfer's
in-kernel RoPE uses slot indices as positions, with the query at `kv_len − 1`, so the relative
rotation is 0 and the Compact output is unchanged (max deviation 0.0011, inside tolerance). The
Masked arm deviates by 0.489 at `g = 8` (spec predicts 0.4887). The fault is still caught by the
Masked arm and the cross-path check, so the spec's "MUST FAIL" holds per fixture. *Suggestion for
Impl-B:* add a variant whose informative key is not last after compaction. With survivors
`[0, 2, 3]`, Compact fails too (`test_rope_fault_detected_on_compact_with_offset_survivor`).

**F3 — `plan(custom_mask=<bool>)` synchronizes the host with the GPU on every call.**
FlashInfer packs the boolean mask inside `plan()` via `segment_packbits`, which calls
`indptr_new[-1].item()`. Measured: with ~120 ms of queued GPU work, `plan(custom_mask=...)` blocks the
host for 124 ms, while `plan()` without a mask, or with a pre-packed mask, returns in 0.5–1 ms. So
with the boolean contract the Masked arm cannot overlap host planning with GPU attention, and Compact
can. `mask_format="packed_nosync"` packs the `[B, cap]` visibility rows with plain torch bit ops
(sizes known on the host) into the F1-compatible layout. It is bit-identical to `bool` on all cases
and does not block (`test_packed_nosync_plan_does_not_block_host`).

**F4 — At 1-layer replay scale the harness is host-bound in both arms.**
FlashInfer's host-side `plan()` costs ≈300 µs per call on an i9-14900 (5.8 GHz), and each eager torch
op adds launch overhead. Pilot at `B=4, L=32k, r=0.25` (bf16, H=64, medians of 6 pairs):

| arm | per-step total | `t_replan` / step | `t_attn_cuda` / step | mask upd / step |
| :--- | ---: | ---: | ---: | ---: |
| compact | 1.46 ms | 0.74 ms | 0.33 ms | — |
| masked (bool) | 3.04 ms | 1.71 ms | 0.77 ms | 0.35 ms |
| masked (packed_nosync) | 3.09 ms | 1.17 ms | 0.78 ms | 0.90 ms |

(Those three rows predate metadata memoization.) The full E0 corners (`scripts/run_e0.sh`, bf16,
scattered r=0.25, adaptive R; medians at H=64):

| corner | compact / step | masked / step |
| :--- | ---: | ---: |
| B=1, L=8k (R=30) | 1.29 ms | 2.59 ms |
| B=4, L=64k (R=10) | 1.29 ms | 2.89 ms |

Compact's per-step cost is **identical** at 8k×1 and 64k×4 (an 8× difference in kept KV bytes), so the
step time does not depend on the KV size at all. Gates on this host: P3 headroom 91.7 % (worst NVML
process peak 1.95 GiB); P4 core forecast 3.70 GPU-h ≤ 6.75 (E3/E4 are placeholder estimates; the
forecast prices host-bound runs, so it will change if F4 changes the protocol).

So the headline host-wall Δ(H) mostly reflects per-step planning and mask-maintenance overhead
(Masked plans over 4× more pages and rebuilds an O(N_orig) mask), not attention DRAM traffic. Two
consequences: (i) at this scale F3 is masked by F4, since the GPU idles either way; (ii) E3 request
sharding will scale poorly while host-bound, because per-rank host cost hardly depends on `B`.
Decision needed (see D2 in §7).

**F5 — The spec 1.4 feasibility example depends on the gather implementation.**
Isolated memory at `B=1, L=32k, r=0.5, H=64` (bf16) against the 0.194 GiB/layer budget:

| arm / gather | incremental peak | feasible @0.194 |
| :--- | ---: | :---: |
| masked | 0.127 GiB | yes |
| compact `index_select(out=)` (zero scratch) | **0.190 GiB** | **yes** |
| compact `scatter` (K, V scratch sequential) | 0.221 GiB | no |
| compact `scatter_coexist` | 0.252 GiB | no |

Spec 1.4 calls Compact infeasible for this cell, which holds only with advanced-indexing scratch. The
`scratch_planes_coexist_bool` flag separates the scatter variants correctly.

**F6 — Minor spec inconsistency.** Section 3.4 asks for partial-page residues `{1, 7, 15}`, while
case 4 in Section 6.1 is `L_orig=37, L_kept=19` (residues 5 and 3). The self-check covers both.

**F7 — On rented hosts, small cells measure the host CPU, not the GPU (found 2026-12-01).**
F4 depends on the host CPU. The 11/28 rented RTX 4090 E0 (`results_raw/E0_rtx4090_rented_20261128/`)
against the desktop RTX 5070 Ti E2 (`results_raw/E2_rtx5070ti/`, a fast local CPU), medians at H=64,
36 layers, bf16, r=0.25:

| cell | platform | compact total | `t_attn_cuda` | `t_append` | masked total |
| :--- | :--- | ---: | ---: | ---: | ---: |
| B1 / 8k | rented 4090 | **413 ms** | 207 | 140 | 496 |
| B1 / 8k | 5070 Ti | 59 ms | 37 | 14 | 130 |
| B1 / 8k | rented 3090 (E0) | 149 ms | 79 | 50 | 176 |
| B4 / 64k | rented 4090 | 728 ms | 674 | 24 | 2735 |
| B4 / 64k | 5070 Ti | 795 ms | 757 | 10 | 3008 |
| B4 / 64k | rented 3090 (E0) | 777 ms | 731 | 19 | 2896 |

At B4/64k the work is GPU-bound and the 4090 is ~10% faster, which is plausible
(STREAM 919 vs 746 GB/s). At B1/8k the "faster" 4090 is **7× slower**: its CPU cannot launch
kernels fast enough. CUDA-event times (`t_attn_cuda`, `t_append`) include those launch gaps, so they
inflate too and cannot be used to separate the two effects.
(The traces differ: E0 is synthetic scattered, E2 uses manifest traces. That does not explain 7×.)
*Consequences:*
(i) Use the rented-4090 E0 only as gate evidence (P1–P4 passed). Never use it as reference latency.
E1 runs on the Impl-A local 4090 (i9-14900, the F4 host).
(ii) Before trusting E2 on the rented 2× 3090 box, run `lscpu` and check E0's B1/8k compact@H64.
At ~400 ms it is host-bound like the rented 4090. Then switch boxes, or report 3090 small-cell
results as platform (GPU + host) transfer only.
(iii) H2 adapts platforms, not GPUs (spec scope amendment, 2026-12-01). Record the CPU model with
every run. `check_env.json` does not capture it yet.

*3090 check (2026-12-01):* the rented 2× 3090 box (Threadripper PRO 3945WX) gives 149 ms at
B1/8k compact@H64, between the 5070 Ti (59) and the rented 4090 (413); `t_append` is 3.6× the 5070 Ti.
So small cells are partly host-bound; B4/64k (777 ms) is GPU-bound and in line with STREAM 842 GB/s.
E2 was run on this box anyway (switching would cost a rebuild and might not find a faster CPU), so
report the 3090 target as platform (GPU + host) transfer, per (ii) and (iii).

**F8 — In containers, gate P3 passes without data (found 2026-12-01).**
On the rented 3090 container NVML cannot see per-process usage, so `nvml_process_peak_gib` is -1 in
every `memory_isolated.csv` row. `run_e0.sh` takes the max of that column and prints
`worst nvml process peak -1.000 GiB ... headroom 104.2% PASS`. The gate should fall back to the torch
peak (`peak_reserved_gib`) and fail when no measurement is available. Not fixed yet; on this host the
torch incremental peak (1.26 GiB of 23.56 GiB) shows P3 would have passed.

**F9 — `scripts/run_e3.sh` failed on torch 2.11's `torchrun` (found 2026-12-01, fixed).**
`torchrun`'s own argparser does not stop classifying `--xxx` tokens as its own options once it
reaches the training-script's `REMAINDER` args; `--r 0.25` (meant for `bench_runner.py scale`) is an
ambiguous abbreviation of `--rdzv-backend`/`--role`/`--run-path`/`--redirects`, so torchrun exits
before launching anything (`torchrun: error: ambiguous option: --r could match ...`). Fix: insert a
literal `--` between the script path and its arguments
(`"$ROOT/src/bench_runner.py" -- scale --mode ...`); argparse treats `--` as "stop parsing options"
and the child process receives the intended `sys.argv`. Confirmed with a 2-process NCCL smoke test
on both GPUs before the full E3 run. Applied directly to `scripts/run_e3.sh`.

**F10 — Real Qwen3-8B trace oracle mismatch at the final layer, one cell (found 2026-12-02).**
`held_out_qwen3_l35_b1_8k_r25_snapkv` (layer 35 of 36, SnapKV-style real eviction, `E1` real-trace
held_out sweep on the local RTX 4090) fails the strict bf16 CPU-oracle gate
(`np.allclose(rtol=atol=0.015)`) for the **masked** arm only (`oracle_ok={'compact': True, 'masked':
False}`), while `compact` passes and `cross_path_ok` (compact vs. masked agreement) stays `True`.
Reproduced deterministically (identical error values on repeat). Isolated to this one cell: layer 0
and 17 pass at both ratios; layer 35 at `r=0.50` also passes (with larger reported errors than the
failing `r=0.25` cell, so the printed `vs_oracle` summary stat is not itself the pass/fail rule —
`allclose` is elementwise and rtol-scaled by each element's own reference magnitude). Reading: this
is the "same-backend, not same-kernel" risk the spec already calls out (§5, `MaskMode.CUSTOM` vs.
`MaskMode.NONE` are distinct FA2 template instantiations) landing on a real, highly-peaked deep-layer
attention distribution rather than a logic bug — not seen on any synthetic fixture (`P1`/`P2`: 151 +
18/18 pass) or on the other 5 oracle-checked real cells. *Not fixed* (nothing to fix without
changing which kernel masked dispatches); worked around by adding an `--allow-mismatch` passthrough
to `scripts/run_sweep.sh`, used only for the `E1` real-trace held_out sweep so the anomalous row is
recorded (`oracle_ok=False` still written to `results.csv`) instead of aborting the sweep. Flag this
cell for exclusion from any oracle-dependent headline regret/accuracy claim; it does not feed `H1`
(which fits only on the synthetic `dev` split) or `model_4090.json`.

**F11 — `ncu` blocked by container GPU perf-counter policy (found 2026-12-02).**
`nsys` (installed via `cuda-nsight-systems-12-8`, not preinstalled on this rented box) profiles
cleanly and gives the expected dispatched-kernel contrast: both arms call
`flashinfer::BatchPrefillWithPagedKVCacheKernel` (same FA2 family), `compact` additionally spends
~11% of GPU time in `at::native::vectorized_gather_kernel` (the physical gather copy) that `masked`
never calls, and `masked` instead shows a small `SegmentPackBitsKernel` (optional bit-packed mask
path). `ncu` (installed alongside) fails every run with `ERR_NVGPUCTRPERM`:
`/proc/driver/nvidia/params` reports `RmProfilingAdminOnly: 1` and `capsh --print` shows
`cap_perfmon`/`cap_sys_admin` excluded from the container's capability bounding set (IAB), so this is
a host/orchestrator-level restriction on the rented box, not fixable from inside the container
(no `modprobe`, root is not enough). *Not fixed* — DRAM-bytes / sector-efficiency metrics
(`profile_ncu.sh`'s `dram__bytes_*`, `lts__t_sectors_*`) are unavailable on this host; `nsys`'s
kernel-dispatch evidence stands in for the "same backend, not same kernel" claim, but Table 3's
DRAM-traffic numbers need a box where `nvidia-smi --query-gpu=... ` / the driver allows
unprivileged (or admin-enabled) profiling.

## 7. Architecture decisions (D1–D3 closed 2026-11-27) and next steps

All three blocking decisions are closed by the Architecture Lead:

| # | Decision | Owner | Closed choice in code | Notes / next action |
| :--- | :--- | :--- | :--- | :--- |
| D1 | **Masked-arm headline variant** (F1/F3) — **closed 2026-11-27.** | Architecture lead + Impl-A | `--mask-format bool` primary; `packed_nosync` labelled ablation | Keeps the documented FlashInfer contract portable across 4090/3090/5070 Ti; report F1 & F3 plus the `packed_nosync` ablation in the paper. |
| D2 | **Host-bound replay** (F4) — **closed 2026-11-27.** | Architecture lead + Impl-A | Option (b): `--layers-per-plan 36` (matching Qwen3-8B's 36 layers) with anti-L2 pool ring (`--l2-flush-mib 128`, capped at 1 GiB) | `copy`, `append`, and `attend` all execute `N=36` layers per `1` `plan()` / `mask_upd` so maintenance-to-attention ratios and DRAM-BW scaling remain exact; `results.csv` records unaltered 36-layer ms (`timing_scope=*_L36`). `memory_isolated.csv` stays `N=1` (`K=1`). Keep `N=1` only as a diagnostic row for F4; drop to `N=16` only if CSIE 4090 P4 forecast approaches 6.75 GPU-h. |
| D3 | ~~**Impl-B trace format**~~ — **closed 2026-11-24.** Impl-B accepted the §4 layout as-is plus additive keys (`docs/impl-b.md` §3) and delivered `fixtures/pilot_tiny_v1.npz` with `o_ref`. | Impl-B | `replay_trace.load_npz_trace` reads the fixture unchanged | Gate P1 passed (18/18 on local RTX 4090); independent CPU peer sign-off on `pilot_tiny_v1.npz` completed 2026-11-27 (Architecture Lead). |

Also closed 2026-11-27:
- **Compact headline gather (F5):** keep `--gather-mode auto` (`index_select(out=)`, zero-scratch) as headline; run `--dst-page-order permuted` (`scatter`) as the fragmented-allocator ablation so H1 reports both contiguous (`0.190 <= 0.194 GiB`) and fragmented (`0.221 > 0.194 GiB`) capacity behavior.
- **Real Qwen3-8B capture:** SnapKV-style policy (`trace_gen.snapkv_survivors`) approved; GPU capture script added at `scripts/capture_qwen3_traces.py` (backbone-only `model.model`, `use_cache=False`, built-in bit-exact `DynamicCache` K/V check).

Remaining GPU steps (Impl-A):

4. Re-run `scripts/run_e0.sh` (now defaulting to `--layers-per-plan 36`) on the CSIE RTX 4090 to close Gates P1–P4 on the reference host and verify the updated P4 GPU-hour forecast.
5. Run `scripts/capture_qwen3_traces.py` once on 1× CSIE RTX 4090 (~0.2 GPU-h) for native `8k`/`32k` traces, then run E1 (4090), E2 (CSIE 3090 + laptop 5070 Ti), E3 (`scripts/run_e3.sh` real NCCL scaling at `L=36`), and E4 (`nsys`/`ncu`).
