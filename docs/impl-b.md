# Impl-B: Oracle, Traces, Controller, and Statistics

CPU only (NumPy + SciPy). **No code is shared with Impl-A's GPU adapters.** The only interface
between the two sides is the npz trace layout proposed in `docs/impl-a-runtime.md` §4, which
Impl-B accepts (decision D3). Additions to that layout are listed below.

## 1. Modules

| File | Spec | Purpose |
| :--- | :--- | :--- |
| `src/trace_io.py` | 2.3 `trace_io`, 2.4 | `Trace` container, npz read/write, **content SHA-256**, semantic validator, `manifest_v1.json` writer/validator, check of result rows against the manifest |
| `src/cpu_oracle.py` | 2.3 `cpu_oracle`, 3.4 | Independent float64 attention replay (`o_ref`), survivor K/V snapshots (`surv_K_ref`/`surv_V_ref`), per-arm expected metadata, fault-sensitivity check |
| `src/pilot_fixtures.py` | 3.2–3.4, 6.1 | Builders for the 9 Gate-P1 cases |
| `src/trace_gen.py` | 2.3 `trace_gen`, 1.4, 5.1 | Synthetic production traces, the manifest plan (16 dev / 8 held_out / 4 cal), a converter from real Qwen3-8B captures to traces, and the CLI |
| `src/cost_controller.py` | 4.1–4.4 | Peak-memory model, cost models (tabulated, linear, low-rank adapted), `select_layout`, non-negative ridge fit, low-rank adaptation with rank check |
| `src/evaluation.py` | 4.4, 5.2 | Paired bootstrap CIs, 4-outcome classification, fitting from `results.csv`, comparators, held-out regret, feasibility, `N_amort`, and the CLI |

Tests (CPU, ~5 s): `pytest -q tests/test_cpu_oracle.py tests/test_trace_io.py tests/test_trace_gen.py tests/test_pilot_fixture.py tests/test_controller.py tests/test_evaluation.py`

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements-cpu.txt
.venv/bin/pytest -q tests                       # GPU tests from Impl-A skip without CUDA
# On a GPU host, scripts/setup_env.sh builds one .venv for both sides (SciPy is pinned in requirements-gpu.txt).
```

## 2. Frozen step semantics (shared by the generator, validator, and oracle)

* **Token ids.** The initial tokens of sequence `b` are `0..L_orig[b]-1`. The token appended at step `t` (1-based) gets id `L_orig[b]+t-1`. Survivors are always addressed by token id (Rule 1).
* **Step `t`.** With `append_before_query`, append(t) runs before query(t); with `query_before_append`, the order is reversed. An event with `after_step = s` is applied after step `s` finishes (`s = 0` means before step 1).
* **Visibility** is evaluated at query time: a token is visible if it is alive and its `logical_pos <= q_logical_pos`. Zero visible tokens give an all-zero output row (counted in `empty_query_steps`). One visible token gives exactly that token's V.
* **Validator invariant.** At every query, no alive token may have `logical_pos > q_logical_pos`. Without this, Compact (which has no mask) and Masked would attend to different token sets.
* **Per-arm slot models.** These are used only for metadata and fault emulation. Compact places the alive tokens at slots `0..n-1` in token order. Masked never moves or frees anything, so `slot == token_id` and `kv_len = L_orig + #appended`.

## 3. Answer to D3 (trace format)

The layout in `docs/impl-a-runtime.md` §4 is **accepted as-is**, with these additions. None of them require a change to `replay_trace.load_npz_trace`.

1. **`trace_sha256` in `meta_json` is a content hash.** It is computed over the input arrays, `dtype`, `observation_order`, and `page_size`, and excludes `o_ref` and the expectations. File hashes are not reproducible because `np.savez` embeds timestamps. `trace_io.read_trace` rejects any file whose content no longer matches its recorded hash.
2. **Payload storage dtype.** Payloads may be stored as **float16** (the fixture and production traces) as well as float32. Every value lies on the bfloat16 grid inside the binary16 normal range, so `.to(torch.bfloat16)` and `.to(torch.float16)` are both exact. The fixture is written with `np.savez_compressed`.
3. **Case prefixes** are `<case>.bf16/` (the primary dtype) and `<case>.fp16/` (the fallback). The two share identical payloads and `o_ref`.
4. **`expected_last_page_len_{compact,masked}`** means the state after the last step. It is emitted only for `append_before_query` cases with every sequence non-empty, because only then does it equal the state at the final query.
5. **Extra keys** that Impl-A may ignore:
   * `expected_kv_len_{arm}` and `expected_num_pages_{arm}`, both `[max_steps, B]`, giving the KV length and page count seen by each query.

## 4. `fixtures/pilot_tiny_v1.npz` (Gate P1)

Regenerate with `python src/trace_gen.py pilot`. The test `tests/test_pilot_fixture.py` checks that the committed file is identical to the generator's output.

| Case | Shape / schedule | What it pins down |
| :--- | :--- | :--- |
| `manual_zero_qk_0to5` | B=1, L=6, survivors [0,2,5], 1 append (K=0, V₀=5) | O[…,0] = **5.0** exactly. last_page_len **7 masked / 4 compact**. *Deviation:* the spec gives 6/3, which is the state before an append; the extra append keeps O at 5.0 and makes the metadata unambiguous. |
| `nonzero_qk_rope_gqa_rescaled` | Spec 3.3 exactly (`query_before_append`) | O[h,0] = 0.5·g·σ(√2), O[h,1] = 0.25·g. `fault_cases = rope, gqa_strided` (worst-case excess over tolerance: rope 7.7×, gqa 89× in bf16). Under FlashInfer's slot positions, the RoPE fault only shows up in the **masked** arm (in compact the query and key are 1 slot apart, just as in the unrotated case); the test only requires that one arm detects it. |
| `permuted_pages_sentinels` | B=2, L=[40,20], pages [3,1,5 \| 0,4] | V[…,:4] = (phys_page+1, offset+1, head+1, +1) and K = (…)/64 with a −1/64 plane marker, so each value identifies its plane, page, offset, and head. |
| `partial_last_page` | B=4, L=[37,33,39,47], kept=[19,17,7,31], 3 appends | The spec's 37/19 case plus `L mod 16 ∈ {1,7,15}`. |
| `unequal_batch_non_mult8_ragged_dst` | B=4, L=[17,33,64,19], kept=[5,16,21,1], 4 appends | Destination pages are per-request, not one global prefix. |
| `empty_survivor_observation_transition` | `query_before_append`, B=2, seq0 keeps 0, seq1 keeps 12 | Step 1: seq0 row is all zeros. Step 2: seq0 output is exactly the V of the token appended at step 1. Seq1 stays non-empty throughout. |
| `append_crossing_page_h8` | 8 appends | Compact 12→20 and 10→18 cross a 16-token page boundary; masked 28→36 and 45→53 cross a boundary too. |
| `repeated_eviction_2rounds_divergent_coords` | evict → 3 appends → evict → 3 appends. **logical_pos = token_id + 100** | Round 2 keeps ids [5,33,39,41]. For example, token 33 has logical_pos 133, compact slot 1 on page 0, and masked slot 33 on page 2. The masked arm must build its mask from logical_pos, not slot. |
| `negative_fault_injections` | B=2 random, 4 appends | Both faults exceed tolerance by more than 100×. |

`tests/test_pilot_fixture.py` also emulates an ideal FA2-like kernel: fp32 logits, P cast to the dtype for P@V, and the output cast to the dtype. It asserts that this emulation passes `tolerances_for_dtype` on every case, so the fixture cannot falsely reject a correct GPU implementation.

## 5. Production traces and manifest

```bash
python src/trace_gen.py manifest --dry-run                    # print the plan
python src/trace_gen.py manifest --out-dir traces_generated/manifest_v1 --oracle small
python -c "import sys; sys.path.insert(0,'src'); from trace_io import verify_manifest_files as v; print(v('traces_generated/manifest_v1/manifest_v1.json'))"
```

* **Grid.** {8k, 32k, 64k} × {B1, B4} × {r 25%, 50%} × {clustered, scattered} gives 24 cells. 8 of them are `held_out`, drawn with a seed from the 20 non-calibration cells so that each value of L, B, r, and pattern appears at least twice. The other 16 are `dev`. The 4 `cal` traces are the spec 4.4 corners (Cal-1..4), each its own family with its own seed. Each trace has `max_steps=64`, one eviction before step 1, and uses `append_before_query`.
* **`clustered`** keeps random contiguous 256-token runs (16 pages). **`scattered`** keeps a uniformly random subset.
* **Size and time.** One 32k/B4 trace is 540 MB and takes about 10 s to generate. The CPU oracle on it takes about 18 s and about 1 GB RSS. The full manifest is about 9 GB, so generate it on the machine that runs E1; `traces_generated/` is gitignored. `--oracle small` attaches `o_ref` only to 8k traces.
* **Real Qwen3-8B traces.** `trace_gen.trace_from_capture` converts per-prompt captures of one layer (`q [T,32,128]`, `k/v [T,8,128]`, taken after `q_norm`/`k_norm` and RoPE) into a `qwen3_8b_real` trace. Survivors come from a SnapKV-style policy: 4 sink tokens, the 32 most recent tokens, and the rest by attention mass from a 32-token observation window. **Not done here:** the GPU capture script that hooks the model. It needs `transformers` and 1× RTX 4090 for about 0.2 GPU-h.

## 6. Controller and statistics

* **`select_layout`** implements the spec 4.3 pseudocode. It evaluates the full cumulative curves, finds brackets with `contracts.find_cumulative_brackets`, uses `H*_const` only when the per-step difference is constant, breaks ties toward lower predicted peak memory, and gates on the budget. The 3 mandatory regressions (standard, reverse, multi-crossing) are in `tests/test_controller.py`.
* **Peak memory** follows spec 4.1, with `scratch_mode ∈ {index_select_out: 0, sequential: ½, coexist: 1}·N_kept·S_tok`.
  > **Finding for the team.** At B=1, L=32k, r=0.5 under the 0.194 GiB/layer Qwen budget, compact with zero-scratch `index_select(out=)` peaks at **0.188 GiB, which is feasible**. This agrees with Impl-A's measured 0.190 GiB. Compact goes over budget only with scatter scratch (0.219 sequential, 0.250 coexist). The spec 1.4 example ("compact infeasible") is therefore true only for the scatter path. Which compact variant is the headline arm determines whether H1 shows a capacity envelope at this cell.
* **Source model** (`fit`). Four non-negative ridge components, with columns RMS-normalized and an unpenalized intercept:
  * `init_compact`: [1, copy MiB, kept Mtok, scatter, B]
  * `init_masked`: [1, mask MiB, B]
  * `step_compact`: [1, read MiB, B]
  * `step_masked`: [1, read MiB, scatter, B]

  Init components are fitted to the median `t_init_maint_total_ms` of each trace. Step components are fitted to `segment − init` against features summed over t = 1..H, which uses the nested H prefixes directly.
* **Low-rank adaptation** (`adapt`). For each component, `s_k > 0` and `δ_k` are fitted by bounded least squares. Before fitting, it checks that `rank([f_src, 1]) = 2` (init) or `rank([Σ_t f_src, H]) = 2` (step), and logs the condition number. A rank-deficient calibration raises an error. **F12 (2026-12-02):** the one exception is a source component that is itself feature-independent (every non-intercept coefficient 0). On the 4090, `init_masked` is host-bound at ~1 ms, so the non-negative ridge zeroes `mask_mib` and `B`, and `[f_src, 1]` is rank 1 by construction. In that case `s_k` is pinned to 1 and only `δ_k` is fitted (`"fallback": "shift_only"` in the report). A degenerate *calibration* against a non-constant source still raises an error.
* **Evaluation** (`evaluate`). Policies compared on `held_out`:
  * the adapted controller
  * Always-Compact
  * Always-Mask
  * the unchanged 4090 model
  * BW rescaling (`--bw-ratio` = BW₄₀₉₀/BW_target)
  * optionally, a per-device fit

  The bound is hindsight-best-feasible, using measured `peak_alloc − baseline_alloc ≤ budget` from `memory_isolated.csv`. Memory evidence is joined N:1 on the full spec 2.5 key `(env_id, resource_id, trace_id, trace_sha256, arm, H)`; replicates count as feasible only if every one is. A latency cell with no matching memory record, or with rows from more than one environment, resource or trace hash, raises `ContractError`. Missing evidence is never assumed feasible. Outputs are `regret_summary.csv` (median, IQR, max, mean, feasibility-violation rate), `decisions.csv`, and `amortization.csv` (N_amort in seconds/seconds).
* **Crossover** (`crossover`). For each trace and H, a pointwise 95% percentile bootstrap CI of the paired masked−compact difference (matched on `(run_id, pair_idx)`, so repeated runs are kept as separate pairs and a duplicate row raises), classified with `contracts.classify_pointwise_ci_grid`.

## 7. Open items needing other owners

1. ~~**Impl-A:** run Gate P1 on the 4090~~ — **done 2026-11-24** (local RTX 4090; CSIE 4090 re-run pending): `pytest -v tests/test_pilot_equivalence.py --fixture fixtures/pilot_tiny_v1.npz --device cuda:0` passes all 18 prefixes, including the per-query `expected_kv_len`/`expected_num_pages` extras and every declared fault case.
2. ~~**Peer sign-off** (spec 6.1)~~ — **signed off 2026-11-27** (Architecture Lead, independent of Impl-A and Impl-B): audited `src/pilot_fixtures.py` and `tests/test_cpu_oracle.py`, verified the `manual_zero_qk_0to5` append deviation (`last_page_len` 7/4, exact output `5.0`) and `nonzero_qk_rope_gqa_rescaled` analytic formulas (`0.5·g·σ(√2)`, `0.25·g`), and ran the full CPU pytest suite (`test_cpu_oracle`, `test_pilot_fixture`, `test_controller`, `test_evaluation`, `test_trace_io`, `test_trace_gen`, `test_contracts`) with 100% pass. Optional follow-up (F2): add a non-last-survivor RoPE fault case if convenient.
3. ~~**Architecture lead:** choose headline compact scratch mode and real-trace eviction policy~~ — **closed 2026-11-27**: keep `index_select_out` (`--gather-mode auto`) as headline Compact arm and report `scatter` (`--dst-page-order permuted`) as the fragmented-allocator ablation; `snapkv_survivors` approved for `qwen3_8b_real` traces.
4. **GPU (Impl-A):** run `scripts/capture_qwen3_traces.py` on 1× CSIE RTX 4090 (~0.2 GPU-h) and run E0/E1/E2 at `--layers-per-plan 36` (D2 closed). Then run `evaluation.py fit` → `adapt` → `evaluate`.
