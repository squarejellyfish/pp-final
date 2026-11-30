# Copy or Keep? Cost-Aware KV-Cache Compaction Across Commodity GPUs
## Research & Architecture Specification (v1.2 — 2026-11-22, Post-Re-Audit Master Spec)

**Authoring Session:** Antigravity CLI (`agy`) | Provider: Google | Model: Gemini 4 Neon | Effort: high  
**Revision History:** v1.0 drafted from `gemini-neon-design-brief.md`; v1.1 resolved `codex-design-review.md`; **v1.2** consolidates all 7 final findings from `codex-design-reaudit-v1.1.md` (per-request src/dst page-table translation, per-arm token-ID-to-slot resolution on repeated eviction, cumulative-sign multi-crossing diagnostics, statistical dominance vs. insufficient-evidence rule, unified `6.75 + 1.25 = 8.00 GPU-h` budget rule, unique `(arm, H)` isolated-memory join key, and reported-vs-allocated hardware distinction).  
**Document Status:** Single master execution specification for the 5-person team (implementation, oracle, and paper skeleton cleared to start; performance sweeps remain gated behind `E0`).  
**Provenance Tag:** `[Team Proposal]` unless explicitly tagged `[Course Requirement]` (NTU-PP-MiniConf 2026 brief) or `[Primary Source Verified]`. **No pilot has been executed; no GPU measurements, speedups, instructor endorsement, or installed-package compatibility are claimed.**  
**Venue & Deadline (`[Course Requirement]`):** NTU-PP-MiniConf 2026; anonymous English LaTeX paper in PPoPP 2026 template with line numbers, 10 pages main content (unlimited references/appendix); due **2026-12-04 23:59 Taipei time** (internal target 18:00).  
**Reported Hardware Inventory (Unverified Allocation — Actual Allocated Count, Topology, Account & Stack Logged in `env_manifest.json` during `E0`):** Reported CSIE Lab: **8x NVIDIA RTX 4090 (24 GB GDDR6X)**, **2x NVIDIA RTX 3090 (24 GB GDDR6X)** *(note: public CSIE host listing documents 4x RTX 4090 + 2x RTX 3090 on one host; simultaneous multi-GPU availability is verified at runtime)*; Team Local: **2x Laptops with RTX 5070 Ti (12 GB GDDR7)**.  
**Team Allocation (`[Team Proposal]`):** Architecture Lead (Design & contracts; any implementation/writing peer may cross-sign gates); Impl-A & Impl-B (2 implementation & experiment engineers); Paper-A & Paper-B (2 LaTeX authors, method documentation, figure generation from versioned data).


> **Scope amendment — Plan A (2026-12-01, supersedes hardware rows below where they conflict).** The CSIE workstation (RTX 4090 ×N + RTX 3090 ×2) is no longer accessible. Hardware is now: **Impl-A local RTX 4090** (E1 reference sweep + source fit, Qwen3-8B capture, E4), a **rented 2× RTX 3090 (24 GB) box** (E2 target #1, E3), and a **desktop RTX 5070 Ti, 16 GB** (E2 target #2; *not* the 12 GB laptop part assumed below). Consequences: (1) **E3 is P ∈ {1, 2} on identical RTX 3090s** (spec 5.3 `{1,2}` fallback), not 4090s; (2) `M_budget = 0.194 GiB/layer` (24 GiB Qwen3-8B envelope) is passed explicitly on **every** GPU, since 16 GiB cannot hold the 15.26 GiB bf16 weights, so all targets solve the same decision problem; (3) source and targets run on different hosts, and the 1-layer harness is host-bound (F4), so the low-rank adaptation absorbs **platform (GPU + host CPU)** differences and must be described that way; (4) under the tight budget, 4 of 8 held-out traces are infeasible for both arms, so H2 is reported at the tight budget **and** a loose budget (`BUDGET=2.0 scripts/analyze_h2.sh`). Run scripts: `scripts/run_host_4090.sh`, `scripts/run_host_3090x2.sh`, `scripts/analyze_h2.sh`.

---

## Section 1: Research Question, Primary Literature Audit, and Falsifiable Contribution

### 1.1 Exact Research Question and Scope Boundaries

After a frozen KV-cache eviction policy selects an exact subset of surviving tokens for a batch of requests, a serving runtime faces a physical storage and execution decision for the next $H$ attention steps:
1. **Copy (Compact path):** Physically gather surviving $K$ and $V$ vectors into contiguous physical slots in a paged KV cache while preserving token order, original logical positions, and pre-rotated keys (no re-RoPE).
2. **Keep (Masked path):** Retain the exact same surviving $K$ and $V$ vectors in their original physical slots (leaving interior dead slots/"holes") and exclude evicted slots before softmax via an explicit attention mask.

**Core Research Question (`[Team Proposal]`):**
> For **identical surviving tokens** after an eviction event, under what regimes of sequence length, batch size, retention ratio, hole clustering, and reuse horizon $H$ does physical compaction outperform masked in-place execution in total **attention-replay cost** while respecting a declared peak GPU memory budget? Furthermore, can a lightweight cost-aware controller trained on a reference commodity GPU (RTX 4090) transfer to distinct target GPUs (RTX 3090, RTX 5070 Ti Laptop) using a small fixed calibration budget, and does it beat cheap zero-calibration or bandwidth-rescaled comparators once total calibration cost is charged?

**Strict Scope Constraints (Initial Replay Harness):**
- **Single Transformer layer**, **1 query token per sequence per step** ($q_{\text{len}} = 1$), **pre-rotated $Q$ and $K$**, **original logical positions preserved** (`pos_encoding_mode="NONE"` inside attention), **frozen eviction schedule**, and **known horizon $H$** in the baseline replay.
- **Terminology Guardrail:** All measured latencies and speedups in this harness MUST be named **attention-replay latency / attention-replay speedup** (never full-LLM serving throughput or end-to-end tokens/s). All device memory bandwidth references for RTX 4090 (GDDR6X), RTX 3090 (GDDR6X), and RTX 5070 Ti (GDDR7) MUST use **DRAM bandwidth / device memory bandwidth** (not HBM).

### 1.2 Primary Literature & API Audit

All sources below were fetched and verified directly on 2026-11-22 unless marked `Abstract only`. Implementation claims are pinned to immutable repository commit SHAs; actual behavior of installed wheels on target hardware remains to be verified in `E0`.

| Source & Link | Access Tier | Exact Verified Title & Verifiable Locator | Method & Eviction Granularity | Same Retained Set? | Measured Metric & Hardware | Layout Decision under Peak-Mem Budget? | Cross-GPU Cost Calibration? |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **PagedEviction** ([arXiv:2509.04377v1](https://arxiv.org/html/2509.04377v1)) | `Full text read` | *PagedEviction: Structured Block-wise KV Cache Pruning for Efficient Large Language Model Inference* (Chitty-Venkata et al.); Sec. 4.2 (Alg. 2), Sec. 4.3 (Alg. 3), Sec. 5.1, Sec. 5.4, Fig. 3 | Prefill: token-level pruning ($S_i=\|V_i\|_2/\|K_i\|_2$) before paging. Decode: whole-block eviction ($B=16$) every $B$ steps using mean block score; updates vLLM block table only; zero CUDA attention kernel changes | **No** (decode drops whole blocks, altering token set) | End-to-end vLLM 0.9.0 throughput (tok/s) & TPOT on NVIDIA A100-40GB (Llama-3.2-1B/3B, Llama-3.1-8B) | **No** (fixed block-eviction layout) | **No** |
| **ThinKV** ([arXiv:2510.01290v2](https://arxiv.org/html/2510.01290v2)) | `Full text read` | *ThinKV: Thought-Adaptive KV Cache Compression for Efficient Reasoning Models* (Ramachandran et al.); Sec. 5.1 (Fig. 7), Sec. 5.2, Sec. 6.1, Tables 2–5 | Hybrid thought-adaptive quantization (2/4-bit) + progressive token eviction. **Sec. 5.1** quantifies Triton gather compaction on R-KV (1024 budget): up to 37x TPOT slowdown (sequential) or ~35% attention slowdown (overlapped, HBM write/read contention on datacenter GPU). **Sec. 5.2** introduces Continuous Thinking (CT) Triton kernel extending PagedAttention with `Eviction mask`, `Segment masks`, and in-place slot overwrite | **No** (custom thought-adaptive policy + in-place slot reuse + quantization) | End-to-end throughput (tok/s), TPOT, per-layer time breakdown (Table 5) on A100-80GB / H100 (R1-Llama, GPT-OSS) | **No** (always avoids compaction via CT kernel) | **No** (only offline thought calibration on 100 s1K prompts) |
| **KV-Compress** ([arXiv:2410.00161v2](https://arxiv.org/html/2410.00161)) | `Full text read` | *KV-Compress: Paged KV-Cache Compression with Variable Compression Rates per Attention Head* (Rehg); Sec. 4.2.1–4.2.3, **Algorithm 1 (`MoveCache`)**, Sec. 5.4, Figs. 1, 2, 5 | Per-head, per-layer block tables ($B \times l \times H \times L_{\max}/b$). **Alg. 1 (`MoveCache`)** physically copies non-evicted KVs from trailing $e$ blocks into evicted holes in earlier blocks per KV head so trailing blocks can be freed; PyTorch `sort` costs ~8x sorted-tensor memory (Sec. 4.2.3) | **No** (variable per-head block-count eviction policy) | End-to-end vLLM v0.6.0 throughput (up to 5.18x on NVIDIA L4 for 8B; 2.14x on H100 for 70B-FP8) | **No** (always moves tail tokens to reclaim blocks; no masked-hole arm) | **No** |
| **TriAttention (Paper)** ([arXiv:2604.04921v1](https://arxiv.org/html/2604.04921)) | `Full text read` | *TriAttention: Efficient Long Reasoning with Trigonometric KV Compression* (Mao et al.); Sec. 4.3, Sec. 5.1, Sec. 5.2.4, Tables 4–5 | Periodic token-level pruning every $\beta=128$ tokens using pre-RoPE Q/K concentration trigonometric series + norm scoring; GQA z-score normalize-then-max (Eq. 12–13) | **No** (new eviction policy) | End-to-end decode throughput (tok/s at 16K decode, max batch) on single A100-80GB (Qwen3-8B, DS-Llama/Qwen) | **No** | **No** (offline calibration is Q/K activation statistics, not hardware cost) |
| **TriAttention in TensorRT-LLM** ([triattention.py @ `c2cfbd6c`](https://github.com/NVIDIA/TensorRT-LLM/blob/c2cfbd6cd4ceee72022eb6eca6629097ca68ca68/tensorrt_llm/_torch/kv_cache_compression/triattention/triattention.py), [compaction.py @ `5ac22596`](https://github.com/NVIDIA/TensorRT-LLM/blob/5ac225960070e4688a2fc4cfffaaee57fb166c74/tensorrt_llm/_torch/kv_cache_compression/compaction.py)) | `Full source read` | `TriAttentionCompressionManager` (`triattention.py` L21–22, L359–566); `_pack_move_sources_kernel` & `compact()` (`compaction.py` L66–140, L229–243) | Batched physical compaction in `kv_layout="HND"` via Triton move-source packer + `torch.ops.trtllm.sparse_kv_cache_compact_layers` (ascending in-place copy), then resizes KV cache. **Explicitly keeps original RoPE (no re-RoPE, L21)**. SWA layers stay full-length and kernel-masked (L193) | Preserves kept keys & original RoPE during compaction | Production runtime code (no standalone paper timings in file) | **No** (always compacts dense layers; SWA always masked by layer type, not cost) | **No** |
| **FlashInfer** ([docs v0.7.5.post1](https://docs.flashinfer.ai/api/attention.html), [kv_layout.html](https://docs.flashinfer.ai/tutorials/kv_layout.html), [prefill.py @ `b4989647`](https://github.com/flashinfer-ai/flashinfer/blob/b4989647dde77c3d567af587a2377f33759fe5cc/flashinfer/prefill.py)) | `Full docs & source read` | `BatchPrefillWithPagedKVCacheWrapper.__init__/.plan/.run` (`prefill.py` L3250, L3969, L4403–4420); `BatchDecodeWithPagedKVCacheWrapper`; `packbits`/`segment_packbits` | Attention library. `BatchDecodeWithPagedKVCacheWrapper` has **no** `custom_mask`. In `prefill.py@b4989647`, `BatchPrefillWithPagedKVCacheWrapper.plan()` supports `custom_mask`/`packed_custom_mask` with `MaskMode.CUSTOM` on `backend="fa2"` (while `fa3` SM90 rejects it at L3365/L3404, `cudnn` skips it at L4297, `cute-dsl` raises at L4588). Exact installed wheel behavior MUST be verified in `E0` | Library primitive (supports both layouts when fed equivalent KV + mask) | Kernel library documentation (hardware & wheel behavior on SM86/89/120 pending `E0`) | **No** | **No** |
| **DiffKV** ([arXiv:2412.03131v3](https://arxiv.org/html/2412.03131)) | `Full text read` | *DiffKV: Differentiated Memory Management for Large Language Models with Parallel KV Compaction* (Zhang et al.); Sec. 5.2–5.3, Sec. 7.1, Sec. 7.3, Figs. 13–14 | On-GPU parallel KV compaction (unified pages, circular free list, bidirectional page table, parallel prefix sum) for per-head differentiated precision + pruning | **No** (mixed-precision + pruning policy) | Memory-mgmt latency (<0.2% prompt, <0.9% decode in Fig. 14) & throughput on NVIDIA L40-48GB (implementation-specific) | **No** (always compacts every step) | **No** |
| **AsymCache / Multi-Segment Attention** ([arXiv:2606.02964v1](https://arxiv.org/html/2606.02964v1)) | `Full text read` | *Multi-Segment Attention: Enabling Efficient KV-Cache Management for Faster Large Language Model Serving* (Shi et al.); Sec. 4.1–4.3 (Eq. 4–5) | Lossless prefix/suffix block eviction with on-demand prefill recomputation; Multi-Segment Attention (MSA) for disjoint segments + linear recomputation cost model (Eq. 4–5) | Lossless (evicted blocks recomputed, not pruned) | TTFT / TPOT for multi-turn/agentic prefix+suffix caching | **No** (eviction vs recomputation in prefill, not decode compact vs mask) | **No** |
| **Conf-KV** ([arXiv:2605.24786v1](https://arxiv.org/html/2605.24786v1)) | `Full text read` | *Conf-KV: Confidence-Aware KV Cache Eviction with Mixed-Precision Storage for Long-Horizon LLM Inference* (Li & Miao); Sec. 5, Sec. 7 ("Compaction cost and memory envelope"), Fig. 6 | Confidence-driven per-step budget + contiguous compaction (0.22 ms compaction + 0.11 ms metadata/step on GPT-2 at 2048 tokens; implementation-specific) | **No** (confidence eviction policy + INT8) | Per-step latency & allocator footprint (GPT-2, Qwen-32B, H100) | **No** (always compacts) | **No** |
| **LongFlow** ([arXiv:2603.11504](https://arxiv.org/html/2603.11504)) | `Full text read` | *LongFlow: Efficient KV Cache Compression for Reasoning Models* (Su et al.); Sec. 3.4, Alg. 1, Fig. 1 | Single fused Triton kernel combining FlashAttention, importance scoring, and single-token overwrite eviction in a pre-allocated buffer | **No** (policy + custom fused attention) | Attention latency (47 ms -> 8 ms, Fig. 1) & throughput | **No** (fixed fused overwrite layout) | **No** |
| **Byte Crossover (Activation vs. KV Sparsity)** ([arXiv:2609.33889](https://arxiv.org/html/2609.33889)) | `Full text read` | *Where Activation Sparsity and KV-Cache Sparsity Cross in LLM Decoding*; Sec. 3–5, App. C–D | Compares **weight-projection activation sparsity (TEAL)** against **KV-cache sparsity** via a byte-traffic crossover model + fixed kernel costs across `2K..128K` on 2 GPUs; notes timing dense attention with a masked kernel instead of split-K inflates KV speedup ~5x. **0 mentions of physical compaction** | **No** (compares two different sparsity branches, not post-eviction layouts) | Decode step latency & crossing context length on 2 GPUs | **No** (no compaction vs. masked layout decision or peak-mem gate) | Predicts activation-vs-KV crossing on 2nd GPU via byte account + measured fixed costs (motivates our cross-GPU byte-model framing) |
| **Autotuning / Transfer Baselines** ([arXiv:2505.03780](https://arxiv.org/abs/2505.03780), [arXiv:2401.04669](https://arxiv.org/abs/2401.04669)) | `Abstract only` | *GPU Performance Portability needs Autotuning* (`2505.03780`); *Transfer-Learning-Based Autotuning Using Gaussian Copula* (`2401.04669`) | Establish that cross-GPU kernel performance requires empirical tuning and that transfer-learning autotuning is an established paradigm | N/A | N/A (`Abstract only` checked) | N/A | Constrains broad novelty claims on cross-GPU transfer |

### 1.3 Falsifiable Contribution Statement and Invalidation Contingency

**Narrow, Falsifiable Contribution (`[Team Proposal]`):**
Compaction itself is not novel (established by DiffKV, KV-Compress `MoveCache`, TriAttention/TensorRT-LLM, Conf-KV), nor is masked/in-place hole handling (ThinKV) or cross-GPU autotuning. Our specific falsifiable contribution is **isolating the post-eviction physical layout decision (Copy/Compact vs. Keep/Mask) on identical surviving tokens with preserved original logical positions**, under an explicit **peak-memory feasibility constraint** and **total-cost-charged cross-GPU adaptation**:
- **H1 (Resolved Crossover & Capacity Envelope):** On commodity GPUs under a shared paged-attention backend (`backend="fa2"`), paired whole-segment host latency across nested horizons $H$ exhibits either a statistically resolved sign-change crossover $H^*$ between `Compact` and `Masked` across $(L, B, r, \text{pattern})$ regimes, OR single-arm dominance—and out-of-place compaction violates tight memory budgets where masked execution remains feasible.
- **H2 (Low-Rank Cross-GPU Adaptation vs. Cheap Comparators):** Adapting a frozen RTX 4090 cost model using 4 pre-declared target configurations ($\le 3$ target adjustment parameters per component) achieves median held-out relative regret $\le 10\%$ and 0% feasibility violations on target GPUs (RTX 3090, conditional RTX 5070 Ti Laptop) after charging total calibration cost $C_{\text{cal}}$ — **or** yields a publishable negative result showing that a fixed policy or 1-benchmark bandwidth rescaling matches it.

**Invalidation Contingency:**
- *If a newly published preprint resolves Copy vs. Mask on identical survivors for one GPU:* Narrow the claimed delta to the **peak-memory feasibility boundary** and **total-cost-charged cross-GPU transfer across heterogeneous GDDR6X/GDDR7 commodity GPUs** plus **multi-GPU request-shard scaling**.
- *If the reference RTX 4090 fails to execute any correct masked path (Gate P2 failure):* Pivot to a **Movement & Compaction Kernel Engineering Study** comparing methods that produce the **exact same output K/V payload** (library gather vs. tiled coalesced CUDA copy, timing index translation separately, plus block-aligned eviction ONLY on identical block-aligned survivor sets).

### 1.4 Target Model Alignment — Hybrid Qwen3-8B Strategy (2026-11-23 Addendum)

The team selected **`Qwen/Qwen3-8B`** (`config.json`: `num_attention_heads=32`, `num_key_value_heads=8`, `head_dim=128`, `num_hidden_layers=36`, `torch_dtype="bfloat16"`, `use_qk_norm=true`, native context `32,768` / `max_position_embeddings=40,960` / `131,072` with YaRN, `~15.26 GiB` BF16 weights). Its per-layer attention geometry ($H_q=32, H_{kv}=8, d=128, S_{\text{tok}}=4096\text{ B}$) matches v1.2 exactly.

**Why Hybrid 1-Layer Replay (and NOT Full 36-Layer End-to-End Serving):**
- Loading `15.26 GiB` of BF16 weights makes the `12 GiB` RTX 5070 Ti Laptop impossible and causes OOM on `24 GiB` RTX 4090/3090 across 5 of 6 `(B, L)` cells (`B=4, L=32k` requires `18.0 GiB` KV + `15.26 GiB` weights = `33.26 GiB`; `B=1, L=64k` requires `28.76 GiB` at `Compact r=0.5`). At `B=1, L=8k` (the only roomy cell), KV traffic is only `6.9%` of total DRAM bandwidth (Amdahl ceiling).

**Frozen Hybrid Protocol (`[Team Proposal]`):**
1. **Unchanged 1-Layer Replay Core (`E0–E4`):** All controlled sweeps (`4090`, `3090`, `5070 Ti Laptop`) run on the single-layer paged replay harness (`H_q=32, H_kv=8, d=128, P=16`) without loading model weights.
2. **Real Frozen `Qwen3-8B` Eviction Traces (`trace_source="qwen3_8b_real"`):** Run `Qwen/Qwen3-8B` once offline on `1x` CSIE RTX 4090 (`<0.2` GPU-hr) over real long-context prompts at native lengths **`8k` and `32k`** (no YaRN required; `64k` stays synthetic or YaRN-labeled). Hook `Q, K, V` **after `q_norm`/`k_norm` and `apply_rotary_pos_emb`** (right before KV cache write) and freeze real eviction survivor masks from early/mid/late layers (`layer_idx in [0, 35]`) into immutable `.npz` traces. Do **not** block `E0` (Nov 24) on trace extraction: run `E0` on `pilot_tiny_v1.npz` first.
3. **Model-Derived Per-Layer Memory Budget (`M_budget_gib`):** Ground tight capacity budgets for H1 directly in Qwen3-8B's 36-layer 24 GiB deployment envelope: `(24.0 - 15.26 weights - 1.74 overhead) / 36 = 0.194 GiB/layer` (`qwen3_8b_per_layer_kv_budget_gib(24.0)` in `src/contracts.py`), where `B=1, L=32k, r=0.5` is feasible for Masked (`0.125 GiB/layer`) and infeasible for out-of-place Compact (`>0.194 GiB/layer`).
4. **Native `bfloat16` Primary with `float16` Fallback:** Both dtypes move `2 B/elem` (identical DRAM traffic). `src/contracts.py` accepts `dtype in ("bfloat16", "float16")` with calibrated tolerances: **`float16`: `rtol=2e-3, atol=2e-3`**; **`bfloat16`: `rtol=1.5e-2, atol=1.5e-2`** (verified on the Section 3.3 fixture where nearest-BF16 rounding gives `max_abs=0.007039, max_rel=0.002917`). Validate `bfloat16` in `E0` first; if any target wheel fails BF16 `custom_mask`, fall back cleanly to `float16` (asserting 0 NaN/Inf on cast traces).

---

## Section 2: Implementation-Ready System Architecture

### 2.1 Compact System Architecture Diagram

```mermaid
flowchart LR
    TG["trace_gen<br/>(Deterministic Traces)"] --> TR["trace_io<br/>(Immutable Manifest + SHA256)"]
    TR --> OR["cpu_oracle<br/>(Independent FP64 Ref)"]
    TR --> CC["cost_controller<br/>(Per-Step + Init Cost + Peak Gate)"]
    TR --> BR["bench_runner<br/>(Paired Latency + Isolated Mem)"]
    CC -->|"Selected Path S in {compact, masked, infeasible}"| BR
    BR --> LC["layout_compact<br/>(Tuple K/V Gather + Page Table)"]
    BR --> LM["layout_masked<br/>(Bool Mask + Opt. Bit-Pack)"]
    LC --> AT["attn_common<br/>(FlashInfer FA2 Paged Wrapper)"]
    LM --> AT
    AT -->|"O_gpu + Timings + Isolated Peak Mem"| BR
    OR -->|"O_ref (FP64)"| BR
    BR --> RE["result_export<br/>(Versioned CSV + Env + Ledger)"]
```

### 2.2 Canonical Coordinate Separation (Mandatory Invariant)

Every module MUST strictly separate four distinct integer coordinates to prevent silent RoPE corruption, K/V plane scrambling, or index aliasing:

| Coordinate | Type | Meaning | Changes on Compact? | Changes on Append? |
| :--- | :--- | :--- | :--- | :--- |
| `token_id` | `int32` | Unique immutable identifier of a token within sequence $b$ (`0 .. L_total - 1`) | **Never** (reordered only as array payload alongside K/V) | New token gets next monotonically increasing ID |
| `logical_pos` | `int32` | Original RoPE position at which $K$ was pre-rotated (`0 .. L_total - 1`) | **Never** (keys are NOT re-rotated; attention uses `pos_encoding_mode="NONE"`) | New token gets its true sequence position |
| `physical_slot` | `int32` | Logical sequence-local slot index (`0 .. kv_len_b - 1`) | **Yes** (`survivor_ids[k]` moves from old `physical_slot` to new contiguous slot `k`) | Appended at `kv_len_b` |
| `(page_id, slot_in_page)` | `(int32, int32)` | Physical backing location in the KV pool: `page_id = paged_kv_indices[paged_kv_indptr[b] + physical_slot // P]`, `slot_in_page = physical_slot % P` | **Yes** (mapped into destination pages allocated for the compacted sequence) | Allocated in last page or newly appended page |

### 2.3 Module Specification Table

| Module | Owner | Inputs | Outputs | Shapes & Dtypes | Units | Key Invariants | Dependencies |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `trace_gen` | Impl-B | Config manifest (`seed, B, L_orig, r, pattern, H_grid, obs_order, H_kv, H_q, d, P`) | Frozen immutable trace family (`.json` + `.npz`) | `Q: [H_max, B, H_q, d]` fp16; `K_init, V_init: [B, L_orig, H_kv, d]` fp16; `K_app, V_app: [H_max, B, H_kv, d]` fp16; `surv_ids: ragged int32`; `log_pos: ragged int32` | tokens, bytes | Deterministic from `seed`; `surv_ids[b]` sorted ascending & unique; explicit `observation_order` (`query_before_append` or `append_before_query`); all `H` prefixes share one immutable `split` | NumPy, PyTorch (CPU) |
| `trace_io` | Impl-B | Immutable manifest + trace path | Validated `TraceBundle` | Same + `trace_sha256` | bytes | **Auto-rejects split mismatches**, duplicate `trace_id`s across splits, unsorted/out-of-range IDs, NaN/Inf inputs | `trace_gen` schema |
| `cpu_oracle` | Impl-B (peer cross-signed by non-author) | `TraceBundle` (CPU arrays) | Exact `O_ref`, `surv_K_ref`, `surv_V_ref` | `O_ref: [H_max, B, H_q, d]` float64 | float64 values | **Zero shared code** with GPU adapters; evaluates visibility **at query time** (returns 0 row iff 0 tokens visible; exact `V` on 1 visible token) | NumPy / PyTorch CPU only |
| `layout_compact` | Impl-A | `(k_src, v_src)`, `(k_dst, v_dst)` (preallocated tuple layout), `surv_ids`, `src_page_table`, `dst_page_table` | Populated `(k_dst, v_dst)`, compact metadata (`indptr, indices, last_page_len`) | `k_pool, v_pool: [max_pages, P, H_kv, d]` fp16 (`NHD` tuple); indices `int32` | ms (`t_index`, `t_copy`, `t_meta`), bytes | Translates logical `surv_ids` via `src_page_table` to physical `(page, offset)`; bit-exact K/V copy across physically permuted pages; tracks scratch explicitly | PyTorch CUDA (opt. CUB for mask-input ablation) |
| `layout_masked` | Impl-A | `(k_src, v_src)`, `surv_ids`, `kv_lens`, `q_logical_pos`, `kv_logical_pos` | `custom_mask` (`bool`) + optional validated `packed_custom_mask` (`uint8`) | `custom_mask: [sum_b kv_len_b]` bool; `packed: [sum_b ceil(kv_len_b/8)]` uint8 | ms (`t_mask_build`, `t_mask_pack`), bytes | `mask[b, j] == True` iff slot `j` is alive AND `logical_pos[b, j] <= q_pos[b]` at query time; updated on every append step | PyTorch CUDA, FlashInfer `segment_packbits` |
| `attn_common` | Impl-A | `Q_step`, `(k_pool, v_pool)`, page-table metadata, optional mask | `O_step` | `Q_step: [B, H_q, d]` fp16 (`qo_indptr=[0..B]`); `O_step: [B, H_q, d]` fp16 | ms (`t_plan`, `t_run`), bytes (workspace) | Constructed with `(workspace, kv_layout="NHD", backend="fa2")`; `plan()` passes `causal=False, pos_encoding_mode="NONE"`; evaluates per-step empty-visibility guard at query time | FlashInfer (installed wheel version pinned in `env_manifest.json`) |
| `cost_controller` | Impl-B | Workload features (`B, L_orig, L_kept, pattern, H, M_budget`) + fitted device params | Decision `S in {compact, masked, infeasible}`, $\widehat{T}(S, H)$, $\widehat{M}_{\text{peak}}(S)$, $H^*$ | Python floats / JSON param artifact | ms, GiB, steps | Models initial + per-step maintenance + attention; evaluates full curves at integer $H$; handles reverse crossovers; enforces rank check on target adaptation | NumPy / SciPy |
| `bench_runner` | Impl-A | Frozen manifest, policy/arm list, latency repeats $R$, isolated-memory flag, multi-GPU launcher (`P in {1,2,4}`) | Paired latency records + **isolated-process** peak memory records + `gpu_ledger.csv` | Structured dicts -> DataFrame | ms, GiB, MHz, °C, W, GPU-s | Paired interleaved runs for **latency only**; fresh isolated subprocess per arm for **peak memory**; bills all $P$ GPUs in `gpu_ledger.csv` | All runtime modules, `torch.distributed`, `pynvml`/`nvidia-smi` |
| `result_export` | Impl-A + Impl-B | Raw runner outputs + environment/resource manifests | Versioned `results.csv`, `memory_isolated.csv`, `env_manifest.json`, `gpu_ledger.csv` | Flat tabular schemas (Section 2.5) | See schema | Enforces join keys (`env_id, resource_id, trace_id, trace_sha256`); verifies zero missing columns and zero split leakage | Pandas / CSV |
| `custom_copy_kernel` *(Conditional)* | Impl-A | Same as `layout_compact` | Same as `layout_compact` | Same as `layout_compact` | ms, GB/s | **Built ONLY if gate triggers:** `ncu` shows library gather $< 60\%$ measured STREAM D2D DRAM BW **and** copy $> 15\%$ of segment time | CUDA C++ / PyTorch extension |

### 2.4 Minimal Immutable Trace Manifest & Synthetic Example

Every trace belongs to one immutable manifest (`manifest_v1.json`) keyed by `(trace_id, trace_sha256)`. All horizon prefixes $H \in \{1, 2, 4, 8, 16, 32, 64\}$ of a trace family share the **same** `split` (`dev`, `cal`, or `held_out`); `trace_io` aborts if any `trace_id` or family appears in two splits.

```json
// [SYNTHETIC EXAMPLE — NOT MEASURED] fixtures/trace_dev_b2_l8k_r25.json
{
  "schema_version": "1.2",
  "trace_id": "dev_b2_l8k_r25_scattered_fam01",
  "family_id": "fam01_b2_l8k_r25_scattered",
  "split": "dev",
  "rng_seed": 20261122,
  "dtype": "float16",
  "kv_layout": "NHD_tuple",
  "page_size": 16,
  "num_qo_heads": 32,
  "num_kv_heads": 8,
  "head_dim": 128,
  "batch_size": 2,
  "horizon_grid_H": [1, 2, 4, 8, 16, 32, 64],
  "observation_order": "append_before_query",
  "eviction_pattern": "scattered",
  "retention_target": 0.25,
  "events": [
    {
      "event_step": 0,
      "coordinate_system": "immutable_token_id",
      "seq_orig_lens": [8192, 6144],
      "survivor_counts": [2048, 1536],
      "survivor_token_ids_npz_key": "ev0_surv_token_ids",
      "logical_pos_npz_key": "ev0_log_pos",
      "initial_page_permutation_npz_key": "ev0_phys_pages"
    }
  ],
  "append_schedule": {
    "max_steps": 64,
    "tokens_per_seq_per_step": 1,
    "query_logical_pos_start": [8192, 6144]
  },
  "payload_mode": "seed_reconstruct_or_materialized",
  "trace_sha256": "e3b0c44298fc1c149afbf4c8996fb924..."
}
```
*(Every production manifest for an $H=64$ experiment MUST supply `max_steps >= 64` deterministic append steps.)*

### 2.5 Minimal Result Row Schemas & Synthetic Example

We strictly separate **paired latency trials** (`results.csv`) from **isolated-process peak-memory measurements** (`memory_isolated.csv`). Joins MUST use the full composite key **`(env_id, resource_id, trace_id, trace_sha256, arm, H)`** so many latency repeats join **N:1** onto one validated isolated capacity record for that exact `(arm, H)`; `result_export` MUST reject any many-to-many or mixed-horizon join.

```json
// [SYNTHETIC EXAMPLE — NOT MEASURED] One row of results.csv (split matches trace manifest: "dev")
{
  "schema_version": "1.2",
  "run_id": "20261125_rtx4090_dev01",
  "env_id": "env_csie_4090_fi075_cu124",
  "resource_id": "csie_node0_gpu0",
  "git_sha": "a1b2c3d",
  "gpu_name": "NVIDIA GeForce RTX 4090",
  "sm_arch": "sm_89",
  "num_resources_P": 1,
  "backend": "flashinfer_fa2",
  "kernel_names_dispatched": "BatchPrefillWithPagedKVCacheKernel_fa2_MaskNone",
  "trace_id": "dev_b2_l8k_r25_scattered_fam01",
  "trace_sha256": "e3b0c44298fc1c149afbf4c8996fb924...",
  "split": "dev",
  "timing_scope": "per_segment",
  "B": 2, "L_orig_max": 8192, "r": 0.25, "pattern": "scattered", "H": 16,
  "M_budget_gib": 1.0,
  "budget_definition": "incremental_kv_harness_bytes",
  "arm": "compact",
  "pair_idx": 3,
  "arm_order": "masked_first",
  "feasible": true,
  "budget_rejection_type": "none",
  "t_index_ms": 0.014,
  "t_copy_ms": 0.185,
  "t_mask_build_ms": 0.000,
  "t_mask_pack_ms": 0.000,
  "t_init_plan_ms": 0.042,
  "t_init_maint_total_ms": 0.241,
  "t_append_sum_ms": 0.064,
  "t_step_mask_upd_sum_ms": 0.000,
  "t_replan_sum_ms": 0.310,
  "t_attn_cuda_sum_ms": 1.120,
  "t_coord_ms": 0.000,
  "t_ctrl_ms": 0.018,
  "C_cal_s": 0.000,
  "t_segment_cuda_ms": 1.735,
  "t_segment_host_wall_ms": 1.812,
  "max_abs_err_vs_oracle": 0.00041,
  "max_rel_err_vs_oracle": 0.00031,
  "has_nan_inf": false,
  "sm_clock_mhz": 2520,
  "mem_clock_mhz": 10501,
  "gpu_temp_c": 61,
  "power_w": 185.2,
  "gpu_context_s": 0.84
}
```

Companion `memory_isolated.csv` records (one fresh subprocess per unique key `(env_id, resource_id, trace_id, trace_sha256, arm, H)`, with optional `replicate_id` aggregated to one validated estimate before joining): `run_id, env_id, resource_id, trace_id, trace_sha256, arm, H, replicate_id, baseline_alloc_gib, baseline_reserved_gib, peak_alloc_gib, peak_reserved_gib, nvml_process_peak_gib, scratch_planes_coexist_bool, device_oom_bool, sim_budget_exceeded_bool`.

### 2.6 GPU Work Decomposition, Tuple KV Layout, Memory Traffic, and Synchronization

#### Tuple KV-Cache Layout (Resolves 5D K/V Axis Separation)
We standardize on **FlashInfer's documented tuple layout** `paged_kv_cache = (k_pool, v_pool)` with `kv_layout="NHD"`:
- `k_pool.shape == (max_pages, page_size, H_kv, d)` (`float16`, contiguous)
- `v_pool.shape == (max_pages, page_size, H_kv, d)` (`float16`, contiguous)
- **Why tuple layout instead of 5D `[max_pages, 2, page_size, H_kv, d]`:** In the 5D layout, axis `1` (K vs. V) separates `page` (axis `0`) from `slot_in_page` (axis `2`), so reshaping to flat token rows would corrupt data across K/V planes. In the tuple layout, `k_pool.view(max_pages * page_size, H_kv, d)` and `v_pool.view(max_pages * page_size, H_kv, d)` are **strict zero-copy contiguous views** indexed directly by `phys_slot = page_id * page_size + slot_in_page`. (If any unified 5D buffer is ever tested, it MUST index explicit 3D coordinates `(page_id, kv_plane, slot_in_page)`—never a flat reshape.)

#### Parallel Work Decomposition, Two-Stage Address Translation, and Scratch Accounting (Compact Path)
1. **Per-arm token-ID resolution & source/destination page-table translation (`t_index_ms`, always timed):**
   - **Rule 1 (Repeated-eviction coordinate separation):** Each eviction event specifies survivors by immutable `(request_b, token_id)` (never raw physical slots). Before translating through a page table, each arm resolves `(request_b, token_id) -> current_slot` using its own live `slot_to_token_id` map. *(Example: after Round 1 keeps IDs `[0, 2, 5]`, `token_id=5` lives at `current_slot=2` in Compact and `current_slot=5` in Masked; a Round 2 eviction keeping ID `5` MUST look up slot `2` in Compact and slot `5` in Masked.)*
   - **Rule 2 (Both source AND destination page-table translation):** Both source slots (`src_slot`) and compacted destination slots (`dst_slot = 0 .. L_kept[b] - 1`) MUST be translated through their respective page tables:
     `src_phys = src_pages[b, src_slot // P] * P + (src_slot % P)` and `dst_phys = dst_pages[b, dst_slot // P] * P + (dst_slot % P)`.
   - **Why a single global destination prefix is invalid for ragged batches:** For `page_size=16` and ragged retained lengths `[5, 16, 21, 1]`, tight token packing starts at `[0, 5, 21, 42]`, whereas whole-page allocations start at physical slots `[0, 16, 32, 64]` (even before reserving append pages). Writing into a global prefix `[0..43)` would corrupt request 1..3.
2. **Baseline library payload gather (`t_copy_ms`) & exact scratch lifetime accounting:**
   - **Per-request consecutive-page slice:** For any request `b` whose destination pages in `dst_page_table` are physically consecutive starting at `p0 = dst_pages[b, 0]`, gather directly into its exact physical slice via **`torch.index_select(k_src_flat, 0, src_phys_b, out=k_dst_flat[p0*P : p0*P + L_kept[b]])`** (and identically for `v_dst_flat`). A single global `out=k_dst_flat[:N_kept]` call is valid **ONLY** when an explicit assertion confirms `dst_phys == torch.arange(N_kept)`.
   - **Non-consecutive destination pages (general scatter):** When destination pages are non-consecutive across a batch, scatter via physical destination slots `k_dst_flat[dst_phys] = k_src_flat[src_phys]` (followed by `v_dst_flat[dst_phys] = v_src_flat[src_phys]`). Because PyTorch advanced indexing materializes a temporary buffer of size $N_{\text{kept}} \cdot H_{kv} \cdot d \cdot 2\text{ B} = \frac{1}{2} N_{\text{kept}} S_{\text{tok}}$ per plane, `memory_isolated.csv` explicitly measures whether the K and V scratch buffers **coexist** (peak scratch $= N_{\text{kept}} S_{\text{tok}}$) or release sequentially between planes (peak scratch $= \frac{1}{2} N_{\text{kept}} S_{\text{tok}}$).
   - **CUB `DeviceSelect::Flagged`** is NOT used for pre-sorted `survivor_token_ids`; it is timed separately ONLY as a component ablation when upstream eviction emits a boolean keep-mask.
3. **Conditional Custom Tiled CUDA Kernel (ONLY if `E4` profiling gate triggers):**
   - **Grid:** `(N_kept, 2)` — one CTA per `(surviving_token_idx, plane in {K, V})`.
   - **Block:** `256` threads (8 warps): warp $w \in [0, 7]$ owns KV head $h_{kv}=w$; thread $t \in [0, 31]$ moves 4 FP16 elements (`float2`, 8 bytes) along $d=128$ (256 bytes per warp).
   - **Write ownership:** Strictly bijective—each CTA writes exclusively to `(dst_page[s], dst_offset[s], h_kv=0..7, d=0..127)` in `k_dst` or `v_dst`. Zero atomics, zero inter-CTA sync.
   - *(Note: Actual coalescing efficiency, sector counts, and DRAM bandwidth saturation are NOT asserted a priori—they will be reported from `ncu` DRAM read/write bytes and sector metrics in `E4`.)*

#### Device Memory (DRAM) Traffic & Per-Step Maintenance Accounting
Let $S_{\text{tok}} = 2 \cdot H_{kv} \cdot d \cdot 2\text{ B} = 4096\text{ B}$ (4 KiB/token at $H_{kv}=8, d=128$, FP16), $N_{\text{orig}} = \sum_b L_{\text{orig}, b}$, $N_{\text{kept}} = \sum_b L_{\text{kept}, b}$:
- **Compact initial maintenance:**
  - Index translation (`t_index_ms`): reads `surv_ids` + `src_page_table`, writes `src_phys` ($\approx 8 N_{\text{kept}}$ B).
  - Payload gather (`t_copy_ms`): $2 \cdot N_{\text{kept}} \cdot S_{\text{tok}}$ B (read + write K and V; plus $2 \cdot N_{\text{kept}} \cdot S_{\text{tok}}$ extra if advanced-indexing scratch is used).
  - Metadata update + initial `plan()` (`t_init_plan_ms`).
- **Masked initial maintenance:**
  - Boolean mask build (`t_mask_build_ms`): $\approx N_{\text{orig}}$ B write.
  - Optional bit-packing (`t_mask_pack_ms`): $\approx N_{\text{orig}} + \lceil N_{\text{orig}}/8 \rceil$ B (either explicit or internal inside `plan()`).
  - Initial `plan()` (`t_init_plan_ms`).
- **Per-step maintenance (executed and timed at every step $t = 1 \dots H$):**
  - **Append (`t_append_sum_ms`):** Write 1 new $(K_t, V_t)$ token per sequence ($B \cdot S_{\text{tok}}$ B) at `L_kept + t - 1` (Compact) or `L_orig + t - 1` (Masked), allocating/linking a new page when crossing a 16-token boundary.
  - **Mask update (`t_step_mask_upd_sum_ms`):** Masked arm extends/sets the new token's mask bit to `True` (and re-packs if using pre-packed mask); Compact arm is `0`.
  - **Re-planning (`t_replan_sum_ms`):** Both arms update `paged_kv_last_page_len` (and `paged_kv_indptr`/`indices` on page boundary) and call `wrapper.plan(...)` as required by the growing KV length at step $t$.
- **Per-step attention DRAM read (step $t$):**
  - Compact theoretical minimum KV read: $(N_{\text{kept}} + B \cdot t) \cdot S_{\text{tok}}$ B.
  - Masked theoretical KV read (without tile skipping): $(N_{\text{orig}} + B \cdot t) \cdot S_{\text{tok}} + \lceil(N_{\text{orig}}+B \cdot t)/8\rceil$ B. Actual bytes read on both arms will be verified via `ncu` `dram__bytes_read.sum` in `E4`.

---

## Section 3: Correctness Contract and Blocking Pilot

### 3.1 Equivalence Invariant & FlashInfer API Contract

**Strict Equivalence Invariant:** Both paths consume bit-identical `Q`, `K`, `V`, `survivor_ids`, `logical_pos`, query sequences, and append payloads; preserve relative token order, original logical positions (zero re-RoPE), and contiguous GQA grouping (`kv_head = qo_head // (num_qo_heads // num_kv_heads)`, where `32 // 8 = 4`).

**Exact FlashInfer Invocation Contract (`[Primary Source Verified]` against `docs.flashinfer.ai` v0.7.5.post1 & `prefill.py@b4989647`; actual installed wheel verified in `E0`):**

```python
# 1. Constructor (NEVER pass causal or pos_encoding_mode here!)
workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
    workspace_buffer,
    kv_layout="NHD",
    backend="fa2",
)

# 2. Plan (passes causal=False and pos_encoding_mode="NONE" explicitly)
wrapper.plan(
    qo_indptr=qo_indptr,                         # int32, [B + 1] = [0, 1, ..., B]
    paged_kv_indptr=paged_kv_indptr,             # int32, [B + 1]
    paged_kv_indices=paged_kv_indices,           # int32, [paged_kv_indptr[-1]]
    paged_kv_last_page_len=paged_kv_last_page_len,  # int32, [B], in [1, page_size]
    num_qo_heads=32,
    num_kv_heads=8,
    head_dim_qk=128,
    page_size=16,
    custom_mask=custom_mask_bool,                # Masked arm (boolean-first); None for Compact
    packed_custom_mask=None,                     # Enabled ONLY after passing non-byte-aligned equivalence test
    causal=False,
    pos_encoding_mode="NONE",
    q_data_type=torch.float16,
    kv_data_type=torch.float16,
)

# 3. Run using documented tuple KV layout (k_pool, v_pool)
out = wrapper.run(q_step, (k_pool, v_pool))      # q_step: [B, 32, 128] fp16 -> out: [B, 32, 128] fp16
```

**Critical Backend & Mask Rules:**
1. **Same Backend, Not "Same Kernel":** Both arms use `BatchPrefillWithPagedKVCacheWrapper(..., backend="fa2")`. Because `MaskMode.NONE` (Compact) and `MaskMode.CUSTOM` (Masked) dispatch distinct template instantiations inside FA2, we NEVER claim "identical kernel"—we label the primary comparison **same-backend (`backend="fa2"`)** and log the exact dispatched CUDA kernel names from `nsys`/`ncu` into `kernel_names_dispatched`. (Optional secondary comparison with `BatchDecodeWithPagedKVCacheWrapper` for Compact is strictly separated in `E5` and labeled *best-backend comparison*.)
2. **Boolean-First Mask Validation:** On every GPU, validate **boolean `custom_mask`** first (`True` = visible/attend, `False` = mask out; flattened 1D ragged row-major `(q_idx, kv_slot)`). Enable explicit pre-packed `packed_custom_mask` (using `segment_packbits(..., bitorder="little")`, NOT the default `"big"`!) **only after** `packed_custom_mask` matches `custom_mask` on `unequal_batch_non_mult8` ($B=4$, `kv_len_0 % 8 != 0`). If `packed_custom_mask` exhibits an indptr/alignment mismatch on the installed wheel while boolean `custom_mask` passes, **boolean `custom_mask` is completely sufficient for the core study** with its internal packing time charged inside `t_init_plan_ms` / `t_replan_sum_ms`.
3. **Documentary vs. Hardware Status:** Documentary support (`v0.7.5.post1` + `prefill.py@b4989647`) is verified; actual wheel execution on CSIE RTX 4090 (SM89), CSIE RTX 3090 (SM86), and RTX 5070 Ti Laptop (SM120 Linux/WSL) is **UNCONFIRMED until `E0` passes**.

### 3.2 Manual Worked Example (Zero Q/K, Scalar V)

**Setup:** $B=1$, original slots `0..5` ($L_{\text{orig}} = 6$), `logical_pos = [0, 1, 2, 3, 4, 5]`, `survivor_ids = [0, 2, 5]`, query at `q_logical_pos = 5`, $Q = \mathbf{0}$, $K = \mathbf{0}$, scalar $V = [1, 9, 4, 9, 9, 10]$ (channel 0 of `d=128`, zeros elsewhere).
- **Compact:** Gather `[0, 2, 5]` -> contiguous slots `[0, 1, 2]`, $V_{\text{compact}} = [1, 4, 10]$, logits $[0, 0, 0]$, softmax $[\frac{1}{3}, \frac{1}{3}, \frac{1}{3}] \implies O = \frac{1+4+10}{3} = \mathbf{5.0}$.
- **Masked:** Slots `0..5` untouched, $V_{\text{masked}} = [1, 9, 4, 9, 9, 10]$, explicit mask `is_alive(j) & (logical_pos[j] <= 5)` $= [\texttt{T}, \texttt{F}, \texttt{T}, \texttt{F}, \texttt{F}, \texttt{T}]$ (little-endian packed byte: $2^0 + 2^2 + 2^5 = 37 = \texttt{0x25}$), logits $[0, -\infty, 0, -\infty, -\infty, 0]$, softmax $[\frac{1}{3}, 0, \frac{1}{3}, 0, 0, \frac{1}{3}] \implies O = \mathbf{5.0}$.

### 3.3 Non-Zero Q/K Diagnostic Test (Binary16-Safe, Detects Double-RoPE & GQA Mis-mapping)

**Executable production-shape fixture** (`B=1, H_q=32, H_kv=8, G=4, d=128, page_size=16, L_orig=4`, `logical_pos=[0, 1, 2, 3]`, `survivor_ids=[0, 2]`, `q_logical_pos=3`, FP16; rescaled so IEEE binary16 rounding stays strictly $< 10^{-3}$ across all 8 GQA groups):
- **$Q$:** For every $h_q \in [0, 31]$, $Q[h_q, 0] = 4.0$, $Q[h_q, 1:128] = 0.0$.
- **$K$:** For every $h_{kv} \in [0, 7]$:
  - Slot `0` (alive): $K[0, h_{kv}, :] = \mathbf{0}$.
  - Slot `1` (evicted poison): $K[1, h_{kv}, 0] = 16.0$, $V[1, h_{kv}, 0] = 64.0$ (exposes mask leakage).
  - Slot `2` (alive): $K[2, h_{kv}, 0] = 4.0$, $K[2, h_{kv}, 1:128] = 0.0$.
  - Slot `3` (evicted poison): $K[3, h_{kv}, 0] = 16.0$, $V[3, h_{kv}, 0] = -64.0$.
- **$V$ (rescaled for binary16 precision):** For each $h_{kv} \in [0, 7]$, let $g = h_{kv} + 1 \in \{1, \dots, 8\}$:
  - Slot `0` (alive): $V[0, h_{kv}, 0] = 0.0$, $V[0, h_{kv}, 1] = 0.25 \cdot g$, rest `0.0`.
  - Slot `2` (alive): $V[2, h_{kv}, 0] = 0.5 \cdot g$, $V[2, h_{kv}, 1] = 0.25 \cdot g$, rest `0.0`.
- **CPU-Verified Exact FP64 & Nearest Binary16 Targets:**
  - Scaled logits: $s_0 = 0.0$, $s_2 = 16 / \sqrt{128} = \sqrt{2} \approx 1.4142135624 \implies p_2 = \sigma(\sqrt{2}) = \mathbf{0.8044296825}$.
  - For query head $h_q$ with group $g(h_q) = \lfloor h_q / 4 \rfloor + 1$:
    $$O_{\text{ref}}[h_q, 0] = 0.5 \cdot g \cdot p_2 \in [0.402215,\; 3.217719], \qquad O_{\text{ref}}[h_q, 1] = 0.25 \cdot g \in [0.25,\; 2.00]$$
  - **IEEE binary16 rounding check (verified in Python):** Across all $g \in \{1..8\}$, the maximum nearest-binary16 rounding error is `0.0009219` (at $g=8$: `3.21771873` -> `3.21679688`, relative error `0.0002865`), safely inside `atol=2e-3, rtol=2e-3`.
- **Mandatory Fault-Injection Negative Tests (MUST FAIL):**
  1. *Forced Second RoPE:* Run the exact same fixture with `pos_encoding_mode="ROPE_LLAMA"` -> at $\Delta\text{pos}=1$, $g=1$ shifts by `0.0611` and $g=8$ by `0.4887` ($> 30\times$–$240\times$ tolerance) -> **assert test fails**.
  2. *Deliberate GQA Strided-Head Bug:* Map `h_q % 8` instead of `h_q // 4` -> shifts channel 1 by $\ge 0.25$ and channel 0 by $\ge 0.402$ -> **assert test fails**.

### 3.4 Acceptance Criteria, Tolerances, and Edge-Case Contract

1. **Exact Copy & Per-Arm Integer Metadata:** `torch.equal(k_dst_kept, k_ref_kept)` and `torch.equal(v_dst_kept, v_ref_kept)` MUST be **bit-exact** (0 ULP). Semantic `token_id` and `logical_pos` lists MUST match across arms and against the oracle; physical metadata (`paged_kv_indptr`, `paged_kv_last_page_len`) MUST match a **per-arm expected table** (e.g., for 6 original entries and 3 survivors, `last_page_len` is `6` in Masked and `3` in Compact).
2. **Scale-Aware Numerical Tolerance (Justified per Dtype):** Because FP16 has $\epsilon_{\text{FP16}} = 2^{-10} \approx 9.77 \times 10^{-4}$ while BF16 (native Qwen3-8B) has $\epsilon_{\text{BF16}} = 2^{-7} \approx 7.81 \times 10^{-3}$ (verified `max_abs=0.007039` on the Section 3.3 fixture), GPU outputs are checked via `tolerances_for_dtype(dtype)` in `src/contracts.py`: **`float16` uses `rtol=2e-3, atol=2e-3`** and **`bfloat16` uses `rtol=1.5e-2, atol=1.5e-2`** against the FP64 CPU oracle AND cross-path (`Compact` vs. `Masked`), with **zero NaN/Inf**. `max_abs_err` and `max_rel_err` are logged as diagnostics (never an unscaled absolute-only cap on arbitrary-magnitude fixtures).
3. **Mandatory Edge Cases (All 9 Tests in `pilot_tiny_v1.npz`):**
   - **Permuted Physical Pages with Sentinels:** $\ge 2$ physically permuted pages (e.g., logical page `0` -> physical page `3`, logical page `1` -> physical page `1`) storing unique bit-identifiable sentinel values per `(kv_plane, phys_page, slot_offset, head)`. Asserts bit-exact K/V copy and exact per-arm metadata across the page boundary.
   - **Partial Last Page:** $L_{\text{kept}} \bmod 16 \in \{1, 7, 15\}$ and $L_{\text{orig}} \bmod 16 \in \{1, 7, 15\}$.
   - **Unequal Batch, Non-Multiple-of-8 & Ragged Destination Padding (Strengthened in v1.2):** $B=4$ with `L_orig = [17, 33, 64, 19]`, `L_kept = [5, 16, 21, 1]`, explicit padding sentinels in unused page tail slots, and reserved append pages (verifying destination pages start at `[0, 16, 32, 64]+append_pad`, NOT `[0, 5, 21, 42]`). Validates boolean `custom_mask` first, and checks optional `packed_custom_mask` equivalence.
   - **Observation-Time & Zero-Survivor Transition:** Every trace explicitly declares `observation_order` (`query_before_append` or `append_before_query`). Visibility is checked **at query time** (never via a stale post-eviction flag):
     - *Case A (`query_before_append`, 0 visible tokens):* Both adapters and the CPU oracle short-circuit that sequence to $O[b] = \mathbf{0}$ (zero NaN) and increment `empty_query_steps`.
     - *Case B (after first visible append):* Sequence now has 1 visible token; attention output MUST equal that token's exact `V` vector (within FP16 tolerance).
     - *Case C (mixed batch):* `seq 0` starts with 0 survivors and transitions to 1 visible token after append while `seq 1` has 12 survivors throughout.
   - **Append Crossing Page Boundaries:** $H=8$ appends crossing a 16-token page boundary; verifies both arms match FP64 oracle at every step $t=1..8$.
   - **Repeated Eviction with Divergent ID/Pos/Slot/Page (Strengthened in v1.2):** `evict_1 -> append -> evict_2 -> append` constructed so that `token_id`, `logical_pos`, `current_slot`, and `page_id` all differ across arms in Round 2 (e.g., `token_id=5` at compact slot `2` vs. masked slot `5`), verifying bit-exact K/V bytes and original `logical_pos`.
   - **Deliberate Fault-Injection Negative Tests:** Wrong GQA mapping and forced `ROPE_LLAMA` MUST fail assertion.

### 3.5 Blocking Pilot (`E0`) Sub-Budgets, Gates, and Scoped Fallbacks

**`E0` Total Budget: `1.50 GPU-hours`**, split cleanly into:
- `1.00 GPU-hr`: environment/driver/FlashInfer wheel setup, JIT warm-up, and target smoke checks (CSIE RTX 3090 + Laptop RTX 5070 Ti).
- `0.50 GPU-hr`: reference RTX 4090 blocking pilot (all 9 correctness tests + 2 large corners for memory/time forecasting).

**Four Blocking Gates Before Sweep Release:**
- **Gate P1 (Correctness & Fault Sensitivity):** 100% pass on all 9 fixture tests (including permuted-page sentinels, ragged destination page-table padding, repeated-eviction per-arm ID lookup, zero-survivor transition, and both negative fault-injection tests failing as designed).
- **Gate P2 (Boolean Mask Compatibility):** `BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")` executes boolean `custom_mask` accurately on reference RTX 4090 (pre-packed `packed_custom_mask` is an optional optimization enabled ONLY if it passes `unequal_batch_non_mult8`).
  - *Scoped fallback:* If a conditional target (e.g., 5070 Ti Laptop) fails FlashInfer, drop **only that device** and narrow portability claims (CSIE 4090 + 3090 still support cross-GPU portability + multi-GPU scaling). Only if the reference RTX 4090 itself has no working masked path do we stop and pivot to an identical-payload movement study.
- **Gate P3 (Isolated Memory Envelope):** Isolated subprocess measurement on the largest common workload fits target VRAM with $\ge 15\%$ headroom.
- **Gate P4 (Unified Core Budget Forecast):** Extrapolated **core (`E0–E4`)** GPU-hours (billing elapsed time on every active GPU in multi-GPU runs) **$\le 6.75$ GPU-hours**, preserving the **`1.25` GPU-hour `E5` reserve** inside the **`8.00` GPU-hour hard aggregate cap**. If the core forecast exceeds `6.75` GPU-hours, prune the sweep matrix per Section 5.4 before releasing `E1`.

---

## Section 4: Cost-Aware Controller, Isolated Memory Accounting, and Comparators

### 4.1 Total Cost Model (Including Per-Step Maintenance) & Peak Memory Formulation

For horizon $H \ge 1$ and layout $S \in \{\text{compact}, \text{masked}\}$, the controller models **initial post-eviction maintenance**, **per-step layout maintenance**, **per-step attention**, and **controller overhead** once:

$$\widehat{T}(S, H) = \widehat{M}_0(S) + \sum_{t=1}^{H} \Big(\underbrace{\widehat{T}_{\text{append}}(S, t) + \widehat{T}_{\text{mask\_upd}}(S, t) + \widehat{T}_{\text{replan}}(S, t)}_{\widehat{m}_{\text{step}}(S, t)} + \widehat{A}(S, t)\Big) + T_{\text{ctrl}}$$

over the **memory-feasible set** $\mathcal{F} = \{ S \in \{\text{compact}, \text{masked}\} \mid \widehat{M}_{\text{peak}}(S, H) \le M_{\text{budget}} \}$.

**Peak Memory Model (Explicitly Accounting for Page Rounding, Append Capacity, and Gather Scratch):**
Define page-rounded physical token capacity $R(L) = \lceil L / P \rceil \cdot P$ per sequence ($P=16$). For a batch with sequence lengths $\{L_{\text{orig}, b}\}$ and $\{L_{\text{kept}, b}\}$:
$$M_{\text{KV\_old}} = \sum_{b=0}^{B-1} R(L_{\text{orig}, b}) \cdot S_{\text{tok}}, \qquad M_{\text{KV\_new}} = \sum_{b=0}^{B-1} R(L_{\text{kept}, b} + H) \cdot S_{\text{tok}}, \qquad M_{\text{KV\_old+app}} = \sum_{b=0}^{B-1} R(L_{\text{orig}, b} + H) \cdot S_{\text{tok}}$$
$$\widehat{M}_{\text{peak}}(\text{masked}, H) = M_{\text{KV\_old+app}} + M_{\text{mask\_bool}}(H) + M_{\text{mask\_pack}}(H) + M_{\text{ws}} + M_{\text{Q/O/meta}} + M_{\text{alloc\_slack}}$$
$$\widehat{M}_{\text{peak}}(\text{compact}, H) = M_{\text{KV\_old}} + M_{\text{KV\_new}} + M_{\text{idx}} + M_{\text{gather\_scratch}} + M_{\text{ws}} + M_{\text{Q/O/meta}} + M_{\text{alloc\_slack}}$$
*(where $M_{\text{gather\_scratch}} = 0$ for per-request consecutive-page `torch.index_select(..., out=...)`, $= \frac{1}{2} N_{\text{kept}} S_{\text{tok}}$ if ragged K and V temporaries are released sequentially per plane, and $= N_{\text{kept}} S_{\text{tok}}$ if K and V temporaries coexist—measured explicitly via `scratch_planes_coexist_bool` in `memory_isolated.csv`; $M_{\text{budget}}$ is defined as **incremental KV-harness bytes** above baseline PyTorch/CUDA context overhead, and simulated budget rejections are tagged separately from actual device OOMs).*

**Physical Memory Release Lifecycle:**
1. During out-of-place compaction, both `src` ($M_{\text{KV\_old}}$) and `dst` ($M_{\text{KV\_new}}$) are live simultaneously -> peak spikes above Masked by $\approx M_{\text{KV\_new}} + M_{\text{gather\_scratch}}$.
2. Only after the copy finishes and old page references are released back to the pool (or freed in an isolated allocator) does steady-state live memory drop to $M_{\text{KV\_new}}$. In PyTorch, `memory_allocated()` drops immediately while `memory_reserved()` stays cached unless reclaimed.
3. Masked eviction flips mask bits to `False` and frees **zero** physical pages.

### 4.2 Full-Curve Comparison, Cumulative Crossover Brackets, and Multi-Crossing Handling

The controller ALWAYS chooses the winner at integer $H$ by comparing the **full cumulative curves** $\widehat{T}(\text{compact}, H)$ and $\widehat{T}(\text{masked}, H)$. For diagnostic crossover reporting over a grid of feasible horizons $\mathcal{H} = \{1, 2, \dots, H_{\max}\}$, define the cumulative difference $\Delta \widehat{T}(h) = \widehat{T}(\text{masked}, h) - \widehat{T}(\text{compact}, h)$ (in **ms**, with segment noise threshold `noise_seg_ms` in **ms** and optional constant-step diagnostic threshold `noise_step_ms` in **ms/step**):

1. **Cumulative-Sign Crossover Brackets (Primary Diagnostic — Handles Variable Step Costs & Multiple Crossings):** Scan consecutive feasible integer horizons $(h_i, h_{i+1})$ in $\mathcal{H}$. Every pair where $\Delta \widehat{T}(h_i)$ and $\Delta \widehat{T}(h_{i+1})$ have opposite resolved signs (outside `±noise_seg_ms`), or where $\Delta \widehat{T}(h_i)$ crosses zero at $h_i$, emits an explicit crossover bracket `(h_i, h_{i+1}, direction)`. This captures standard crossings, reverse crossings, **and multiple crossings** (e.g., initial compact penalty `3 ms` with step diffs `+6, -10, +10 ms` gives cumulative `+3, -7, +3 ms` -> reports BOTH brackets `(1, 2, compact_to_masked)` and `(2, 3, masked_to_compact)`).
2. **Constant-Step Scalar Ratio (Secondary Approximation Only):** Reserved strictly when per-step differences $\Delta_{\text{step}}(t)$ are constant across $t$ and $|\Delta_{\text{step}}| > \texttt{noise\_step\_ms}$: $H^*_{\text{const}} = \Delta M_0 / \Delta_{\text{step}}$ (standard when $\Delta M_0 > 0, \Delta_{\text{step}} > 0$; reverse when $\Delta M_0 < 0, \Delta_{\text{step}} < 0$).
3. **Latency Tie / Within `noise_seg_ms`:** Deterministic tie-breaker selects the **lower predicted peak-memory arm** (typically `masked`).
4. **Budget Infeasibility:** If only one arm fits $M_{\text{budget}}$, select it; if neither fits, emit `INFEASIBLE`.

### 4.3 Decision Pseudocode & Mandatory Controller Regression Tests

```python
def find_cumulative_brackets(H_grid, delta_T_by_H, noise_seg_ms):
    """Detect all standard, reverse, and multi-crossing brackets from cumulative curves."""
    brackets = []
    prev_h, prev_sign = None, 0
    for h in H_grid:
        d = delta_T_by_H[h]  # T_masked(h) - T_compact(h), in ms
        if abs(d) <= noise_seg_ms:
            continue
        sign = 1 if d > 0 else -1  # +1: compact faster; -1: masked faster
        if prev_sign != 0 and sign != prev_sign:
            direction = "masked_to_compact" if sign > 0 else "compact_to_masked"
            brackets.append((prev_h, h, direction))
        prev_h, prev_sign = h, sign
    return brackets

def select_layout(cfg, params, M_budget_gib, noise_seg_ms, noise_step_ms=None):
    # 1. Peak memory feasibility check (includes page rounding, append cap, workspace, measured scratch)
    peak_masked  = predict_peak_mem_gib("masked",  cfg, params)
    peak_compact = predict_peak_mem_gib("compact", cfg, params)

    feasible = []
    if peak_masked  <= M_budget_gib: feasible.append("masked")
    if peak_compact <= M_budget_gib: feasible.append("compact")

    if not feasible:
        return Decision(path="infeasible", brackets=[], H_star_const=None,
                        T_pred=None, peak_gib=min(peak_masked, peak_compact))
    if len(feasible) == 1:
        s = feasible[0]
        return Decision(path=s, brackets=[], H_star_const=None,
                        T_pred=predict_total_curve_ms(s, cfg.H, cfg, params),
                        peak_gib=(peak_masked if s == "masked" else peak_compact))

    # 2. Evaluate full cumulative curves over feasible grid up to cfg.H_max
    H_grid = [h for h in range(1, max(cfg.H, cfg.H_max) + 1)
              if predict_peak_mem_gib("masked", cfg.at_H(h), params) <= M_budget_gib
              and predict_peak_mem_gib("compact", cfg.at_H(h), params) <= M_budget_gib]
    delta_T = {h: predict_total_curve_ms("masked", h, cfg, params)
                 - predict_total_curve_ms("compact", h, cfg, params) for h in H_grid}
    brackets = find_cumulative_brackets(H_grid, delta_T, noise_seg_ms)

    # Optional constant-step scalar approximation (ms / (ms/step))
    H_star_const = None
    if cfg.is_constant_step_approx and noise_step_ms is not None:
        dM0 = predict_init_maint_ms("compact", cfg, params) - predict_init_maint_ms("masked", cfg, params)
        d_step = predict_const_step_delta_ms(cfg, params)
        if abs(d_step) > noise_step_ms and (dM0 * d_step > 0):
            H_star_const = dM0 / d_step

    # 3. Select winner at queried integer cfg.H; tie within noise_seg_ms -> lower predicted peak memory
    T_c = predict_total_curve_ms("compact", cfg.H, cfg, params)
    T_m = predict_total_curve_ms("masked",  cfg.H, cfg, params)
    if abs(T_m - T_c) <= noise_seg_ms:
        tie_path = "masked" if peak_masked <= peak_compact else "compact"
        return Decision(path=tie_path, brackets=brackets, H_star_const=H_star_const,
                        T_pred=(T_m if tie_path == "masked" else T_c),
                        peak_gib=min(peak_masked, peak_compact))
    if T_c < T_m:
        return Decision(path="compact", brackets=brackets, H_star_const=H_star_const,
                        T_pred=T_c, peak_gib=peak_compact)
    return Decision(path="masked", brackets=brackets, H_star_const=H_star_const,
                    T_pred=T_m, peak_gib=peak_masked)
```

**Mandatory Unit Regression Tests for `cost_controller` (`Impl-B`):**
1. *Standard Crossover (`[HYPOTHETICAL — NOT MEASURED]`):* $B=4, L_{\text{orig}}=32768, r=0.25$ ($M_{\text{old}}=0.500\text{ GiB}, M_{\text{new}}=0.125\text{ GiB}, M_{\text{ws+slack}}=0.175\text{ GiB}$); $\widehat{M}_0(\text{compact})=0.68\text{ ms}, \widehat{M}_0(\text{masked})=0.12\text{ ms}$, constant per-step total $= 0.22\text{ ms}$ (Compact) vs. $0.58\text{ ms}$ (Masked), $T_{\text{ctrl}}=0.02\text{ ms}$, `noise_seg_ms=0.03`. Constant-step crossing $H^*_{\text{const}} = 0.56 / 0.36 = 1.5556$, bracket `(1, 2, "masked_to_compact")`; under $M_{\text{budget}}=2.0\text{ GiB}$, Masked wins at $H=1$ (`0.72` vs `0.92 ms`), Compact wins at $H \ge 2$ (`4.22` vs `9.42 ms` at $H=16$); under $M_{\text{budget}}=0.72\text{ GiB}$, Compact is infeasible (`0.800 > 0.72 GiB`) so Masked is forced even at $H=16$.
2. *Reverse Crossover Regression Case:* Set $\Delta M_0 = -2.0\text{ ms}$ and constant $\Delta_{\text{step}} = -0.5\text{ ms/step}$, `noise_seg_ms = 1e-6`, `peak_masked < peak_compact`. Assert `H_star_const == 4.0`, bracket `(3, 5, "compact_to_masked")`, `Compact` selected for $H \in \{1, 2, 3\}$, tie-break to `Masked` (lower peak memory) at $H = 4$, and `Masked` selected for $H \in \{5, 6, 8\}$.
3. *Multi-Crossing Variable-Step Regression Case (New in v1.2):* Set initial compact penalty $\Delta M_0 = +3.0\text{ ms}$ and variable masked-minus-compact step differences `[+6.0, -10.0, +10.0]` ms at $t=1, 2, 3$ -> cumulative $\Delta \widehat{T} = [+3.0, -7.0, +3.0]$ ms. Assert `find_cumulative_brackets` returns **both** brackets `[(1, 2, "compact_to_masked"), (2, 3, "masked_to_compact")]` and selects `Compact` at $H=1$, `Masked` at $H=2$, `Compact` at $H=3$.

### 4.4 Low-Rank Target Adaptation, Identifiability Check, Comparators, and Amortization

**Source Model (Frozen on RTX 4090 using 16 dev configs):**
Fitted via non-negative ridge regression separately for four components: initial maintenance $\widehat{M}_0(\text{compact})$, $\widehat{M}_0(\text{masked})$, and per-step total (step maintenance + attention) $\widehat{S}_{\text{step}}(\text{compact}, t)$, $\widehat{S}_{\text{step}}(\text{masked}, t)$ as linear functions of DRAM bytes moved/read, scatter indicator, and batch size $B$.

**Low-Rank 4-Configuration Target Adaptation (Resolves Identifiability):**
Four target configurations have feature design-matrix rank $\le 4$ regardless of repetition count. Therefore, on each target GPU (RTX 3090, RTX 5070 Ti), we NEVER refit all raw source coefficients independently. Instead, we freeze the RTX 4090 feature ratios and fit only **2 parameters per component** (a multiplicative hardware-throughput scale $s_k > 0$ and an additive launch/dispatch intercept shift $\delta_k$):
$$\widehat{f}_{\text{target}, k}(x) = s_k \cdot \widehat{f}_{\text{4090}, k}(x) + \delta_k \qquad (k \in \{M_{0,c}, M_{0,m}, S_{\text{step},c}, S_{\text{step},m}\})$$
using 4 pre-declared corner calibration configurations (`Cal-1`: `8k/B1/25%/clust`, `Cal-2`: `64k/B4/50%/clust`, `Cal-3`: `32k/B4/25%/scatt`, `Cal-4`: `32k/B1/50%/scatt`). Before fitting, `cost_controller` verifies $\text{rank}([ \widehat{f}_{\text{4090}, k}(X_{\text{cal}}),\; \mathbf{1} ]) = 2$ (full column rank for 2 parameters with 2 residual degrees of freedom) and logs condition numbers! All coefficients are frozen before opening target held-out traces.

**Proposed Policy vs. Five Comparators (+ Hindsight Bound):**
- **Proposed Method:** `4-Config Low-Rank Adapted Controller` (charges full target calibration time $C_{\text{cal}}$ including JIT/warmup).
- **Five Comparators:**
  1. `Always-Compact` (if feasible; infeasible counts logged as `feasibility_failure_rate`),
  2. `Always-Mask` (if feasible),
  3. `Unchanged Source Rule` (RTX 4090 params as-is; $C_{\text{cal}} = 0$),
  4. `Measured-BW Rescaling` (1-second STREAM D2D DRAM copy microbenchmark; scales bandwidth slopes by $BW_{\text{4090}}/BW_{\text{target}}$),
  5. `Higher-Cost Per-Device Fit` *(optional, separately budgeted from reserve ONLY if budget allows; fitted on disjoint target dev split, omitted rather than leaking held-out traces)*.
- **Evaluation Bound Only:** `Hindsight-Best Feasible` $T^*_{\text{feas}}(c) = \min_{S \in \mathcal{F}(c)} T_{\text{meas}}(S, c)$.

**Held-Out Regret & Calibration Amortization:**
$$\text{Regret}_{\text{rel}}(\pi, c) = \frac{T_{\text{meas}}(\pi(c), c) - T^*_{\text{feas}}(c)}{T^*_{\text{feas}}(c)}, \qquad N_{\text{amort}}(\pi \text{ vs } b) = \begin{cases} \dfrac{C_{\text{cal}}(\pi) - C_{\text{cal}}(b)}{\overline{\Delta T}_{\text{saved}}(\pi \text{ vs } b)} & \text{if } \overline{\Delta T}_{\text{saved}} > 0 \\ \infty & \text{otherwise} \end{cases}$$
with consistent units (**seconds** for both $C_{\text{cal}}$ and $\overline{\Delta T}_{\text{saved}}$).

---

## Section 5: Experimental Protocol, Budget Control, and Frozen Multi-GPU Scaling

### 5.1 Prioritized Minimal Experiment Matrix (Unified `6.75` Core + `1.25` Reserve = `8.00` GPU-Hour Hard Cap)

Every experiment bills elapsed wall-clock time on **every active GPU** ($\text{GPU-hours} = \sum P_i \cdot t_{\text{wall}, i} / 3600$). **Unified Spending Rule:** Core experiments (`E0–E4`) sum to **`6.75` GPU-hours**, reserving **`1.25` GPU-hours (`E5`)** inside the **`8.00` GPU-hour hard aggregate cap**. Prune the sweep matrix whenever the `E0` pilot forecasts core (`E0–E4`) $> 6.75$ GPU-hours.

| Priority & ID | Objective & Hypothesis | Comparators | Controlled Axes | Primary Metrics | Cap (GPU-hr) | Stop / Prune Rule |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **P0 — `E0` Blocking Pilot** | Pass Gates P1–P4 (`0.50` GPU-hr ref 4090 pilot + `1.00` GPU-hr env/JIT/smoke on 3090 & 5070 Ti) | FP64 oracle; bool vs. prepacked mask; negative fault tests | 9 fixture tests + 2 large corners (`8k/B1`, `64k/B4`) | Scale-aware err, NaN=0, isolated `peak_reserved`, core s/cell forecast | `1.50` (`0.50` ref + `1.00` setup/smoke) | Stop on 4090 Gate P1/P2 fail; drop conditional target if only that target fails; prune matrix if core (`E0–E4`) forecast $> 6.75$ GPU-hr |
| **P1 — `E1` Reference Sweep & Source Fit (1x CSIE RTX 4090)** | Test H1 (resolved sign-change crossover across $H$-grid + isolated peak-mem envelope); fit frozen 4090 model | Compact vs. Masked (`backend="fa2"`); tight vs. loose $M_{\text{budget}}$ | 16 dev + 8 held-out cells across $\{8\text{k},32\text{k},64\text{k}\}\times\{B1,B4\}\times\{25\%,50\%\}\times\{\text{clust, scatt}\}$ with nested $H \in \{1,2,4,8,16,32,64\}$ | Paired $\Delta(H)$ + pointwise 95% CI, isolated `peak_alloc/res/nvml`, dispatched kernels | `2.00` | If `E1` forecast $> 2.00$ GPU-hr, prune `32k` interior to 12 dev + 6 held-out |
| **P2 — `E2` Cross-GPU Adaptation (CSIE RTX 3090 + Laptop RTX 5070 Ti)** | Test H2 (low-rank 4-config adaptation regret & amortization) | Proposed vs. 4–5 comparators + Hindsight bound | `Cal-1..4` + 8 common held-out traces per working target (all fit 12 GB laptop VRAM) | Median/IQR/max regret, feasibility rate, $C_{\text{cal}}$, $N_{\text{amort}}$ | `2.00` (`1.00` per target) | If 5070 Ti WSL/Linux fails FlashInfer, drop 5070 Ti and run 2-GPU portability (`4090 -> 3090`) |
| **P3 — `E3` Physical Multi-GPU Scaling (CSIE `1/2/4`x RTX 4090)** | Measure MiniConf strong & weak scaling on identical physical GPUs | $P=1$ vs. $P=2, 4$ identical RTX 4090s (or `1/2` if 4 unavailable; billing every active GPU) | Strong: fixed $B_{\text{tot}}=8$ ($8/P$ per GPU); Weak: fixed $B_{\text{per\_gpu}}=2$ ($2P$ total); $L=32\text{k}, H=16$, Compact & Masked | $S_{\text{strong}}(P)$, $E_{\text{strong}}(P)$, $E_{\text{weak}}(P)$, $T_{\text{coord}}(P)$ | `0.75` (billed across all active GPUs) | `P=8` requires separate verified topology & budget; never exceed `6.75` core cap |
| **P4 — `E4` Focused Profiling (`nsys` + `ncu`)** | Measure DRAM bytes read/written, sector counts, host gaps, dispatched kernels, and custom-kernel trigger | Library gather vs. STREAM D2D DRAM BW; Masked vs. Compact DRAM reads | $\le 6$ representative cells on 1x RTX 4090 | `dram__bytes_read/write`, `% peak DRAM BW`, `nsys` kernel names & gaps | `0.50` | Standalone jobs only (never mix `ncu` locked clocks with latency runs) |
| **P5 — `E5` Reserve / Conditional Ablations** | Optional: best-backend (`BatchDecode` vs. `BatchPrefill FA2`), conditional custom CUDA copy kernel (only if gate triggers), or `Per-Device Reference Fit` | Iso-backend vs. best-backend; library vs. custom gather | Selected held-out subset | Best-backend delta; custom gather speedup | `1.25` (reserve) | Locked until `E0–E4` finish within `6.75` GPU-hr |

**Unified Totals:** Core (`E0–E4`) $= 1.50 + 2.00 + 2.00 + 0.75 + 0.50 = \mathbf{6.75\text{ GPU-hours}}$; Reserve (`E5`) $= \mathbf{1.25\text{ GPU-hours}}$; Hard Aggregate Cap $= \mathbf{8.00\text{ GPU-hours}}$.

### 5.2 Measurement Separation: Paired Latency vs. Isolated Memory & Crossover Statistics

1. **Paired Randomized Interleaved Trials (For Latency ONLY):**
   - Warm-up: 5 untimed iterations per `(wrapper, shape)` (JIT/init time logged separately in `gpu_ledger.csv` and charged to $C_{\text{cal}}$ when triggered during target calibration).
   - For each pair $p \in \{1..R\}$ (start $R=10$; extend up to $R=30$ if relative IQR $> 5\%$), flip a seeded coin to run `(Compact, Masked)` or `(Masked, Compact)`.
   - Record BOTH **unprofiled CUDA events** (isolated copy, mask, attention kernel times) AND **synchronized host wall-clock** (`cudaDeviceSynchronize()` -> `time.perf_counter()` -> full segment -> `cudaDeviceSynchronize()` -> `time.perf_counter()`). Headline speedup & crossover plots use **paired whole-segment host wall-clock time**.
2. **Statistical Crossover & Dominance Rule (Distinguishes Dominance from Insufficient Evidence):**
   - Freeze nested horizon prefixes $H \in \{1, 2, 4, 8, 16, 32, 64\}$ on the **same** initial trace (production manifest carries 64 deterministic append steps).
   - At each $H$, compute paired difference $\Delta_p(H) = T_{\text{masked}, p}(H) - T_{\text{compact}, p}(H)$ and its **pointwise 95% bootstrap confidence interval** $[\text{CI}_{\text{lo}}(H), \text{CI}_{\text{hi}}(H)]$ (label explicitly as *pointwise* in text/captions; apply simultaneous Bonferroni/Holm adjustment if making any joint grid-wide confidence claim).
   - **Four mutually exclusive reporting outcomes:**
     1. **Resolved crossover:** Opposite resolved signs at two horizons ($\text{CI}_{\text{hi}}(H_{\text{lo}}) < 0$ and $\text{CI}_{\text{lo}}(H_{\text{hi}}) > 0$, or reverse signs for a reverse crossover).
     2. **Sampled-range advantage (single-arm dominance over tested grid):** **All** prespecified horizons resolve to the **same** strict sign (none spans zero).
     3. **Insufficient evidence:** **Every** pointwise 95% CI spans zero -> neither arm has demonstrated dominance (MUST NOT be called dominance!).
     4. **Partially resolved:** Some horizons resolve and others span zero -> report individual resolved and unresolved horizons explicitly.
3. **Isolated Subprocess Measurements (For Peak Memory ONLY — Fixes Allocator Contamination):**
   - Interleaved trials NEVER supply peak-memory numbers (PyTorch's caching allocator retains reserved blocks across arms and `reset_peak_memory_stats()` does not release them).
   - For every unique key `(env_id, resource_id, trace_id, trace_sha256, arm, H)`, spawn a **fresh isolated Python subprocess** with identical environment: record `baseline_alloc/reserved` before loading KV, run the single arm, record `peak_alloc_gib`, `peak_reserved_gib`, `nvml_process_peak_gib`, and `scratch_planes_coexist_bool` into `memory_isolated.csv`. Join N:1 onto `results.csv` on the full key `(env_id, resource_id, trace_id, trace_sha256, arm, H)`.
4. **Thermal, Clock, and Shared-Host Telemetry:** Log `nvidia-smi` GPU temperature, SM/memory clocks, power draw, power limit, driver/CUDA/PyTorch/FlashInfer versions, and active foreign processes on CSIE shared servers. Do NOT attribute laptop-vs-workstation deltas solely to microarchitecture.
5. **Separated Profiling (`E4`):** `nsys` for timelines and dispatched kernel names; `ncu` on $\le 6$ cases for DRAM read/write bytes, sector efficiency, and achieved % of measured STREAM D2D DRAM bandwidth.

### 5.3 Frozen Resource Scaling Route: Identical-GPU RTX 4090 Request Sharding

We freeze **Physical Multi-GPU Request-Shard Data Parallelism** on identical CSIE RTX 4090 GPUs as our official strong and weak scaling design (no CUDA Green Contexts; note that selecting a physical scaling axis does not imply instructor endorsement or a measured speedup):

- **Physical Resource Variable & Verified Allocation:** Target $P \in \{1, 2, 4\}$ identical CSIE RTX 4090 GPUs launched via `torchrun` / `torch.distributed` (NCCL backend). Because the public CSIE listing documents `4x RTX 4090 + 2x RTX 3090` on one host while the team reported `8x RTX 4090` lab-wide, **`env_manifest.json` MUST record the actual allocated GPU count, PCIe/host topology, and eligible account for every run**. If 4 simultaneous devices are unavailable, report the verified `1/2` comparison cleanly; an 8-GPU run requires separate verified allocation and budget.
- **Strong Scaling (Fixed Total Work $W$):** Fixed total batch $B_{\text{tot}} = 8$ sequences ($L_{\text{orig}} = 32\text{k}, r = 0.25, H = 16$). Each GPU owns $B_{\text{tot}} / P$ sequences ($8, 4, 2$ per GPU for $P=1, 2, 4$).
  $$S_{\text{strong}}(P) = \frac{T_{\text{seg}}(W, P=1)}{T_{\text{seg}}(W, P)}, \qquad E_{\text{strong}}(P) = \frac{S_{\text{strong}}(P)}{P}$$
- **Weak Scaling (Fixed Work per GPU $w_0 = W / P$):** Fixed $B_{\text{per\_gpu}} = 2$ sequences per GPU ($B_{\text{tot}} = 2P = 2, 4, 8$ for $P=1, 2, 4$; $L_{\text{orig}} = 32\text{k}, r = 0.25, H = 16$).
  $$E_{\text{weak}}(P) = \frac{T_{\text{seg}}(w_0, P=1)}{T_{\text{seg}}(w_0 \cdot P, P)}$$
- **Slowest-Rank Timing, Coordination & Full Billing:** Align ranks with `dist.barrier()` before timing, and measure the **slowest rank through final collection** so host dispatch and collective/gather coordination (`t_coord_ms`) are charged once inside $T_{\text{seg}}(P)$ and reported separately in Fig. 5. `gpu_ledger.csv` counts elapsed time on **every active GPU** ($P \times t_{\text{wall}}$).
- **Labeling Guardrail:** Any single-GPU sweep over $L$ or $B$ is strictly labeled **workload scaling** (never strong/weak resource scaling).

### 5.4 Contingency & De-Scoping Plan (And Deleted Claims)

| Failure Scenario | Immediate Scope Cut | Claims That MUST Be Deleted from the Paper |
| :--- | :--- | :--- |
| **Scenario 1: Laptop RTX 5070 Ti fails Linux/WSL FlashInfer** | Drop 5070 Ti target cleanly; run full 2-GPU portability (`CSIE RTX 4090 -> CSIE RTX 3090`) + multi-GPU scaling (`1/2/4` or `1/2` RTX 4090). | Delete claims of *3-GPU / Blackwell SM120 / 12 GB laptop portability*; keep *2-GPU Ada/Ampere workstation portability*. |
| **Scenario 2: Pre-packed mask fails non-byte-aligned batch check, boolean `custom_mask` passes** | Keep boolean `custom_mask` for all runs; charge FlashInfer's internal packing inside `t_init_plan_ms` / `t_replan_sum_ms`. | Delete claims of *zero-copy pre-packed mask optimization*; report boolean-mask path transparently. |
| **Scenario 3: Reference RTX 4090 has no working masked path at all (Gate P2 total fail)** | Pivot to **Identical-Payload Movement & Compaction Study**: compare library gather (`index_select` vs. advanced indexing), conditional tiled CUDA copy, and block-aligned eviction ONLY on identical block-aligned survivors, timing index translation as a separate component. | Delete all claims of *masked in-place attention*, *Copy-vs-Mask crossover*, and *masked-arm regret*. |
| **Scenario 4: Pilot forecasts core (`E0–E4`) $> 6.75$ GPU-hours** | Cut `32k` interior cells (keep `8k` & `64k`), cap $R=10$ where IQR $< 5\%$, shrink 4090 to `12 dev + 6 held-out` and target(s) to `4 cal + 6 held-out`, keep `1.25` GPU-hr `E5` reserve protected until core fits `<= 6.75`. | Delete *48-cell* phrasing; report exact pruned cell counts and complete `gpu_ledger.csv`. |

---

## Section 6: Team Handoff, Schedule, Freeze Decisions, and Codex Re-Audit Matrix

### 6.1 Two Parallel Engineering Tickets & Independent Oracle Separation

**Oracle Independence Rule (`[Team Proposal]`):** `Impl-B` writes the independent `float64` CPU oracle (`cpu_oracle`), deterministic trace generator, and immutable split validator (`trace_io`) with zero shared code from `Impl-A`'s GPU adapters. Any peer independent of `Impl-A` verifies `pilot_tiny_v1.npz` golden values before `Impl-A` runs integration.

#### Ticket ENG-1 (Owner: `Impl-A` — GPU Runtime, Tuple Adapters, FlashInfer Wrapper, Multi-GPU Harness)
- **Scope:**
  - `layout_compact`: tuple `(k_pool, v_pool)` layout, per-arm `token_id -> current_slot` lookup, source AND destination page-table translation (`t_index_ms`), per-request consecutive-page `torch.index_select(..., out=...)` / general physical-slot scatter, per-step append & page-table growth.
  - `layout_masked`: GPU boolean `custom_mask` builder + per-step mask update; optional `segment_packbits(..., bitorder="little")` gated on non-byte-aligned equivalence.
  - `attn_common`: `BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")` with `plan(..., causal=False, pos_encoding_mode="NONE")`, per-step query-time empty-visibility guard.
  - `bench_runner`: paired randomized interleaved latency runner, **isolated-subprocess peak memory runner** (`memory_isolated.csv` keyed by `(env_id, resource_id, trace_id, trace_sha256, arm, H)` + `scratch_planes_coexist_bool`), `torchrun` multi-GPU scaling driver (`P in {1, 2, 4}` or `{1, 2}` on identical CSIE RTX 4090s, timing slowest rank through collection with `t_coord_ms`), `gpu_ledger.csv` billing every active GPU, and `nsys`/`ncu` capture scripts.
- **Starts immediately (Nov 22)** against the frozen v1.2 contracts.

#### Ticket ENG-2 (Owner: `Impl-B` — Independent FP64 Oracle, Immutable Traces, Controller & Statistics)
- **Scope:**
  - `trace_gen` + `trace_io`: deterministic generator (`max_steps=64` for production manifests) + immutable `manifest_v1.json` keyed by `(trace_id, trace_sha256)` rejecting split mismatches and enforcing N:1 joins onto `memory_isolated.csv`.
  - `cpu_oracle`: pure CPU `float64` independent attention reference, evaluating visibility at query time and emitting per-arm expected physical metadata tables.
  - `fixtures/pilot_tiny_v1.npz`: all 9 correctness cases (Section 3.2–3.4), including permuted-page sentinels, ragged destination padding/append-space sentinels, repeated eviction with distinct `(token_id, logical_pos, slot, page)` across arms, binary16-safe rescaled non-zero Q/K, observation-time empty-to-1-token transition, and both negative fault-injection tests.
  - `cost_controller`: full-curve predictor (initial + per-step maintenance + attention + $T_{\text{ctrl}}$), cumulative-sign bracket detector (`find_cumulative_brackets`), all 3 controller regression tests (standard, reverse, and `+3, -7, +3 ms` multi-crossing), low-rank 2-parameter-per-component target adapter with rank check, 5 comparators + Hindsight bound, pointwise 95% bootstrap CI crossover/dominance classifier, and regret/amortization exporter.
- **Zero GPU required; starts immediately (Nov 22).**

#### Shared Fixtures & First Integration Test (`tests/test_pilot_equivalence.py`)
Converges on **Nov 24**:
```bash
pytest -v tests/test_pilot_equivalence.py --fixture fixtures/pilot_tiny_v1.npz --device cuda:0
```
**9 Frozen Fixture Cases in `pilot_tiny_v1.npz`:**
1. `manual_zero_qk_0to5`: Section 3.2 (`O_ref == 5.0`, packed byte `0x25`; per-arm expected `last_page_len`: `6` Masked, `3` Compact).
2. `nonzero_qk_rope_gqa_rescaled`: Section 3.3 (`H_q=32, H_kv=8, d=128`, rescaled $V=0.5g$, max binary16 err `0.000922 < 2e-3`).
3. `permuted_pages_sentinels`: $\ge 2$ physically permuted pages with unique `(kv_plane, page, offset, head)` sentinels; asserts bit-exact copy & per-arm metadata across page boundary.
4. `partial_last_page`: `L_orig=37, L_kept=19, P=16`.
5. `unequal_batch_non_mult8_ragged_dst`: `B=4, L_orig=[17, 33, 64, 19], L_kept=[5, 16, 21, 1]` with padding sentinels and reserved append pages (verifies per-request destination page-table starts `[0, 16, 32, 64]+pad`, boolean `custom_mask` first, optional `packed_custom_mask` agreement).
6. `empty_survivor_observation_transition`: Tests `query_before_append` (0 visible -> 0 row), first visible append (1 visible -> exact `V`), and mixed batch (`seq 0` empty->1, `seq 1` non-empty).
7. `append_crossing_page_h8`: $H=8$ appends crossing a 16-token page boundary; oracle match at every step.
8. `repeated_eviction_2rounds_divergent_coords`: `evict_1 -> append -> evict_2 -> append` where `token_id`, `logical_pos`, `current_slot`, and `page_id` all differ across arms in Round 2; verifies bit-exact K/V bytes and original `logical_pos`.
9. `negative_fault_injections`: Forced `pos_encoding_mode="ROPE_LLAMA"` AND deliberate strided GQA (`h_q % 8`) MUST fail tolerance checks.

### 6.2 LaTeX Author Assignments (PPoPP 2026 Anonymous 10-Page Template)

| Author | Assigned Sections | Figures & Tables (Strict Data-Source Rules & Required Columns) | Work Executable Immediately (Nov 22–26, Before GPU Data) |
| :--- | :--- | :--- | :--- |
| **Paper-A** | Sec. 1 Intro; Sec. 2 Background & Related Work (incl. `arXiv:2609.33889` & Table 1); Sec. 3 Problem Formulation & Equivalence Contract; Sec. 7 Conclusion | **Table 1:** Verified related-work matrix (Sec. 1.2). **Fig. 1:** System architecture + tuple NHD paged layout & 4-coordinate diagram. **Table 2:** Environment & workload manifest (`env_manifest.json`). **Fig. 2 (Crossover — Paired Total Host Time ONLY):** X: horizon $H$ (steps), Y: paired difference $\Delta(H) = T_{\text{masked}} - T_{\text{compact}}$ (ms, median + 95% bootstrap CI from `results.csv` joined by `trace_id, trace_sha256, env_id`), showing resolved brackets or dominance. | Create anonymous PPoPP 2026 Overleaf repo with line numbers; draft Sec. 1–3, Table 1, and Fig. 1 vector diagram; build Fig. 2 plotting script on synthetic schema-compliant CSV. |
| **Paper-B** | Sec. 4 Parallel Decomposition, Tuple Layout & Per-Step Cost Model; Sec. 5 Experimental Methodology & Multi-GPU Scaling; Sec. 6 Evaluation, Regret/Amortization & Profiling; Appendix | **Fig. 3 (Breakdown + Isolated Peak Memory ONLY):** Panel A: stacked `t_index_ms, t_copy_ms, t_mask_build_ms, t_init_plan_ms, t_append_sum_ms, t_step_mask_upd_sum_ms, t_replan_sum_ms, t_attn_cuda_sum_ms` (`results.csv`); Panel B: **isolated** `peak_alloc_gib, peak_reserved_gib, nvml_process_peak_gib` vs. $M_{\text{budget}}$ (`memory_isolated.csv`). **Fig. 4:** Held-out regret & calibration amortization across proposed controller + comparators (`regret_rel`, `C_cal_s`, `N_amort`). **Fig. 5 (Verified Physical Scaling ONLY):** X: $P \in \{1, 2, 4\}$ RTX 4090s (`num_resources_P`), Y: $S_{\text{strong}}(P), E_{\text{weak}}(P)$ with `t_coord_ms` breakdown. **Table 3:** `ncu` DRAM bandwidth (`dram__bytes_read/write`, % measured STREAM DRAM BW, sector counts, `kernel_names_dispatched`). | Draft Sec. 4–5 (equations, pseudocode, DRAM traffic, isolated-memory & multi-GPU protocols) and Sec. 6 skeleton with `[TBD_FROM_CSV]` placeholders; validate automated CSV->LaTeX scripts on synthetic CSVs. |

*(Strict anonymity: zero author/lab/institution identifiers or personal links; "Workload Distribution" prepared separately for Dec 18 camera-ready only; refer to RTX memory bandwidth strictly as **DRAM bandwidth**.)*

### 6.3 Milestones from Nov 22 to Dec 4, 2026

| Date (2026) | Milestone | Owner(s) | Hard Dependency / Gate |
| :--- | :--- | :--- | :--- |
| **Nov 22 (Today)** | Freeze v1.2 contracts (Section 6.4); verify SSH/Linux access, actual host GPU topology & FlashInfer wheels on CSIE 4090/3090 & 5070 Ti laptops; start `ENG-1`, `ENG-2`, and Paper-A/B skeletons | All | **Gate M0:** Login/stack/topology check + role kick-off |
| **Nov 23** | Finish `trace_gen` (`max_steps=64`), `trace_io`, `cpu_oracle`, `pilot_tiny_v1.npz` (`Impl-B`); finish tuple adapters with src/dst page-table translation & `attn_common` (`Impl-A`); Peer sign-off on oracle goldens | Impl-A, Impl-B | Independent oracle + all 3 controller regression tests pass |
| **Nov 24** | Run `E0` Blocking Pilot on CSIE RTX 4090 (+ smoke on CSIE 3090 & Laptop 5070 Ti); collect isolated peak memory & core forecast | Impl-A, Impl-B | **Blocking Gate P1–P4** (core forecast `<= 6.75` GPU-hr; Go / Prune / Device-drop) |
| **Nov 25** | Freeze immutable `manifest_v1.json` (zero split leakage); run `E1` CSIE RTX 4090 paired latency + isolated memory sweeps | Impl-A, Impl-B | Gate P1–P4 green; ledger $\le 3.50$ GPU-hr |
| **Nov 26–27** | Fit frozen 4090 cost model (`Impl-B`); run `E2` target `Cal-1..4` + held-out sweeps on CSIE RTX 3090 and Laptop RTX 5070 Ti; Paper-A/B complete Sec. 1–5 drafts | Impl-A, Impl-B, Paper-A/B | Low-rank rank-check passes; target held-out traces untouched before freeze |
| **Nov 28–29** | Run `E3` multi-GPU scaling ($P \in \{1, 2, 4\}$ or `{1, 2}` CSIE RTX 4090s, billing every active GPU) & `E4` standalone `nsys`/`ncu` profiling ($\le 6$ cells); check conditional custom-copy gate | Impl-A, Impl-B | Cumulative core ledger $\le 6.75$ GPU-hr |
| **Nov 30** | Run `E5` reserve ablations only if warranted (best-backend `BatchDecode` delta or custom copy); finalize regret/amortization stats | Impl-A, Impl-B | Total ledger strictly $\le 8.00$ GPU-hr |
| **Dec 1** | **Data Freeze:** Version-tag `results_v1.csv`, `memory_isolated_v1.csv`, `env_manifest.json`, `gpu_ledger.csv` (validated N:1 joins); Paper-A/B regenerate all figures/tables automatically | Impl-A/B -> Paper-A/B | Zero manual number transcription or M:N joins |
| **Dec 2** | Complete full 10-page draft (honestly reporting negative results, insufficient evidence, or unresolved brackets if observed) | Paper-A, Paper-B | Compiles cleanly in PPoPP 2026 template |
| **Dec 3** | Full internal review (All teammates): verify anonymity, line numbers, $\le 10$ main pages, DRAM terminology, CSV-to-text traceability | All | Zero anonymity or schema violations |
| **Dec 4** | Internal submission target **18:00**; official deadline **23:59 Taipei time** | Paper-A, Paper-B | Confirmed OpenReview upload |

### 6.4 Three Decisions Frozen Today (2026-11-22)

1. **Frozen Attention & Two-Stage Paged-Layout Contract (`[Team Proposal]`):** Tuple KV layout `(k_pool, v_pool)` of shape `[max_pages, 16, 8, 128]` FP16; per-arm `token_id -> current_slot` lookup and explicit source + destination page-table translation (no global contiguous destination prefix across ragged batches); `BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")`; `plan(..., causal=False, pos_encoding_mode="NONE")`; boolean `custom_mask` validated first; dispatched kernels logged via `nsys`/`ncu`.
2. **Frozen Scaling Route & Unified Budget Rule (`[Team Proposal]`):** Identical-GPU RTX 4090 request sharding ($P \in \{1, 2, 4\}$ or `{1, 2}` per verified host topology logged in `env_manifest.json`), timing the slowest rank through collection with `t_coord_ms` charged once and every active GPU billed. Unified spending rule: **`6.75` GPU-hr core (`E0–E4`) + `1.25` GPU-hr reserve (`E5`) = `8.00` GPU-hr hard cap** (prune if core forecast exceeds `6.75`).
3. **Frozen Verification, Join & Statistical Rules (`[Team Proposal]`):** `Impl-B` owns the independent FP64 CPU oracle + immutable split manifest (`max_steps=64`, `(trace_id, trace_sha256)`); latency uses paired randomized interleaved runs, while peak memory uses fresh isolated subprocesses keyed uniquely by `(env_id, resource_id, trace_id, trace_sha256, arm, H)` (N:1 join only); visibility evaluates at query time; statistical reporting distinguishes insufficient evidence, sampled-range advantage, and resolved crossovers; all 9 fixtures + 3 controller regressions are mandatory pre-sweep gates.

---

### 6.5 Verification Matrix (v1.2 — Post-Re-Audit Master)

| Claim (with Status Tag) | Evidence | Test That Could Refute It | Acceptance Criterion | Pending Owner |
| :--- | :--- | :--- | :--- | :--- |
| `[Course Requirement]` Anonymous English LaTeX (PPoPP 2026), line numbers, $\le 10$ main pages, due 2026-12-04 23:59, novelty, parallel method, measured speedup & scaling | NTU-PP-MiniConf 2026 brief | PDF page count, line-number check, author/lab string grep | $\le 10$ main pages, line numbers on, 0 identifying strings, uploaded before 2026-12-04 23:59 | Paper-A, Paper-B |
| `[Primary Source Verified]` PagedEviction, ThinKV, KV-Compress (`Alg. 1 MoveCache`), TriAttention (`c2cfbd6c`/`5ac22596`), DiffKV, AsymCache, Conf-KV, LongFlow, and `arXiv:2609.33889` (0 compaction mentions) do not solve memory-constrained Copy-vs-Mask layout selection with cross-GPU adaptation on identical survivors | Full HTML/source audit in Section 1.2 with pinned GitHub SHAs | Final literature sweep of late-2026 preprints + Paper-A verification | Zero cited papers contradict Section 1.2; novelty remains scoped narrowly around identical survivors, layout, horizon & capacity | Paper-A |
| `[Primary Source Verified -> Pilot Pending]` FlashInfer `BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")` + `plan(..., causal=False, pos_encoding_mode="NONE")` executes boolean `custom_mask` accurately across target GPUs | `docs.flashinfer.ai` v0.7.5.post1 & `prefill.py@b4989647` | Run `E0` pilot on installed wheels (CSIE 4090, CSIE 3090, Laptop 5070 Ti); log `kernel_names_dispatched` | Boolean `custom_mask` matches FP64 oracle; `packed_custom_mask` enabled ONLY if it passes `unequal_batch_non_mult8_ragged_dst` | Impl-A (`E0`) |
| `[Team Proposal]` Rescaled non-zero Q/K, permuted-page sentinels, ragged src/dst page-table translation, repeated-eviction per-arm ID lookup, and query-time empty-survivor transition validate equivalence without false rejects | CPU binary16 check (`max err 0.000922 < 2e-3`); Section 2.6, 3.2–3.4 | `pytest tests/test_pilot_equivalence.py` (all 9 cases incl. both negative fault-injection tests) | Bit-exact KV copy (`0` ULP); per-arm metadata exact; `allclose(rtol=2e-3, atol=2e-3)` vs. FP64 oracle & cross-path; 0 NaN/Inf; both negative tests MUST fail | Impl-B (oracle), Impl-A (GPU) |
| `[Team Proposal]` Cost model accounts for initial + per-step maintenance + attention and detects standard, reverse, and multi-crossing brackets | Section 4.1–4.3 equations & `find_cumulative_brackets` | All 3 unit regression tests: standard ($H^*=1.5556$), reverse ($\Delta M_0=-2.0, \Delta_{\text{step}}=-0.5 \implies H^*=4.0$), and multi-crossing (`+3, -7, +3 ms`) | Exact pass on all 3 regression tests + rank-2 check on target low-rank adaptation | Impl-B |
| `[Team Proposal]` Isolated peak memory accurately captures out-of-place compaction spike and K/V scratch lifetime without cross-arm allocator contamination or mixed-horizon joins | Section 2.5, 4.1, 5.2 isolated subprocess & N:1 join contract | Fresh-subprocess `memory_isolated.csv` keyed by `(env_id, resource_id, trace_id, trace_sha256, arm, H)` + N:1 join validator | 0 cross-arm allocator leakage, 0 M:N joins, `scratch_planes_coexist_bool` logged, simulated budget rejections separated from device OOMs | Impl-A (`E0`/`E1`), Impl-B (export) |
| `[Team Proposal]` Hypothesis H1: Resolved latency crossover $H^*$, sampled-range advantage, or honest insufficient evidence across nested horizons on RTX 4090 | Section 5.2 pointwise 95% bootstrap CI & 4-outcome rule | Paired `E1` sweep across nested $H \in \{1..64\}$ (`max_steps=64`) computing $\Delta(H) = T_{\text{masked}} - T_{\text{compact}}$ | Classify strictly as resolved crossover, sampled-range advantage, partially resolved, or insufficient evidence (never call all-zero-spanning CIs dominance) | Impl-A (`E1`), Impl-B (stats) |
| `[Team Proposal]` Hypothesis H2: Low-rank 4-config adaptation achieves $\le 10\%$ median held-out regret with 0% feasibility violations and clear amortization vs. cheap comparators | Section 4.4 low-rank adaptation & split-validator contract | Immutable `manifest_v1.json` split check + `E2` held-out runs on CSIE 3090 (& Laptop 5070 Ti) | 0 split mismatches; report median/IQR/worst-case regret & $N_{\text{amort}}$; publish negative result honestly if BW-rescaling/fixed rule matches | Impl-B (fit/eval), Impl-A (`E2`) |
| `[Course Requirement]` Verified physical strong and weak scaling on identical RTX 4090 GPUs | Section 5.3 multi-GPU sharding ($P \in \{1, 2, 4\}$ or `{1, 2}`) | `E3` `torchrun` strong ($B_{\text{tot}}=8$) & weak ($B_{\text{per\_gpu}}=2$) runs timing slowest rank with `t_coord_ms` + verified topology in `env_manifest.json` | Measured $S_{\text{strong}}(P), E_{\text{strong}}(P), E_{\text{weak}}(P)$ with coordination charged once and every active GPU billed; single-GPU sweeps labeled *workload scaling* | Impl-A (`E3`), Paper-B |
| `[Team Proposal]` Unified spending rule: `6.75` GPU-hr core (`E0–E4`) + `1.25` GPU-hr reserve (`E5`) = `8.00` GPU-hr hard cap | Section 3.5, 5.1, 5.4 budget tables | `E0` core forecast at Gate P4 + continuous `gpu_ledger.csv` audit (`sum(active_GPUs * wall_s)/3600`) | Core forecast $\le 6.75$ GPU-hr at P4 (else prune); final cumulative ledger $\le 8.00$ GPU-hr | Impl-A (ledger), Impl-B |
