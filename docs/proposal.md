# Copy or Keep?
## Cost-Aware KV-Cache Compaction Across Commodity GPUs

Proposal revised November 17, 2026. Prepared by codex / gpt-6.1-sol.
User-selected direction; team-wide agreement, resource access and feasibility remain pending. No experiment results are claimed.

## 1. Motivation and research question

After an LLM eviction policy removes cached tokens, the survivors can be physically packed into contiguous storage or retained in their original slots with an attention mask. Packing costs memory traffic and temporary storage; leaving holes can make later attention more expensive. Which choice is cheaper depends on the workload, attention implementation, reuse horizon and device.

We ask whether a capacity-aware rule can choose between these paths and adapt to a new GPU using a small fixed calibration budget. We preserve the same retained token identities and logical positions so the experiment studies physical storage and execution cost, not a different language-model eviction policy.

## 2. Contribution to investigate

We will implement a layout adapter and measured controller, an independent CPU reference, and a reproducible replay harness. Existing attention and selection primitives are reused. A tiled CUDA payload-copy variant is added only when profiling or missing functionality justifies it.

The candidate contribution is the specific position-preserving, memory-constrained layout decision and its adaptation protocol, evaluated by held-out regret and total calibration cost. Parallel compaction, masked reuse, autotuning and transfer of tuning data already exist. Novelty is not established by new GPU names or an empty keyword search; we will compare the concrete delta against prior methods and ask the TAs before the main sweep.

A negative result is possible: a fixed strategy or simple bandwidth rescaling may already match the proposed controller. We will report this rather than promise a speedup.

## 3. Numerical contract and implementation

Each replay trace fixes survivor IDs, ordering, original token positions, queries, pre-rotated keys, values, masks, dtype and append/eviction schedule.

- Compact path: copy surviving K/V into contiguous physical slots without changing their original positions or key rotations.
- Masked path: retain the same entries in original slots and exclude removed entries before softmax.
- Controller: select the faster predicted path among those meeting the declared peak-memory budget.

Start with one query per request, consistent pre-rotation of Q/K and no additional positional transformation in the attention backend. Multi-query causal/window handling is an extension that must derive masks from original positions. Whole-page eviction usually changes the retained set and is outside the core comparison.

Use a preallocated library payload gather as the initial movement baseline. CUB selection is useful when the input is a mask; sorted survivor indices need no new scan. Index-construction timing and full K/V movement timing are reported separately. If a custom copy variant is justified, document thread decomposition, coalesced dimension access, output ownership and synchronization.

FlashInfer documents custom masks in paged prefill/append attention. A tiny one-query pilot must establish actual shape/dtype/backend/device compatibility. A block table alone cannot describe arbitrary interior holes. First compare both paths on a common compatible backend; label an additional best-backend comparison separately.

An independently written float64 CPU oracle computes selected scaled attention, softmax and weighted values. Check identity/position mappings and copied payload exactly, attention output against an explicit tolerance, partial pages, append, repeated events, empty-survivor behavior and NaN/Inf.

## 4. Decision model

For a path S and a replay horizon H:
T(S) = M(S) + sum over t=1..H of A(S,t) + decision/dispatch overhead.

Maintenance M includes changing metadata/masks, copying, allocation if used, backend planning and necessary synchronization. Attention A may change as the context grows, so constant per-step timing is an approximation to validate.

Peak memory includes the old cache, retained output/scratch, masks and indices, attention workspace and allocator overhead. Reserved buffers consume memory; logically removed tokens do not automatically free physical pages. If neither path fits, the controller reports infeasible rather than changing the survivor set.

When attention costs are approximately constant and A_masked is greater than A_compact:
H_star = (M_compact - M_masked) / (A_masked - A_compact).

An unstable denominator does not support a reliable threshold. Start with known replay horizons. Future-horizon prediction is not part of the minimum artifact.

Fit a small source model on the RTX 4090, freeze its form, and adapt a few coefficients using four predeclared configurations per target GPU. Every configuration includes repeated measurements of multiple components; it is not one scalar timing. Keep target test traces hidden during calibration.

## 5. Hardware and bounded experiment

| Platform | Development/calibration cells | Held-out cells | Role |
| --- | ---: | ---: | --- |
| RTX 4090 | 16 | 8 | Reference/source |
| RTX 3090 | 4 | 8 | First adaptation target |
| RTX 5070 Ti Laptop, documented 12 GB | 4 | 8 | Local development and second target |

Access and exact software stacks are unconfirmed. Two working platforms can support a narrower result; a failed target is not replaced with invented timings. Offered RTX 6000 hardware needs exact-generation identification. Quadro RTX 8000/V100 can provide small optional CUDA movement checks with compatible toolchains. H100 is optional.

The maximum proposed matrix is 48 selected cells, not an independent full sweep on every GPU. Candidate axes are context 8k/32k/64k, batch 1/4, retention 25%/50%, clustered/scattered survivors and selected replay horizons. Fix one layer, FP16 cache, 8 KV heads, 32 query heads, head dimension 128 and page size 16, subject to pilot support.

At batch 4 and context 65,536 this one-layer K/V tensor occupies 1 GiB before retained outputs and attention workspace. Common workloads must fit all devices. Capacity-limited cases are reported separately from equal-work performance comparisons. Full-model throughput requires a separate integrated measurement; attention replay speedup alone is not an LLM tokens/s result.

Record GPU model, backend/toolchain versions, power mode, clocks and thermal/shared-device conditions. Laptop/workstation differences cannot be attributed solely to architecture. FlashInfer requires a working Linux environment; validate the laptop Linux/WSL setup before committing to that target.

## 6. Baselines, metrics and budget

Compare always-compact, always-mask, unchanged source rule, simple measured-bandwidth rescaling, four-configuration adaptation, and a higher-cost per-device reference. Hindsight best is an evaluation bound. Stateful controllers must be replayed; offline predicted winners alone do not establish performance.

Report maintenance-plus-attention latency, actual peak/reserved memory, numerical error, paired timing uncertainty, held-out regret, policy overhead and calibration cost. A proposed target is median time regret within 10% of the faster feasible fixed strategy, with worst-case failures shown; this is not a measured guarantee.

Use repeated paired randomized runs, warmup and unprofiled CUDA-event measurements. Time the whole replay with synchronized host boundaries. Focus nsys/ncu on representative cases separately. Count initialization/JIT and all GPU-context lifetimes in the resource ledger.

Initial aggregate spending cap:
setup/development 2 GPU-hours; reference 2; each target 1; focused profiling 0.5; reserve 1.5; total 8.

This is a planning cap, not a runtime forecast, available project allocation or assignment quota. A small pilot supplies the forecast; optional GPUs use reserve or replace work. Department policy does not establish individual eligibility or availability. A previous AI estimate of twenty H100-hours is unsupported.

Calibration is useful only when repeated savings repay its cost: C_cal / positive measured saving per replay, with consistent units. Compare this total cost against cheap baselines, not only controller steady-state timing.

## 7. Parallel methodology and scaling

Explain movement decomposition, memory traffic, synchronization and the cost of metadata/layout changes. GPU portability and increasing problem size are not strong/weak scaling with processor resources.

Before the full sweep, obtain TA feedback on either verified supported SM partitioning, or one/two identical GPUs processing independent request shards with coordination included. CUDA grid size is not an SM count. If no supported method is available, resolve an explicit alternative rather than assume course compliance.

## 8. Five technical roles

| Owner | Deliverable | Access |
| --- | --- | --- |
| R1 | Runner, interface, environment/resource ledger, reference execution | Main operator |
| R2 | Movement/library baselines, justified kernel variant and ablations | Shared runner sufficient |
| R3 | Attention/layout adapters, masks/appends, target reproduction and peak memory | Shared runner sufficient |
| R4 | Independent CPU oracle, deterministic traces, invariants and error analysis | No personal GPU required |
| R5 | Cost model, calibration protocol, controller, regret and amortization analysis | No personal GPU required |

Names remain unassigned. The vault calendar records the registration task as completed Nov 4; individual OpenReview accounts still need confirmation. Device owners execute standard configurations and return common-schema raw results. All owners write the method/results for their component, review another component and document contributions for camera-ready. GPU ownership does not determine technical ownership.

## 9. Milestones and gates

Nov 17-18: assign roles; confirm devices/access, individual accounts and interface; ask TAs about novelty/scaling.
Nov 19: tiny compact/masked correctness and compatibility, measured peak memory and aggregate time forecast.
Nov 20-24: implementation; paper skeleton from Nov 20; freeze trace manifest/calibration-test split.
Nov 25-29: source/target runs and held-out validation within the cap.
Nov 30-Dec 1: freeze/version submission data.
Dec 2-3: full draft and internal review.
Dec 4: paper due 23:59; aim for 18:00.
Dec 5-12: official review, rebuttal and discussion; justified extra checks are separately versioned.
Dec 15: poster PDF 23:59.
Dec 18: venue; camera-ready and code release 23:59.

If masked integration fails, narrow to movement-only work and reassess novelty with the TAs. Do not silently add a custom attention engine or switch topics late. Freezing submission data is an internal reproducibility choice, not a course ban on rebuttal experiments.

## 10. Related work and existing components

- DiffKV: parallel KV compaction is established. https://arxiv.org/html/2412.03131
- ThinKV: gather overhead and masked slot reuse. https://arxiv.org/html/2510.01290v2
- PagedEviction: whole-block policy baseline. https://arxiv.org/html/2509.04377v1
- AsymCache: disjoint KV contexts and cost-aware management. https://arxiv.org/html/2606.02964v1
- GPU performance portability/autotuning: https://arxiv.org/abs/2505.03780
- Transfer-learning autotuning: https://arxiv.org/abs/2401.04669
- FlashInfer attention and custom masks: https://docs.flashinfer.ai/api/attention.html
- CUB selection: https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_select.cuh
- Kernel Tuner: https://github.com/KernelTuner/kernel_tuner
- Workstation GPU policy: https://nasalab.csie.ntu.edu.tw/workstation/GPU_server.html

Selected technical sections/docs were reviewed; not every full paper was read. Research hypotheses and design values remain unverified until the pilot. The earlier fusion proposal is retained as proposal-2026-11-03.md.bak.
