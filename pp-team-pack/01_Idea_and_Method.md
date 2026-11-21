# 01 Idea and Method
Updated 2026-11-17 by codex / gpt-6.1-sol. Design values are proposals pending the pilot; no measured results.

## Research question

Can a capacity-aware rule choose compact versus masked KV storage and adapt to another GPU using a small calibration budget, while keeping total maintenance-plus-attention cost close to the better feasible fixed path?

## Contract and two storage paths

Freeze survivor token IDs, their ordering, original logical positions, pre-rotated K, V and queries. Compact copies survivors into contiguous physical slots. Masked storage leaves them in old slots and masks removed entries before softmax. Neither path renumbers logical positions or re-rotates keys.

Begin with a single query per request, consistent pre-rotation of Q/K and no second positional transform inside attention. Multi-query/causal/window extensions must use original positions. Whole-block eviction generally changes the survivor set and is outside this comparison.

R4 independently implements float64 CPU selected attention: scaled dot products, softmax and weighted values. Validate exact identity/position maps and copies, dtype-appropriate output error, partial pages, append, repeated eviction, NaN/Inf and defined empty-survivor behavior.

## Reuse before custom kernels

Use preallocated library gathering for K/V payload, FlashInfer for attention, CUB for survivor-index construction when starting from a mask, and optional Kernel Tuner for a bounded launch search. Precomputed sorted indices do not need another scan. Index-only timing is not payload-copy timing.

FlashInfer documents custom masks in paged prefill/append APIs; test a one-query call on the actual backend. Page indices alone do not encode arbitrary interior holes. Start both paths on the same supported backend, then label any best-backend comparison separately. Do not quietly replace a failed adapter with a new attention kernel or engine fork.

## Cost and capacity

T(S) = maintenance(S) + sum over replay steps of attention(S,t) + controller/dispatch overhead.

Maintenance includes metadata, mask packing, allocation if present, copy, planning and synchronization. Account for state transitions when replay spans several events.

Peak bytes = old cache + retained output/scratch + masks/indices + attention workspace + allocator overhead. A reserved buffer still occupies VRAM; a masked hole is not a released physical page. Report infeasible if no path meets the declared budget.

If per-step costs are constant and masked attention is slower:
H_star = (M_compact - M_masked) / (A_masked - A_compact).
A tiny/noisy denominator makes the threshold unstable; a non-positive one does not imply a positive break-even horizon.

Use known replay horizons first. Online horizon estimation is an extension and cannot inspect future test timings.

## Calibration and evaluation

Fit a small source model on RTX 4090. Freeze its form. On each target, use four predeclared calibration configurations covering size/patterns; each configuration measures multiple components with repeats. Use a small coefficient correction, not a large learned model fitted to four samples. Keep evaluation traces separate.

Baselines: always compact; always mask; source rule without target calibration; measured-bandwidth rescaling; calibrated rule; a higher-cost per-device model. Hindsight best is only an evaluation bound. Include actual controller, transition and calibration overhead; stateful policies need actual replay, not just predictions.

Proposed target: median held-out time regret no more than 10% relative to the faster feasible fixed path. Report tails, failures and paired uncertainty. If bandwidth scaling is equally good, report that rather than claiming a useful new controller.

Calibration break-even = calibration cost / positive measured saving per replay, with consistent units. No amortization benefit exists for non-positive savings.

## Devices and matrix

| Platform | Development/calibration | Held-out | Purpose |
| --- | ---: | ---: | --- |
| RTX 4090 | 16 | 8 | Source model |
| RTX 3090 | 4 | 8 | First adaptation target |
| RTX 5070 Ti Laptop 12 GB | 4 | 8 | Second target/local development |

48 selected cells, not a full sweep on every GPU. Candidate axes: context 8k/32k/64k, batch 1/4, retention 25/50%, clustered/scattered survivors. Fix one layer, FP16, 8 KV/32 query heads, head dim 128 and page size 16, subject to backend checks. Fix manifest and calibration/test split before the main runs.

Common workloads must fit all devices. A one-layer cache at B=4 and N=65,536 uses 1 GiB for FP16 K+V with that KV shape, before outputs/workspace. Full-model inference and tokens/s are separate optional measurements. Capacity-only comparisons must not silently reduce work on the smaller GPU.

RTX 6000 needs exact-generation identification. Quadro RTX 8000 and V100: optional compatible CUDA movement checks. V100 needs a CUDA 12.x build. H100 is optional. Two full-stack devices can support a narrower portability claim if the third is unavailable; do not fabricate a missing result.

## Resource limit and timing

Initial aggregate cap: setup 2 GPU-hours, source 2, each target 1, focused profiling 0.5, reserve 1.5: total 8. This is a cap, not an estimate or quota. Count all GPU context lifetimes, including warmup/JIT. Optional devices use reserve or replace work. Forecast from the pilot; prune before extending.

Use randomized paired repeated runs, median/IQR and paired variability. CUDA events measure kernels; synchronized host timing measures the whole replay. Profile representative cases separately with nsys/ncu; headline times are unprofiled. Record GPU/driver/toolchain/backend versions, clocks, thermal/shared-device conditions and laptop power mode.

## Scalability and claim boundary

Cross-device portability, batch sweeps and CUDA grid sizes do not establish strong/weak resource scaling. Ask TAs about verified SM partitioning or request sharding on one/two identical GPUs, including coordination. Do not assume acceptance. Explain the parallel payload decomposition and memory/synchronization costs even when using library attention.

A fast maintenance kernel does not establish full-LLM speedup; apply Amdahl's bound and label replay gains accurately.
