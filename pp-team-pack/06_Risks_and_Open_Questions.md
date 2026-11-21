# 06 Risks and Open Questions
Updated 2026-11-17 by codex / gpt-6.1-sol.

| Risk | Response |
| --- | --- |
| Weak novelty against DiffKV/ThinKV/autotuning | Defend the specific decision/calibration/capacity delta; obtain TA feedback |
| Masked backend fails or is slower for unrelated reasons | Tiny common-backend gate; label backend differences; no automatic custom-attention rewrite |
| Laptop or target stack unavailable | Supported substitute or narrower two-platform result; movement-only data labelled separately |
| Peak scratch exceeds budget | Count actual allocations/reservations; reject infeasible paths |
| Claimed savings ignore calibration | Include initialization, repeats, controller/switch cost and calibration amortization |
| Work concentrates on GPU owners | R4 independent CPU oracle and R5 controller/model; standardized shared execution |
| Sweep exceeds quota | Pilot forecast; prune within initial eight aggregate GPU-hour cap |
| Cheap bandwidth rule already wins | Report that result; do not claim a useful new controller |
| Portability mistaken for resource scaling | Separate TA-approved SM partitioning or identical-device request-sharding experiment |
| Submission/rebuttal inconsistency | Version Dec 1 submission data and any justified later checks |

## Open checks

- [ ] Team-wide scope agreement and R1-R5 assignment.
- [x] Registration task recorded complete in the Nov 4 vault calendar.
- [ ] Confirm individual institutional OpenReview accounts.
- [ ] Exact device identities, accessible GPUs, actual free memory and eligible quota.
- [ ] Identify the offered RTX 6000 generation.
- [ ] Laptop Linux/WSL, driver/toolchain and compact/masked backend work.
- [ ] Tiny paths pass an independent oracle, including position/mask/append behavior.
- [ ] Peak memory and per-cell context times measured.
- [ ] Source/target calibration and held-out trace manifest frozen.
- [ ] Concrete novelty delta and resource-scaling method discussed with TAs.
- [ ] Submission/release owner assigned.

## Fallback

Replace an unavailable target; use two full-stack platforms if necessary. If masking fails, narrow to movement-only work and reassess novelty. Optional older-GPU movement checks must use compatible toolchains, not extend every backend requirement. Do not automatically switch topic or claim missing measurements.
