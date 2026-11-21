# Copy or Keep?
## Cost-Aware KV-Cache Compaction Across Commodity GPUs

Updated 2026-11-17 by codex / gpt-6.1-sol. Selected by the user; team-wide agreement and feasibility checks remain pending. No experiments have run.

## What we will build

Given the same retained KV entries and original positions, compare physical compaction with masked storage. Implement a small capacity-aware rule that predicts when compaction repays its copy cost over subsequent attention steps. Calibrate on a reference RTX 4090, then adapt with four configurations on an RTX 3090 and an RTX 5070 Ti laptop (12 GB), conditional on access and software support.

The artifact is the adapter/controller, independent numerical oracle and reproducible replay harness. Reuse existing attention and index primitives; add a specialized copy kernel only when justified by profiling. Novelty is a specific hypothesis to check against prior work, not a claim that compaction or autotuning is new.

## How the team's feedback changed the plan

- H100 is optional. A 20 H100-hour estimate supplied by AI was not measured.
- Eight aggregate GPU-hours is the initial spending cap, not a predicted runtime, allocation or assignment quota.
- All three layouts/policies were replaced with two semantically equivalent storage paths plus the controller.
- RoPE re-rotation, in-place permutations, a new top-k policy and a production engine fork are outside the minimum scope.
- R4 owns the independent CPU oracle; R5 the model/calibration/controller. Neither needs personal GPU access.
- Device owners run shared configurations and return standard result files; they do not own all technical contributions.
- Extra offered devices get small optional movement checks, not another full sweep.

## Dates and first actions

Nov 17-18: assign roles; confirm devices/access and individual OpenReview accounts; define the interface; ask TAs about novelty and resource scaling. The vault calendar records registration as completed on Nov 4.
Nov 19: tiny numerical/backend/memory pilot and measured time forecast.
Nov 20-24: implementation and paper skeleton; freeze trace manifest.
Nov 25-29: bounded measurements; version submission data by Dec 1.
Dec 2-3: analysis and internal review.
Dec 4: submit, official deadline 23:59 (internal target 18:00).
Dec 5-12: reviews, rebuttal, discussion; justified extra checks separately versioned.
Dec 15: poster PDF 23:59.
Dec 18: venue; camera-ready/code 23:59.

## Technical ownership

| Role | Artifact | Personal GPU |
| --- | --- | --- |
| R1 | Runner, interface, source execution, environment/resource ledger | Main operator |
| R2 | Movement/library baselines, justified optimization and ablations | Shared runner sufficient |
| R3 | Attention/layout adapters, target reproduction and peak memory | Shared runner sufficient |
| R4 | CPU oracle, deterministic traces and numerical invariants | No |
| R5 | Cost model, calibration/controller and held-out analysis | No |

Names are unassigned. Each owner writes their method/results and reviews another component.

## Read next

01_Idea_and_Method.md: contract, costs, baselines and bounded matrix.
02_Roles_and_Tasks.md: ownership, hand-offs and deliverables.
03_Timeline.md: gate and dated milestones.
04_Course_Requirements.md: official brief and separate project choices.
05_Related_Work_and_Links.md: research and reuse decisions.
06_Risks_and_Open_Questions.md: access, compatibility, novelty and fallbacks.
task_board.csv: planned work; no task is claimed complete without evidence.
plan_overview.html: standalone visual map.

The course paper is English, double-blind, PPoPP 2026 template, up to 10 main-content pages. Strong/weak resource scaling requires an explicit accepted method; cross-GPU portability alone does not satisfy it.
