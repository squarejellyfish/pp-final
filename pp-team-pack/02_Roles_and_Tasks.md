# 02 Roles and Tasks
Updated 2026-11-17 by codex / gpt-6.1-sol. Five role placeholders; people and team-wide agreement remain unconfirmed.

| Role | Technical work | Deliverable |
| --- | --- | --- |
| R1 | Interface, versioned traces/results, runner, resource ledger, device/access manifest, source execution and focused profiling | Tiny pilot Nov 19; manifest/runner Nov 24; submission data Dec 1 |
| R2 | Preallocated payload/index baselines, memory/synchronization analysis, justified optimized copy variant and ablations | Movement path Nov 23; writes movement method/results |
| R3 | Compact/masked attention adapters, mask packing/planning, append handling, peak memory, target environment reproduction | Small backend gate Nov 19; integrated replay Nov 24 |
| R4 | Independent float64 CPU oracle, deterministic trace generation, exact mapping/position invariants and error analysis | Oracle Nov 22; validates paths before sweep |
| R5 | Small source model, fixed four-configuration target protocol, capacity-aware controller, held-out regret and calibration amortization | Controller/protocol Nov 24; analysis Dec 2 |

## Fair access and collaboration

R4 and R5 require no personal GPU. Their CPU software and analysis are substantial technical artifacts, not only writing. R2/R3 submit configurations to R1 or device owners. Device owners operate jobs; they do not inherit every GPU-dependent responsibility. No credential sharing.

Everyone reads the closest related work, writes the section for their component, reviews another component, helps with paper/poster/rebuttal and documents their contribution for camera-ready.

## Interface before parallel implementation

A trace identifies original token positions, survivor IDs, Q/K/V shape/dtype, pattern, horizon and append/eviction schedule. Hash the trace and survivor list. Each result includes hardware/backend/version, arm, timing boundary, metadata/copy/planning/attention/decision times, memory accounting, errors and context lifetime.

R4 supplies tiny reference cases to R2/R3; R2/R3 supply equivalent layouts to the runner; R1 supplies common raw data to R5; R5's actual decisions return through the runner. Version interface changes and notify the team using its existing channel. This pack sends no messages.

## Writing and release

Skeleton by Nov 20. Owners draft from Nov 22. Full draft Dec 2, internal review Dec 3, submission Dec 4. Allocate submission, anonymity and release operations to an agreed person before the gate. Keep names/contact details out of the blind paper and this shareable pack. Code release and camera-ready are due Dec 18.
