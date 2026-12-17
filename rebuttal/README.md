# Rebuttal for Paper #35 (NTU-PP-MiniConf 2026)

`rebuttal.tex` → `rebuttal.pdf`: the one-page author rebuttal. Its format is the same as the paper's (`acmart` + `sigplan` + `10pt`, two columns, anonymous). The sources of every number in it are listed in [NOTES.md](NOTES.md).

## Build
- Local: `pdflatex rebuttal.tex` (run it twice), or `latexmk -pdf rebuttal.tex`.
- Overleaf: New Project → Upload Project, with `rebuttal.tex` as the main file.

## Rules (reviewers and ACs may ignore a rebuttal that breaks them)
1. **One page in total**, figures, tables and references included. Anything past one page is not read.
2. **Do not change the format**: no `\vspace`, no smaller body text (`\small`, `\footnotesize`, ...), and no changes to margins, line spacing or column gap. Captions must be at least 9pt, and text in figures and tables at least 8pt.
3. **Stay anonymous**: no names, affiliations or links that identify the authors.
4. **No external links** to code, videos or extra results.
5. New results, figures and tables may answer the reviewers, but do not add new contributions unrelated to the reviews.
6. Upload it as the "Author Rebuttal" on OpenReview: one per paper, shared by the team. Deadline: Thu 12/10, 23:59.

## Promises made to reviewers (to do in the revised paper)
The rebuttal commits us to the following. Whoever revises the paper should work through this list.

| # | Reviewer | Promise | Starting point |
|---|---|---|---|
| 1 | zwvH W1/Q1 | Narrow the conclusion. With 16-token pages, Compact beats Masked from H=8. With a token-level index (page size 1), keeping survivors in place is at least as fast as Compact and avoids the copy's memory peak, but frees memory only with a token-level allocator. Add the "keep, page size 1" and "Masked, no sync" variants to the evaluation. | Rebuttal Table 1. Code: `src/layout_indexed.py`, arm `masked_nosync` in `src/bench_runner.py`. Data: `scripts/run_rebuttal_arms.sh` (RTX 5070 Ti, and since 2026-12-17 the RTX 4090 too: `results_raw/R2_rtx4090_e2e/arms`; at H=64 Masked is 1.67–3.73x Compact's time and keep-page-size-1 0.43–0.99x; Masked wins only at H=1, 7 of 12 traces). |
| 2 | zwvH W3/Q3 | Replace the single-budget memory result (0 of 280 cells Masked-only at 0.194 GiB) with a sweep over the reserve. Compact is first ruled out below 0.192 GiB/layer. At 0.150–0.185 GiB/layer, 20–38% of cells fit only Masked; the controller picks Masked in all such held-out cells with 0 violations. | NOTES.md rows for the budget sweep; `src/evaluation.py evaluate --budget-gib ...` |
| 3 | zwvH W4 | Try to add a full end-to-end decoding run (the rebuttal does not promise it; Qwen3-4B named as an example). The rebuttal only gives a projection: the non-attention step time (18.6–19.0 ms on the 5070 Ti) added to the replayed attention. | **Done 2026-12-17 on an RTX 4090, with Qwen3-8B itself** (fits in 24 GB, so no 4B stand-in): `scripts/e2e_decode.py` (step 5 of `bash scripts/run_e2e_4090.sh`) runs real decoding with per-layer SnapKV eviction, all 36 layers through FlashInfer, Compact vs Masked vs no eviction, 8K B=1/4 and 32K B=1, r=0.25/0.5, 10 paired repeats. Measured whole-run gain T_masked/T_compact at H=64: **1.03–1.18x** (8K B=1: 1.048/1.031; 8K B=4: 1.164/1.103; 32K B=1: 1.181/1.111 for r=0.25/0.5); Compact is faster from H=1 at r=0.25 and from H=2 at r=0.5 (copy 0.7–5.4 ms). Masked's step costs the same as no eviction (within 0.4%). Compact and Masked agree (same greedy token on 97–100% of steps, NLL within 0.01). Projections on the same box: 1.05–2.07x (median 1.25, synthetic W 16.4/17.2 ms) and 1.04–1.90x (median 1.21, eager-HF W 20.5/22.4 ms); the measured cells are at the low end because the largest projected gains come from 64K / B=4-at-32K cells that do not fit next to the 8B weights. Data: `results_raw/R2_rtx4090_e2e/` (gitignored; `e2e/summary.csv`, `e2e/trials.csv`, `e2e/checks.json`). |
| 4 | zwvH minor | Say explicitly that we did not find why Masked fails the oracle check in the layer-35, 8K, r=25% real-trace cell (Section 5.1). | `docs/` finding F10 |
| 5 | zwvH minor | Reframe H2 as a finding (the uncalibrated source model already transfers across GPUs), not as a contribution. | Introduction contributions list; Section 5.3 |
| 6 | zwvH minor | Cut the numbers in the abstract down to the question, the main crossover result and the memory finding. | `paper/sections/abstract.tex` |

Not promised, but worth knowing:
- The controller-time numbers in the rebuttal (0.47 ms median per decision) were measured on the RTX 5070 Ti host. The same figure was charged to the RTX 3090 regret numbers, which is an approximation because that host's CPU differs.
- If T_ctrl goes into the paper, the controller's median regret becomes 1.0–2.3% instead of 0; always-Compact stays at 0.
