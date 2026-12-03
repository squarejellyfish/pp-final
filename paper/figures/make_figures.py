"""Regenerate every paper figure and the numbers quoted in the text from the
frozen 2026-12-02 results (results_raw/, see docs/paper-data-index.md).

    python paper/figures/make_figures.py            # from the repo root

Writes paper/figures/crossover.pdf and prints paper/figures/numbers.json.
Needs numpy + matplotlib. Uses src/contracts.py for the 4-outcome rule and the
same percentile bootstrap (10k resamples, seed 0) as src/evaluation.py.
"""
import collections
import csv
import glob
import json
import os
import statistics as st
import sys

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAW = os.path.join(ROOT, "results_raw")
OUT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))
import contracts as C  # noqa: E402

HS = [1, 2, 4, 8, 16, 32, 64]
BUDGET = 0.194
num = {}


def rows(path):
    return list(csv.DictReader(open(os.path.join(RAW, path))))


def boot_ci(x, n_boot=10_000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    est = x[rng.integers(0, x.size, size=(n_boot, x.size))].mean(axis=1)
    lo, hi = np.quantile(est, [0.025, 0.975])
    return float(lo), float(hi)


def paired(rs):
    """(trace, H) -> list of masked-minus-compact host-wall diffs, matched on (run_id, pair_idx)."""
    d = collections.defaultdict(dict)
    for r in rs:
        d[(r["trace_id"], int(r["H"]), r["run_id"], r["pair_idx"])][r["arm"]] = float(r["t_segment_host_wall_ms"])
    out = collections.defaultdict(list)
    for (t, h, _, _), v in d.items():
        if "compact" in v and "masked" in v:
            out[(t, h)].append(v["masked"] - v["compact"])
    return out


# ---------------------------------------------------------------- H1 (E1, synthetic dev)
cross = {r["trace_id"]: r for r in rows("E1_rtx4090/crossover_dev.csv")}
num["h1_dev_outcomes"] = collections.Counter(r["outcome"] for r in cross.values())
first_compact = {}
for t, r in cross.items():
    lo = json.loads(r["ci_lo_ms"])
    first_compact[t] = next((h for h, l in zip(HS, lo) if l > 0), None)
num["h1_dev_first_H_compact_resolved"] = first_compact

# ---------------------------------------------------------------- H1 (E1, real Qwen3-8B)
real = rows("E1_rtx4090_real/held_out/results.csv")
pr = paired(real)
real_out = {}
for t in sorted({k[0] for k in pr}):
    cis = {h: boot_ci(pr[(t, h)]) for h in HS}
    real_out[t] = {
        "outcome": C.classify_pointwise_ci_grid(cis),
        "mean_delta_ms": {h: float(np.mean(pr[(t, h)])) for h in HS},
        "ci": cis,
        "n_pairs": len(pr[(t, 1)]),
    }
num["h1_real"] = {t: {"outcome": v["outcome"], "d1": round(v["mean_delta_ms"][1], 2),
                      "d4": round(v["mean_delta_ms"][4], 2), "d64": round(v["mean_delta_ms"][64], 1),
                      "n": v["n_pairs"]} for t, v in real_out.items()}
num["h1_real_outcomes"] = collections.Counter(v["outcome"] for v in real_out.values())
err = collections.defaultdict(float)
for r in real:
    if r["max_abs_err_vs_oracle"] not in ("", "nan"):
        k = (r["trace_id"], r["arm"])
        err[k] = max(err[k], float(r["max_abs_err_vs_oracle"]))
num["real_oracle_max_abs_err"] = {f"{t}|{a}": round(v, 4) for (t, a), v in err.items()}

# ---------------------------------------------------------------- per-regime classification table (28 regimes)
OUTCODE = {"resolved_crossover": "X", "sampled_range_advantage": "A", "partially_resolved": "P",
           "insufficient_evidence": "I"}


def regime_cell(outcome, lo, hi):
    """Outcome letter, first H with Compact resolved faster, and the H values with Masked resolved faster."""
    first_c = next((h for h, l in zip(HS, lo) if l > 0), None)
    masked_h = [h for h, u in zip(HS, hi) if u < 0]
    s = OUTCODE[outcome] + (str(first_c) if first_c else "--")
    if masked_h:
        s += r"$^{\mathrm{m}" + ",".join(map(str, masked_h)) + "}$"
    return s


cells = {}
for t, r in cross.items():
    cells[t] = regime_cell(r["outcome"], json.loads(r["ci_lo_ms"]), json.loads(r["ci_hi_ms"]))
for t, v in real_out.items():
    cells[t] = regime_cell(v["outcome"], [v["ci"][h][0] for h in HS], [v["ci"][h][1] for h in HS])
num["regime_cells"] = cells


def c(t):
    return cells.get(t, r"$\cdot$")


tex = [r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
       r"\multicolumn{5}{@{}l}{\emph{Synthetic dev}} \\",
       r"$B$, $L$ & 25\%, cl. & 25\%, sc. & 50\%, cl. & 50\%, sc. \\", r"\midrule"]
for b in ("b1", "b4"):
    for l in ("l8k", "l32k", "l64k"):
        row = [c(f"dev_{b}_{l}_r{rr}_{p}") for rr in ("25", "50") for p in ("clustered", "scattered")]
        tex.append(f"{b[1]}, {l[1:].upper()} & " + " & ".join(row) + r" \\")
tex += [r"\midrule", r"\multicolumn{5}{@{}l}{\emph{Real Qwen3-8B} ($B=1$)} \\",
        r"Layer & 8K, 25\% & 8K, 50\% & 32K, 25\% & 32K, 50\% \\", r"\midrule"]
for ly in ("00", "17", "35"):
    row = [c(f"held_out_qwen3_l{ly}_b1_{l}_r{rr}_snapkv") for l in ("8k", "32k") for rr in ("25", "50")]
    tex.append(f"{int(ly)} & " + " & ".join(row) + r" \\")
tex += [r"\bottomrule", r"\end{tabular}"]
open(os.path.join(OUT, "regimes.tex"), "w").write("\n".join(tex) + "\n")

# ---------------------------------------------------------------- kernel-only break-even (dev, CUDA-event spans)
devr = rows("E1_rtx4090/dev/results.csv")
kd = collections.defaultdict(list)
for r in devr:
    kd[(r["trace_id"], r["arm"], int(r["H"]))].append(r)
kern = {}
for t in sorted({k[0] for k in kd}):
    g = st.median(float(x["t_index_ms"] or 0) + float(x["t_copy_ms"] or 0) for x in kd[(t, "compact", 1)])
    am = st.median(float(x["t_attn_cuda_sum_ms"]) for x in kd[(t, "masked", 64)])
    ac = st.median(float(x["t_attn_cuda_sum_ms"]) for x in kd[(t, "compact", 64)])
    kern[t] = round(g / ((am - ac) / 64), 2)
num["kernel_only_breakeven_H"] = kern

# ---------------------------------------------------------------- review re-analysis (multiplicity, GPU time,
# between-trace replication, page occupancy). Uses the pairing and bootstrap of src/evaluation.py, which
# reproduces E1_rtx4090/crossover_dev.csv exactly.
import evaluation as EV  # noqa: E402
import trace_gen as TG  # noqa: E402

GPU_COLS = ["t_index_ms", "t_copy_ms", "t_mask_build_ms", "t_mask_pack_ms", "t_step_mask_upd_sum_ms",
            "t_append_sum_ms", "t_attn_cuda_sum_ms"]  # every CUDA-event span; plan() is host-timed


def _f(x):
    try:
        v = float(x)
        return 0.0 if v != v else v
    except (TypeError, ValueError):
        return 0.0


def ev_rows(*patterns):
    out = []
    for pat in patterns:
        for p in sorted(glob.glob(os.path.join(RAW, pat))):
            out += EV.load_rows(p)
    for r in out:
        r["t_gpu_ms"] = sum(_f(r.get(c)) for c in GPU_COLS)
    return EV.usable(out)


def ci_grid(rs, col, alpha, n_boot):
    res = {}
    for tid in sorted({r["trace_id"] for r in rs}):
        ci, mean = {}, {}
        for i, h in enumerate(HS):
            d = EV.paired_differences(rs, tid, h, col)
            ci[h] = EV.bootstrap_ci(d, n_boot=n_boot, alpha=alpha, seed=i)
            mean[h] = float(d.mean())
        res[tid] = {"outcome": C.classify_pointwise_ci_grid(ci), "m": [h for h in HS if ci[h][1] < 0],
                    "c": [h for h in HS if ci[h][0] > 0], "mean": mean}
    return res


def ci_summary(res):
    return {"outcomes": dict(collections.Counter(v["outcome"] for v in res.values())),
            "masked_cells": sum(len(v["m"]) for v in res.values()),
            "max_H_masked": max((max(v["m"]) for v in res.values() if v["m"]), default=None),
            "regimes_compact_all_H_ge": {k: sum(all(h in v["c"] for h in HS if h >= k) for v in res.values())
                                         for k in (8, 16)},
            "regimes_compact_by_H4": sum(1 for v in res.values() if v["c"] and min(v["c"]) <= 4),
            "n_regimes": len(res)}


E1 = ev_rows("E1_rtx4090/dev/results.csv", "E1_rtx4090_real/held_out/results.csv")
FAM = 28 * len(HS)  # 28 regimes x 7 horizons
for tag, col in (("wall", "t_segment_host_wall_ms"), ("gpu", "t_gpu_ms")):
    num[f"h1_{tag}_pointwise"] = ci_summary(ci_grid(E1, col, 0.05, 10_000))
    num[f"h1_{tag}_bonferroni"] = ci_summary(ci_grid(E1, col, 0.05 / FAM, 200_000))

# second, independently generated trace for four dev configurations (the cal split)
dv = ci_grid(ev_rows("E1_rtx4090/dev/results.csv"), "t_segment_host_wall_ms", 0.05, 10_000)
cl = ci_grid(ev_rows("E1_rtx4090/cal/*/results.csv"), "t_segment_host_wall_ms", 0.05, 10_000)
num["cal_vs_dev"] = {t.replace("cal_", ""): {
    "same_outcome": v["outcome"] == dv[t.replace("cal_", "dev_")]["outcome"],
    "same_masked_H": v["m"] == dv[t.replace("cal_", "dev_")]["m"],
    "rel_diff_H64": round(abs(v["mean"][64] / dv[t.replace("cal_", "dev_")]["mean"][64] - 1), 4)}
    for t, v in cl.items()}


def arm_ratio_ranges(*patterns):
    """min/max over traces of median(masked)/median(compact), wall and GPU time, at H=1 and H=64."""
    med = collections.defaultdict(list)
    for r in ev_rows(*patterns):
        med[(r["trace_id"], r["arm"], int(r["H"]), "wall")].append(_f(r["t_segment_host_wall_ms"]))
        med[(r["trace_id"], r["arm"], int(r["H"]), "gpu")].append(r["t_gpu_ms"])
    tids = sorted({k[0] for k in med})
    return {f"{k}_H{h}": (round(min(st.median(med[(t, "masked", h, k)]) / st.median(med[(t, "compact", h, k)])
                                    for t in tids), 2),
                          round(max(st.median(med[(t, "masked", h, k)]) / st.median(med[(t, "compact", h, k)])
                                    for t in tids), 2))
            for k in ("wall", "gpu") for h in (1, 64)}


num["ratio_ranges"] = {"rtx4090": arm_ratio_ranges("E1_rtx4090/dev/results.csv", "E1_rtx4090/held_out/results.csv",
                                                   "E1_rtx4090_real/held_out/results.csv"),
                       "rtx3090": arm_ratio_ranges("E2_rtx3090/held_out/results.csv", "E2_rtx3090/held_out/*/results.csv"),
                       "rtx5070ti": arm_ratio_ranges("E2_rtx5070ti/held_out/results.csv",
                                                     "E2_rtx5070ti/held_out/*/results.csv")}

# page occupancy of the synthetic survivor sets, regenerated from the trace seeds (survivors are the
# first draws of each trace's generator, so payloads need not be rebuilt)
occ = {}
for cfg in TG.default_plan():
    rng = np.random.default_rng(cfg.rng_seed())
    tot = emp = full = 0
    for _ in range(cfg.B):
        s = TG.select_survivors(rng, cfg.L, int(round(cfg.r * cfg.L)), cfg.pattern, cfg.cluster_len)
        cnt = np.bincount(s // cfg.page_size, minlength=-(-cfg.L // cfg.page_size))
        tot, emp, full = tot + cnt.size, emp + int((cnt == 0).sum()), full + int((cnt == cfg.page_size).sum())
    occ[cfg.trace_id] = {"empty": emp / tot, "full": full / tot, "partial": (tot - emp - full) / tot}
num["page_occupancy"] = {
    f"{pat}_r{rr}": {k: (round(min(v[k] for t, v in occ.items() if t.endswith(f"r{rr}_{pat}")), 4),
                         round(max(v[k] for t, v in occ.items() if t.endswith(f"r{rr}_{pat}")), 4))
                     for k in ("empty", "full", "partial")}
    for pat in ("clustered", "scattered") for rr in ("25", "50")}

# page-table remap estimate on clustered traces: Compact's time minus its gather (same pages read, no copy)
remap = {}
for split in ("dev", "held_out"):
    by = collections.defaultdict(list)
    for r in ev_rows(f"E1_rtx4090/{split}/results.csv"):
        by[(r["trace_id"], r["arm"], int(r["H"]))].append(r)
    for t in sorted({k[0] for k in by if "clustered" in k[0]}):
        g = st.median(_f(r["t_copy_ms"]) for r in by[(t, "compact", 1)])
        tc = {h: st.median(_f(r["t_segment_host_wall_ms"]) for r in by[(t, "compact", h)]) for h in HS}
        tm = {h: st.median(_f(r["t_segment_host_wall_ms"]) for r in by[(t, "masked", h)]) for h in HS}
        remap[t] = {"gather_share": {h: g / tc[h] for h in (1, 8, 64)},
                    "min_masked_over_remap": min(tm[h] / (tc[h] - g) for h in HS)}
num["remap_clustered"] = {
    "gather_share_range": {h: (round(min(v["gather_share"][h] for v in remap.values()), 3),
                               round(max(v["gather_share"][h] for v in remap.values()), 3)) for h in (1, 8, 64)},
    "min_masked_over_remap": round(min(v["min_masked_over_remap"] for v in remap.values()), 2),
    "n_traces": len(remap)}

# ---------------------------------------------------------------- memory (isolated subprocesses)
mem = {}
for split in ("E1_rtx4090/dev", "E1_rtx4090/held_out", "E1_rtx4090/cal", "E1_rtx4090_real/held_out"):
    for r in rows(split + "/memory_isolated.csv"):
        k = (r["trace_id"], r["arm"], int(r["H"]))
        mem[k] = max(mem.get(k, 0.0), float(r["peak_alloc_gib"]) - float(r["baseline_alloc_gib"]))
traces = sorted({k[0] for k in mem})
only_masked = [t for t in traces if all(mem[(t, "masked", h)] <= BUDGET < mem[(t, "compact", h)] for h in [64])]
both_ok = [t for t in traces if mem[(t, "compact", 64)] <= BUDGET]
num["mem_traces"] = len(traces)
num["mem_only_masked_feasible_at_H64"] = only_masked
num["mem_both_feasible_at_H64"] = len(both_ok)
num["mem_tightest_compact_feasible"] = max((mem[(t, "compact", 64)], t) for t in both_ok)
ratios = [mem[(t, "compact", 64)] / mem[(t, "masked", 64)] for t in traces]
num["mem_compact_over_masked_ratio_range"] = (round(min(ratios), 3), round(max(ratios), 3))

# ---------------------------------------------------------------- cost breakdown (E1 dev)
COMP = [("t_index_ms", "index"), ("t_copy_ms", "gather"), ("t_mask_build_ms", "mask build"),
        ("t_init_plan_ms", "first plan"), ("t_append_sum_ms", "append"),
        ("t_step_mask_upd_sum_ms", "mask update"), ("t_replan_sum_ms", "re-plan"),
        ("t_attn_cuda_sum_ms", "attention")]
dev = rows("E1_rtx4090/dev/results.csv")
BD_CELLS = ["dev_b1_l8k_r50_clustered", "dev_b4_l64k_r50_scattered"]
BD_H = 16
bd = {}
for t in BD_CELLS:
    for arm in ("compact", "masked"):
        sel = [r for r in dev if r["trace_id"] == t and r["arm"] == arm and int(r["H"]) == BD_H]
        bd[(t, arm)] = {lab: st.median(float(r[c] or 0) for r in sel) for c, lab in COMP}
        bd[(t, arm)]["host wall"] = st.median(float(r["t_segment_host_wall_ms"]) for r in sel)
num["breakdown_H16"] = {f"{t}|{a}": {k: round(v, 2) for k, v in d.items()} for (t, a), d in bd.items()}

# ---------------------------------------------------------------- E3 scaling
g = collections.defaultdict(list)
for r in rows("E3_rtx3090x2/scaling.csv"):
    mode = "strong" if "strong" in r["trace_id"] else "weak"
    g[(mode, r["arm"], int(r["num_resources_P"]))].append((float(r["t_segment_host_wall_ms"]), float(r["t_coord_ms"])))
sc = {}
for arm in ("compact", "masked"):
    s1, s2 = (st.median(x for x, _ in g[("strong", arm, p)]) for p in (1, 2))
    w1, w2 = (st.median(x for x, _ in g[("weak", arm, p)]) for p in (1, 2))
    sc[arm] = {"T1": round(s1, 1), "T2": round(s2, 1), "S2": round(s1 / s2, 3), "E2": round(s1 / s2 / 2, 3),
               "W1": round(w1, 1), "W2": round(w2, 1), "Ew2": round(w1 / w2, 3),
               "coord_max_ms": round(max(c for k, v in g.items() if k[1] == arm for _, c in v), 3)}
num["e3"] = sc

# ---------------------------------------------------------------- E4 nsys
e4 = {}
for arm in ("compact", "masked"):
    ks = rows(f"E4/nsys_{arm}_b4_l32768_h16_cuda_gpu_kern_sum.csv")
    tot = sum(float(k["Total Time (ns)"]) for k in ks)
    def pick(sub):
        return sum(float(k["Total Time (ns)"]) for k in ks if sub in k["Name"]) / 1e6
    e4[arm] = {"total_ms": round(tot / 1e6, 2), "attn_ms": round(pick("BatchPrefillWithPagedKVCacheKernel"), 2),
               "gather_ms": round(pick("vectorized_gather_kernel"), 2), "index_copy_ms": round(pick("index_copy"), 2),
               "merge_ms": round(pick("MergeStates"), 2), "packbits_ms": round(pick("SegmentPackBits"), 3),
               "attn_calls": sum(int(k["Instances"]) for k in ks if "BatchPrefillWithPagedKVCacheKernel" in k["Name"])}
num["e4"] = e4

# ---------------------------------------------------------------- environment + ledger
env = {}
for tag, d in (("rtx4090", "E1_rtx4090"), ("rtx3090", "E2_rtx3090"), ("rtx5070ti", "E2_rtx5070ti")):
    s = json.load(open(sorted(glob.glob(f"{RAW}/{d}/*/stream.json"))[-1]))
    env[tag] = {"stream_gbps": round(s["d2d_copy_gbps_read_plus_write"], 1)}
num["env"] = env
num["gpu_hours_total"] = round(sum(float(r["gpu_hours_billed"])
                                   for f in glob.glob(f"{RAW}/**/gpu_ledger.csv", recursive=True)
                                   for r in csv.DictReader(open(f))), 3)

# ---------------------------------------------------------------- H2 tables
h2 = {}
for tgt in ("rtx3090", "rtx5070ti"):
    for b in ("0.194", "2.0"):
        rs = {r["policy"]: r for r in rows(f"E2_{tgt}/eval_budget{b}/regret_summary.csv")}
        am = {r["baseline"]: r["N_amort"] for r in rows(f"E2_{tgt}/eval_budget{b}/amortization.csv")}
        h2[f"{tgt}@{b}"] = {p: {"med": float(r["median_regret"]), "max": float(r["max_regret"]),
                                "mean": float(r["mean_regret"]), "viol": float(r["feasibility_violation_rate"]),
                                "C_cal_s": float(r["C_cal_s"]), "n": int(r["n_cells"])} for p, r in rs.items()}
        h2[f"{tgt}@{b}"]["N_amort"] = am
num["h2"] = h2

# Fixed horizon rules (Table 5 extra rows), evaluated from the always-* decisions on the same cells.
RULES = {"masked_iff_H_le_2": lambda h, r: h <= 2, "masked_iff_H1_r50": lambda h, r: h == 1 and r == 50}
h2r = {}
for tgt in ("rtx3090", "rtx5070ti"):
    for b in ("0.194", "2.0"):
        ds = rows(f"E2_{tgt}/eval_budget{b}/decisions.csv")
        T = {(d["trace_id"], int(d["H"]), d["policy"][7:]): float(d["T_choice_ms"])
             for d in ds if d["policy"] in ("always_compact", "always_masked")}
        star = {(d["trace_id"], int(d["H"])): float(d["T_star_ms"]) for d in ds}
        for name, f in RULES.items():
            reg = [(T[(t, h, "masked" if f(h, int(t.split("_r")[1][:2])) else "compact")] - s) / s
                   for (t, h), s in star.items()]
            h2r[f"{tgt}@{b}|{name}"] = {"med": round(st.median(reg) * 100, 2), "max": round(max(reg) * 100, 2)}
num["h2_rules"] = h2r

# ================================================================= figures
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 6.5, "pdf.fonttype": 42})

# Fig: paired Delta T(H) on dev, split by retention (full width)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.05), sharey=True)
cmap = plt.get_cmap("tab10")
# One colour per (B, L) and one line style per survivor pattern, identical in both panels.
BL = [("b1", "l8k"), ("b1", "l32k"), ("b1", "l64k"), ("b4", "l8k"), ("b4", "l32k"), ("b4", "l64k")]
COL = {bl: cmap(i) for i, bl in enumerate(BL)}
LS = {"clustered": "-", "scattered": "--"}
for ax, rr in zip(axes, ("r25", "r50")):
    for t in sorted(t for t in cross if f"_{rr}_" in t):
        r = cross[t]
        _, b, l, _, p = t.split("_")
        md, lo, hi = (np.array(json.loads(r[k])) for k in ("mean_delta_ms", "ci_lo_ms", "ci_hi_ms"))
        ax.plot(HS, md, marker="o", ms=2.5, lw=0.9, color=COL[(b, l)], ls=LS[p])
        ax.fill_between(HS, lo, hi, color=COL[(b, l)], alpha=0.25, lw=0)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xscale("log", base=2)
    ax.set_yscale("symlog", linthresh=10, linscale=0.6)
    ax.set_yticks([-10, 0, 10, 100, 1000])
    ax.set_yticklabels(["$-10$", "0", "10", "100", "1000"])
    ax.set_xticks(HS)
    ax.set_xticklabels([str(h) for h in HS])
    ax.set_xlabel("reuse horizon $H$ (decode steps)")
    ax.set_title(f"retention $r$ = {rr[1:]}%")
    ax.grid(alpha=0.25, lw=0.4)
from matplotlib.lines import Line2D  # noqa: E402
handles = [Line2D([], [], color=COL[(b, l)], marker="o", ms=2.5, lw=0.9,
                  label=f"B={b[1]}, L={l[1:].upper()}") for b, l in BL]
handles += [Line2D([], [], color="k", lw=0.9, ls=LS[p], label=lab)
            for p, lab in (("clustered", "clustered"), ("scattered", "scattered"))]
axes[1].legend(handles=handles, frameon=False, handlelength=1.8, loc="center left", bbox_to_anchor=(1.0, 0.5))
axes[0].set_ylabel(r"$\Delta T(H)$ (ms)")
fig.tight_layout(pad=0.3, w_pad=0.5)
fig.savefig(os.path.join(OUT, "crossover.pdf"))

json.dump(num, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=str)
print(json.dumps(num, indent=1, default=str))
