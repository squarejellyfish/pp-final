"""Impl-B statistics: crossover CIs, source fit, target adaptation, held-out regret, amortization.

Consumes Impl-A's ``results.csv`` / ``memory_isolated.csv`` (column names from ``contracts``)
plus the frozen ``manifest_v1.json``.

    # H1: pointwise 95% bootstrap CIs of paired masked-minus-compact per trace, 4-outcome class
    python src/evaluation.py crossover --results R.csv --manifest M.json --out crossover.csv

    # Freeze the 4090 source model on dev cells
    python src/evaluation.py fit --results R4090.csv --manifest M.json --out model_4090.json

    # Low-rank target adaptation on cal cells (rank check + condition numbers in the JSON)
    python src/evaluation.py adapt --source model_4090.json --results R3090.csv \
        --manifest M.json --out model_3090.json

    # H2: held-out regret / feasibility / amortization vs comparators on one target GPU
    python src/evaluation.py evaluate --results R3090.csv --memory MEM3090.csv --manifest M.json \
        --source model_4090.json --adapted model_3090.json --budget-gib 0.194 \
        --c-cal-s 312.5 --bw-ratio 1.08 --out-dir eval_3090/
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import contracts as C  # noqa: E402
from cost_controller import (ARMS, CostModel, LinearCostModel, MemoryParams, Observation,  # noqa: E402
                             Workload, adapt_low_rank, fit_linear_model, load_model, select_layout)
from trace_io import load_manifest, manifest_index, validate_rows_against_manifest  # noqa: E402

DEFAULT_TIME_COL = "t_segment_host_wall_ms"
INIT_COL = "t_init_maint_total_ms"

# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------

_INT = {"B", "L_orig_max", "H", "pair_idx", "num_resources_P", "replicate_id", "sm_clock_mhz",
        "mem_clock_mhz", "gpu_temp_c"}
_BOOL = {"feasible", "has_nan_inf", "scratch_planes_coexist_bool", "device_oom_bool",
         "sim_budget_exceeded_bool"}


_STR = {"trace_id", "trace_sha256", "run_id", "env_id", "resource_id", "git_sha", "gpu_name", "sm_arch",
        "backend", "kernel_names_dispatched", "split", "timing_scope", "pattern", "budget_definition",
        "arm", "arm_order", "budget_rejection_type", "schema_version", "exp_id", "notes"}


def _coerce(k: str, v: str):
    if v is None or k in _STR:
        return v
    if k in _BOOL:
        return str(v).strip().lower() in ("1", "true", "yes")
    if k in _INT:
        return int(float(v))
    try:
        return float(v)
    except ValueError:
        return v


def load_rows(path: Path | str) -> List[Dict[str, object]]:
    with open(path, newline="") as f:
        return [{k: _coerce(k, v) for k, v in row.items()} for row in csv.DictReader(f)]


def write_rows(path: Path | str, rows: Sequence[Mapping[str, object]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols: List[str] = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v) if isinstance(v, (list, dict, tuple)) else v) for k, v in r.items()})
    return path


def usable(rows: Iterable[Mapping[str, object]]) -> List[Mapping[str, object]]:
    """Drop NaN rows. ``feasible`` on latency rows is only bench_runner's analytic peak estimate and
    every arm is timed regardless, so it must not hide latency: capacity comes from the measured
    ``memory_isolated.csv`` (`measured_feasibility`)."""
    return [r for r in rows if not r.get("has_nan_inf", False)]


# ---------------------------------------------------------------------------
# Aggregation and paired statistics
# ---------------------------------------------------------------------------

CellKey = Tuple[str, str, int]  # (trace_id, arm, H)


@dataclass
class Cell:
    T_ms: float  # median measured segment time
    init_ms: float
    n: int
    values: List[float] = field(default_factory=list)


def aggregate(rows: Sequence[Mapping[str, object]], time_col: str = DEFAULT_TIME_COL) -> Dict[CellKey, Cell]:
    buckets: Dict[CellKey, List[Mapping[str, object]]] = {}
    for r in usable(rows):
        buckets.setdefault((str(r["trace_id"]), str(r["arm"]), int(r["H"])), []).append(r)
    out = {}
    for k, rs in buckets.items():
        vals = [float(r[time_col]) for r in rs]
        out[k] = Cell(float(np.median(vals)), float(np.median([float(r[INIT_COL]) for r in rs])), len(rs), vals)
    return out


def paired_differences(rows: Sequence[Mapping[str, object]], trace_id: str, H: int,
                       time_col: str = DEFAULT_TIME_COL) -> np.ndarray:
    """Delta_p(H) = T_masked,p - T_compact,p matched on (run_id, pair_idx) (spec 5.2).

    ``pair_idx`` restarts at 0 in every bench run, so pairs from repeated runs of the same trace
    are kept apart by ``run_id``.  Two rows for the same (run_id, pair_idx, arm) are a duplicate
    and raise instead of one silently overwriting the other.
    """
    by_pair: Dict[Tuple[str, int], Dict[str, float]] = {}
    for r in usable(rows):
        if str(r["trace_id"]) == trace_id and int(r["H"]) == H:
            key = (str(r.get("run_id") or ""), int(r["pair_idx"]))
            arm = str(r["arm"])
            slot = by_pair.setdefault(key, {})
            if arm in slot:
                raise C.ContractError(f"duplicate latency row for trace {trace_id!r} H={H} "
                                      f"run_id={key[0]!r} pair_idx={key[1]} arm={arm!r}")
            slot[arm] = float(r[time_col])
    d = [by_pair[k]["masked"] - by_pair[k]["compact"] for k in sorted(by_pair)
         if "masked" in by_pair[k] and "compact" in by_pair[k]]
    return np.asarray(d, dtype=np.float64)


def bootstrap_ci(x: np.ndarray, n_boot: int = 10_000, alpha: float = 0.05, seed: int = 0,
                 stat: Callable[[np.ndarray], np.ndarray] = None) -> Tuple[float, float]:
    """Percentile bootstrap CI of the mean (or ``stat`` applied along axis 1)."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 2:
        raise C.ContractError("bootstrap needs >= 2 paired samples")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    samples = x[idx]
    est = samples.mean(axis=1) if stat is None else stat(samples)
    lo, hi = np.quantile(est, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def crossover_report(rows: Sequence[Mapping[str, object]], H_grid: Optional[Sequence[int]] = None,
                     time_col: str = DEFAULT_TIME_COL, n_boot: int = 10_000, seed: int = 0,
                     noise_seg_ms: float = 0.0) -> List[Dict[str, object]]:
    """Per trace: pointwise 95% CI per H, the 4-outcome class, and point-estimate brackets."""
    traces = sorted({str(r["trace_id"]) for r in usable(rows)})
    out = []
    for tid in traces:
        hs = sorted({int(r["H"]) for r in usable(rows) if str(r["trace_id"]) == tid})
        if H_grid is not None:
            hs = [h for h in hs if h in set(H_grid)]
        ci: Dict[int, Tuple[float, float]] = {}
        mean: Dict[int, float] = {}
        n_pairs: Dict[int, int] = {}
        for i, h in enumerate(hs):
            d = paired_differences(rows, tid, h, time_col)
            if d.size < 2:
                continue
            ci[h] = bootstrap_ci(d, n_boot=n_boot, seed=seed + i)
            mean[h] = float(d.mean())
            n_pairs[h] = int(d.size)
        if not ci:
            continue
        brackets = C.find_cumulative_brackets(sorted(mean), mean, noise_seg_ms)
        out.append({
            "trace_id": tid,
            "outcome": C.classify_pointwise_ci_grid(ci),
            "ci_label": "pointwise_95_percentile_bootstrap",
            "H": sorted(ci),
            "mean_delta_ms": [mean[h] for h in sorted(ci)],
            "ci_lo_ms": [ci[h][0] for h in sorted(ci)],
            "ci_hi_ms": [ci[h][1] for h in sorted(ci)],
            "n_pairs": [n_pairs[h] for h in sorted(ci)],
            "point_brackets": [(b.h_lo, b.h_hi, b.direction) for b in brackets],
        })
    return out


# ---------------------------------------------------------------------------
# Observations for fitting
# ---------------------------------------------------------------------------

def observations(rows: Sequence[Mapping[str, object]], manifest: Mapping[str, object],
                 splits: Sequence[str], time_col: str = DEFAULT_TIME_COL) -> List[Observation]:
    validate_rows_against_manifest(rows, manifest)
    idx = manifest_index(manifest)
    obs = []
    for (tid, arm, H), cell in sorted(aggregate(rows, time_col).items()):
        e = idx[tid]
        if e["split"] not in splits:
            continue
        obs.append(Observation(Workload.from_manifest_entry(e, H), arm, cell.init_ms, cell.T_ms, tid))
    return obs


# ---------------------------------------------------------------------------
# Policies, regret, amortization (spec 4.4)
# ---------------------------------------------------------------------------

@dataclass
class Policy:
    name: str
    decide: Callable[[Workload], str]
    C_cal_s: float = 0.0


def controller_policy(name: str, model: CostModel, budget_gib: float, noise_seg_ms: float,
                      mem: MemoryParams = MemoryParams(), C_cal_s: float = 0.0) -> Policy:
    return Policy(name, lambda wl: select_layout(wl, model, budget_gib, noise_seg_ms, mem=mem).path, C_cal_s)


def fixed_policy(arm: str) -> Policy:
    return Policy(f"always_{arm}", lambda wl: arm, 0.0)


JoinKey = Tuple[str, str, str, str, str, int]  # (env_id, resource_id, trace_id, trace_sha256, arm, H)
JOIN_COLUMNS = ("env_id", "resource_id", "trace_id", "trace_sha256", "arm", "H")


def join_key(row: Mapping[str, object], what: str) -> JoinKey:
    """The spec 2.5 composite key, the same one as ``LatencyRow/IsolatedMemoryRow.join_key()``."""
    missing = [c for c in JOIN_COLUMNS if row.get(c) is None or str(row.get(c)) == ""]
    if missing:
        raise C.ContractError(f"{what} row lacks join column(s) {missing}: {dict(row)!r}")
    return (str(row["env_id"]), str(row["resource_id"]), str(row["trace_id"]), str(row["trace_sha256"]),
            str(row["arm"]), int(row["H"]))


def measured_feasibility(latency_rows: Sequence[Mapping[str, object]], mem_rows: Sequence[Mapping[str, object]],
                         budget_gib: float, use: str = "alloc") -> Dict[CellKey, bool]:
    """(trace, arm, H) -> incremental peak (peak - baseline) <= budget and no device OOM.

    Isolated-memory evidence is joined N:1 on the full composite key
    ``(env_id, resource_id, trace_id, trace_sha256, arm, H)``.  Replicates of one key are combined
    conservatively (feasible only if every replicate is).  A latency row without a matching memory
    record, or latency rows for one (trace, arm, H) cell that come from more than one
    environment / resource / trace hash, raise ``ContractError``: missing or mismatched evidence
    is never treated as feasible.
    """
    mem: Dict[JoinKey, bool] = {}
    for m in mem_rows:
        if str(m.get("arm")) not in ARMS:
            raise C.ContractError(f"invalid arm in memory row: {m.get('arm')!r}")
        key = join_key(m, "memory")
        inc = float(m[f"peak_{use}_gib"]) - float(m[f"baseline_{use}_gib"])
        ok = inc <= budget_gib and not m.get("device_oom_bool", False)
        mem[key] = mem.get(key, True) and ok
    out: Dict[CellKey, bool] = {}
    identity: Dict[CellKey, JoinKey] = {}
    for r in usable(latency_rows):
        key = join_key(r, "latency")
        cell = (key[2], key[4], key[5])
        if identity.setdefault(cell, key) != key:
            raise C.ContractError(f"latency rows for cell {cell!r} mix identities {identity[cell]!r} and {key!r}")
        if key not in mem:
            raise C.ContractError(f"missing isolated memory record for latency key {key!r}")
        out[cell] = mem[key]
    return out


def evaluate_policies(policies: Sequence[Policy], cells: Mapping[CellKey, Cell],
                      manifest: Mapping[str, object], feasible: Mapping[CellKey, bool],
                      split: str = "held_out") -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    """Return (summary rows per policy, decision rows per policy x (trace, H)).

    Hindsight-best-feasible T* = min over measured-feasible arms.  A policy choosing an arm that
    is measured infeasible (or "infeasible" while some arm was feasible) is a feasibility
    violation; its regret is not defined and it is excluded from the regret statistics.
    """
    idx = manifest_index(manifest)
    traces_H = sorted({(t, h) for (t, a, h) in cells if idx[t]["split"] == split})
    decisions, summary = [], []
    for pol in policies:
        regrets, saved_vs, violations, n = [], [], 0, 0
        for tid, H in traces_H:
            meas = {a: cells[(tid, a, H)].T_ms for a in ARMS if (tid, a, H) in cells}
            missing = [a for a in meas if (tid, a, H) not in feasible]
            if missing:
                raise C.ContractError(f"no measured feasibility for {tid!r} H={H} arm(s) {missing}")
            feas = {a: a in meas and feasible[(tid, a, H)] for a in ARMS}
            feas_arms = [a for a in ARMS if feas[a]]
            if not feas_arms:
                continue
            n += 1
            t_star = min(meas[a] for a in feas_arms)
            wl = Workload.from_manifest_entry(idx[tid], H)
            choice = pol.decide(wl)
            violated = choice not in feas_arms
            reg = None if violated else (meas[choice] - t_star) / t_star
            violations += int(violated)
            if reg is not None:
                regrets.append(reg)
            decisions.append({"policy": pol.name, "trace_id": tid, "H": H, "choice": choice,
                              "hindsight": min(feas_arms, key=lambda a: meas[a]),
                              "T_choice_ms": meas.get(choice), "T_star_ms": t_star,
                              "regret_rel": reg, "feasibility_violation": violated})
        r = np.asarray(regrets) if regrets else np.asarray([np.nan])
        summary.append({
            "policy": pol.name, "n_cells": n, "C_cal_s": pol.C_cal_s,
            "median_regret": float(np.nanmedian(r)),
            "iqr_regret": float(np.nanpercentile(r, 75) - np.nanpercentile(r, 25)),
            "max_regret": float(np.nanmax(r)),
            "mean_regret": float(np.nanmean(r)),
            "feasibility_violation_rate": violations / n if n else float("nan"),
        })
    return summary, decisions


def amortization(decisions: Sequence[Mapping[str, object]], policy: str, baseline: str,
                 C_cal: Mapping[str, float]) -> Dict[str, object]:
    """N_amort(pi vs b) = (C_cal(pi) - C_cal(b)) / mean T saved per replay, both in seconds."""
    by = {(d["policy"], d["trace_id"], d["H"]): d for d in decisions}
    saved = []
    for (p, tid, H), d in by.items():
        if p != policy:
            continue
        b = by.get((baseline, tid, H))
        if b is None or d["T_choice_ms"] is None or b["T_choice_ms"] is None:
            continue
        if d["feasibility_violation"] or b["feasibility_violation"]:
            continue
        saved.append((float(b["T_choice_ms"]) - float(d["T_choice_ms"])) / 1e3)
    mean_saved = float(np.mean(saved)) if saved else float("nan")
    dc = float(C_cal[policy]) - float(C_cal[baseline])
    if not saved or mean_saved <= 0:
        n_amort = float("inf")
    else:
        n_amort = max(dc, 0.0) / mean_saved
    return {"policy": policy, "baseline": baseline, "delta_C_cal_s": dc, "mean_saved_s": mean_saved,
            "n_cells": len(saved), "N_amort": n_amort}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _dump(path: Path | str, doc) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, default=float) + "\n")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--time-col", default=DEFAULT_TIME_COL)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("crossover")
    c.add_argument("--results", required=True)
    c.add_argument("--manifest", required=True)
    c.add_argument("--n-boot", type=int, default=10_000)
    c.add_argument("--noise-seg-ms", type=float, default=0.0)
    c.add_argument("--out", required=True)

    f = sub.add_parser("fit")
    f.add_argument("--results", required=True)
    f.add_argument("--manifest", required=True)
    f.add_argument("--splits", default="dev")
    f.add_argument("--ridge", type=float, default=1e-3)
    f.add_argument("--t-ctrl-ms", type=float, default=0.0)
    f.add_argument("--out", required=True)

    a = sub.add_parser("adapt")
    a.add_argument("--source", required=True)
    a.add_argument("--results", required=True)
    a.add_argument("--manifest", required=True)
    a.add_argument("--out", required=True)

    e = sub.add_parser("evaluate")
    e.add_argument("--results", required=True)
    e.add_argument("--memory", required=True)
    e.add_argument("--manifest", required=True)
    e.add_argument("--source", required=True, help="frozen 4090 model JSON (unchanged-source comparator)")
    e.add_argument("--adapted", required=True, help="low-rank adapted target model JSON")
    e.add_argument("--per-device", default=None, help="optional per-device fit JSON (comparator 5)")
    e.add_argument("--budget-gib", type=float, required=True)
    e.add_argument("--noise-seg-ms", type=float, default=0.0)
    e.add_argument("--c-cal-s", type=float, required=True, help="total target calibration cost (s)")
    e.add_argument("--bw-ratio", type=float, default=None, help="BW_4090 / BW_target from STREAM D2D")
    e.add_argument("--c-cal-bw-s", type=float, default=1.0, help="cost of the STREAM microbenchmark (s)")
    e.add_argument("--c-cal-per-device-s", type=float, default=0.0)
    e.add_argument("--split", default="held_out")
    e.add_argument("--out-dir", required=True)

    args = ap.parse_args(argv)
    manifest = load_manifest(args.manifest)
    rows = load_rows(args.results)
    validate_rows_against_manifest(rows, manifest)

    if args.cmd == "crossover":
        rep = crossover_report(rows, time_col=args.time_col, n_boot=args.n_boot, noise_seg_ms=args.noise_seg_ms)
        write_rows(args.out, rep)
        for r in rep:
            print(f"{r['trace_id']:<40} {r['outcome']}")
    elif args.cmd == "fit":
        obs = observations(rows, manifest, args.splits.split(","), args.time_col)
        model = fit_linear_model(obs, ridge=args.ridge, t_ctrl_ms=args.t_ctrl_ms,
                                 meta={"results": str(args.results), "time_col": args.time_col,
                                       "splits": args.splits})
        _dump(args.out, model.to_json())
        print(json.dumps(model.meta["fit"], indent=2))
    elif args.cmd == "adapt":
        source = load_model(args.source)
        obs = observations(rows, manifest, ["cal"], args.time_col)
        model = adapt_low_rank(source, obs)
        _dump(args.out, model.to_json())
        print(json.dumps(model.report, indent=2))
    else:
        mem_rows = load_rows(args.memory)
        cells = aggregate(rows, args.time_col)
        feas = measured_feasibility(rows, mem_rows, args.budget_gib)
        source = load_model(args.source)
        adapted = load_model(args.adapted)
        B, nz = args.budget_gib, args.noise_seg_ms
        pols = [
            controller_policy("low_rank_adapted", adapted, B, nz, C_cal_s=args.c_cal_s),
            fixed_policy("compact"),
            fixed_policy("masked"),
            controller_policy("unchanged_source", source, B, nz),
        ]
        if args.bw_ratio is not None and isinstance(source, LinearCostModel):
            pols.append(controller_policy("bw_rescaled", source.bw_rescaled(args.bw_ratio), B, nz,
                                          C_cal_s=args.c_cal_bw_s))
        if args.per_device:
            pols.append(controller_policy("per_device_fit", load_model(args.per_device), B, nz,
                                          C_cal_s=args.c_cal_per_device_s))
        summary, decisions = evaluate_policies(pols, cells, manifest, feas, args.split)
        C_cal = {p.name: p.C_cal_s for p in pols}
        amort = [amortization(decisions, "low_rank_adapted", p.name, C_cal)
                 for p in pols if p.name != "low_rank_adapted"]
        out = Path(args.out_dir)
        write_rows(out / "regret_summary.csv", summary)
        write_rows(out / "decisions.csv", decisions)
        write_rows(out / "amortization.csv", amort)
        for s in summary:
            print(f"{s['policy']:<18} median={s['median_regret']:.4f} max={s['max_regret']:.4f} "
                  f"viol={s['feasibility_violation_rate']:.3f} n={s['n_cells']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
