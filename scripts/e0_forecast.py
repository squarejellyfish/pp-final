"""Gate P4: extrapolate core (E0-E4) GPU-hours from E0 pilot runs (spec Section 3.5 / 5.1).

Reads every ``<out-dir>/<run_id>/run_summary.json`` + ``<out-dir>/gpu_ledger.csv`` and fits, separately
for latency and memory runs, billed wall time as ``a + b * (B * L_orig)`` (least squares over the pilot
corners, e.g. 8k/B1 and 64k/B4).  It then prices the planned matrix:

* E1: the 24-cell {8k,32k,64k} x {B1,B4} x {25%,50%} x {clust,scatt} matrix (latency + memory per cell)
* E2: per target GPU, 4 cal + 8 held-out cells drawn from the same matrix (mean cell cost) x slowdown factor
* E3: measured from ``scale`` runs if present, else ``--e3-estimate``
* E4: ``--e4-estimate`` (ncu replays are not extrapolable from latency runs)

    python scripts/e0_forecast.py --out-dir results_raw [--targets 2 --target-slowdown 1.3]

Every assumption is printed; the forecast is a planning aid, not a measurement.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import contracts as C  # noqa: E402


def load(out_dir: Path):
    ledger = {}
    lp = out_dir / "gpu_ledger.csv"
    if lp.exists():
        with lp.open() as f:
            for r in csv.DictReader(f):
                ledger.setdefault(r["run_id"], []).append(r)
    runs = []
    for sp in sorted(out_dir.glob("*/run_summary.json")):
        s = json.loads(sp.read_text())
        rid = s["run_id"]
        if rid not in ledger:
            continue
        a = s["args"]
        billed = sum(float(r["gpu_hours_billed"]) for r in ledger[rid]) * 3600
        runs.append({"run_id": rid, "kind": s.get("kind", "latency"), "exp": ledger[rid][0]["exp_id"],
                     "tokens": int(a["B"]) * int(a["L"]), "billed_s": billed})
    return ledger, runs


def fit(points):
    if not points:
        return None
    if len(points) == 1:
        x, y = points[0]
        return (0.0, y / max(x, 1))
    n = len(points)
    mx = sum(p[0] for p in points) / n
    my = sum(p[1] for p in points) / n
    sxx = sum((p[0] - mx) ** 2 for p in points)
    b = sum((p[0] - mx) * (p[1] - my) for p in points) / sxx if sxx else 0.0
    return (max(0.0, my - b * mx), max(0.0, b))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default=str(ROOT / "results_raw"))
    ap.add_argument("--targets", type=int, default=2, help="number of E2 target GPUs that work")
    ap.add_argument("--target-slowdown", type=float, default=1.3, help="target-vs-4090 wall factor")
    ap.add_argument("--e3-estimate", type=float, default=0.75, help="GPU-h if no scale runs exist")
    ap.add_argument("--e4-estimate", type=float, default=0.50)
    a = ap.parse_args()
    ledger, runs = load(Path(a.out_dir))
    e0_hr = sum(float(r["gpu_hours_billed"]) for rs in ledger.values() for r in rs if r["exp_id"] == "E0")
    models = {k: fit([(r["tokens"], r["billed_s"]) for r in runs if r["kind"] == k]) for k in ("latency", "memory")}
    print("pilot runs used:", json.dumps(runs, indent=1))
    if models["latency"] is None:
        print("no latency pilot runs with ledger entries found")
        return 1
    cells = [B * L for L, B, _, _ in itertools.product((8192, 32768, 65536), (1, 4), (0.25, 0.5), ("c", "s"))]

    def cell_s(tok):
        tot = 0.0
        for k in ("latency", "memory"):
            if models[k]:
                tot += models[k][0] + models[k][1] * tok
        return tot

    e1 = sum(cell_s(t) for t in cells) / 3600
    mean_cell = sum(cell_s(t) for t in cells) / len(cells)
    e2 = a.targets * 12 * mean_cell * a.target_slowdown / 3600
    scale_hr = sum(float(r["gpu_hours_billed"]) for rs in ledger.values() for r in rs if r["exp_id"] == "E3")
    e3 = scale_hr if scale_hr > 0 else a.e3_estimate
    core = e0_hr + e1 + e2 + e3 + a.e4_estimate
    out = {
        "fit_wall_s_eq_a_plus_b_tokens": models,
        "E0_spent_gpu_hr": round(e0_hr, 4), "E1_forecast_gpu_hr": round(e1, 4),
        "E2_forecast_gpu_hr": round(e2, 4), "E3_gpu_hr": round(e3, 4), "E4_assumed_gpu_hr": a.e4_estimate,
        "core_forecast_gpu_hr": round(core, 4), "core_cap_gpu_hr": C.CORE_BUDGET_CAP_GPU_HR,
        "gate_P4_pass": core <= C.CORE_BUDGET_CAP_GPU_HR,
        "assumptions": {"E1_cells": len(cells), "E2_cells_per_target": 12, "targets": a.targets,
                        "target_slowdown": a.target_slowdown, "E3_source": "ledger" if scale_hr > 0 else "estimate"},
    }
    print(json.dumps(out, indent=2))
    if not out["gate_P4_pass"]:
        print(f"GATE P4 FAIL: core forecast {core:.4f} GPU-h > cap {C.CORE_BUDGET_CAP_GPU_HR} GPU-h", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
