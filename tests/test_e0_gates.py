"""E0 gate scripts must exit nonzero when a gate fails (CPU only; synthetic inputs, not measurements)."""

import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORECAST = ROOT / "scripts" / "e0_forecast.py"


def _pilot_dir(tmp_path, billed_s_per_run):
    """Two synthetic E0 latency runs (8k/B1, 64k/B4) with the given billed seconds each."""
    ledger = []
    for i, (B, L) in enumerate(((1, 8192), (4, 65536))):
        rid = f"run{i}"
        (tmp_path / rid).mkdir()
        (tmp_path / rid / "run_summary.json").write_text(json.dumps(
            {"run_id": rid, "kind": "latency", "args": {"B": B, "L": L}}))
        ledger.append({"run_id": rid, "exp_id": "E0", "gpu_hours_billed": billed_s_per_run[i] / 3600})
    with (tmp_path / "gpu_ledger.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "exp_id", "gpu_hours_billed"])
        w.writeheader()
        w.writerows(ledger)
    return tmp_path


def _run(out_dir):
    return subprocess.run([sys.executable, str(FORECAST), "--out-dir", str(out_dir)],
                          capture_output=True, text=True)


def test_forecast_over_cap_exits_nonzero(tmp_path):
    r = _run(_pilot_dir(tmp_path, (600.0, 6000.0)))
    assert r.returncode == 3, r.stdout + r.stderr
    assert '"gate_P4_pass": false' in r.stdout and "GATE P4 FAIL" in r.stderr


def test_forecast_under_cap_exits_zero(tmp_path):
    r = _run(_pilot_dir(tmp_path, (1.0, 5.0)))
    assert r.returncode == 0, r.stdout + r.stderr
    assert '"gate_P4_pass": true' in r.stdout


def test_run_e0_propagates_gate_failures():
    src = (ROOT / "scripts" / "run_e0.sh").read_text()
    assert "exit $GATE_FAIL" in src and "GATE P3 FAIL" in src and "GATE P4 FAIL" in src
    assert "--layers-per-plan" in src
    assert subprocess.run(["bash", "-n", "run_e0.sh"], cwd=ROOT / "scripts").returncode == 0
    assert subprocess.run(["bash", "-n", "run_e3.sh"], cwd=ROOT / "scripts").returncode == 0
