"""Versioned CSV / JSON exporters and validators (shared Impl-A + Impl-B module).

Files (spec Section 2.5):
* ``results.csv``          -- one `contracts.LatencyRow` per (pair, arm, H).
* ``memory_isolated.csv``  -- one `contracts.IsolatedMemoryRow` per fresh subprocess.
* ``gpu_ledger.csv``       -- one `contracts.GpuLedgerRow` per process run, billing every active GPU.
* ``env_manifest.json``    -- software/hardware stack of the run (no user names / host names).

CLI::

    python src/result_export.py validate --results R.csv --memory M.csv --ledger L.csv
    python src/result_export.py aggregate-memory --memory M.csv --out M_agg.csv
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Type, TypeVar

import contracts as C

T = TypeVar("T")
LEDGER_COLUMNS = tuple(f.name for f in fields(C.GpuLedgerRow)) + ("gpu_hours_billed",)


# ------------------------------------------------------------------ writers
def append_rows(path: str | Path, columns: Sequence[str], rows: Iterable[Mapping[str, object]]) -> int:
    """Append dict rows to a CSV, writing the header when the file is new. Rejects schema drift."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with path.open(newline="") as f:
            header = next(csv.reader(f))
        if tuple(header) != tuple(columns):
            raise C.ContractError(f"{path}: existing header differs from schema; refusing to append")
    n = 0
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(columns), extrasaction="raise")
        if new:
            w.writeheader()
        for r in rows:
            missing = set(columns) - set(r)
            if missing:
                raise C.ContractError(f"row missing columns {sorted(missing)}")
            w.writerow(r)
            n += 1
    return n


def write_latency_rows(path, rows: Sequence[C.LatencyRow]) -> int:
    return append_rows(path, C.latency_csv_columns(), (r.to_dict() for r in rows))


def write_memory_rows(path, rows: Sequence[C.IsolatedMemoryRow]) -> int:
    return append_rows(path, C.memory_csv_columns(), (r.to_dict() for r in rows))


def append_ledger(path, row: C.GpuLedgerRow) -> None:
    d = asdict(row)
    d["gpu_hours_billed"] = round(row.gpu_hours_billed, 6)
    append_rows(path, LEDGER_COLUMNS, [d])


# ------------------------------------------------------------------ readers
def _coerce(cls: Type[T], raw: Mapping[str, str]) -> T:
    kw = {}
    for f in fields(cls):
        v = raw[f.name]
        t = f.type if isinstance(f.type, str) else getattr(f.type, "__name__", str(f.type))
        if t in ("int",):
            kw[f.name] = int(float(v))
        elif t in ("float",):
            kw[f.name] = float(v)
        elif t in ("bool",):
            kw[f.name] = v.strip().lower() in ("true", "1", "yes")
        else:
            kw[f.name] = v
    return cls(**kw)


def read_rows(path, cls: Type[T]) -> List[T]:
    with Path(path).open(newline="") as f:
        return [_coerce(cls, r) for r in csv.DictReader(f)]


def read_ledger(path) -> List[C.GpuLedgerRow]:
    out = []
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            out.append(C.GpuLedgerRow(run_id=r["run_id"], env_id=r["env_id"], resource_id=r["resource_id"],
                                      exp_id=r["exp_id"], num_active_gpus=int(r["num_active_gpus"]),
                                      wall_s=float(r["wall_s"]), notes=r.get("notes", "")))
    return out


def aggregate_memory_replicates(rows: Sequence[C.IsolatedMemoryRow]) -> List[C.IsolatedMemoryRow]:
    """Collapse replicates to one validated estimate per join key (max of peaks; any() of flags).

    The max is the conservative capacity estimate; spec Section 2.5 requires one record per key
    before the N:1 join.
    """
    groups: Dict[tuple, List[C.IsolatedMemoryRow]] = {}
    for r in rows:
        groups.setdefault(r.join_key(), []).append(r)
    out = []
    for key, g in groups.items():
        out.append(C.IsolatedMemoryRow(
            run_id=g[0].run_id, env_id=key[0], resource_id=key[1], trace_id=key[2], trace_sha256=key[3],
            arm=key[4], H=key[5], replicate_id=-1,
            baseline_alloc_gib=min(r.baseline_alloc_gib for r in g),
            baseline_reserved_gib=min(r.baseline_reserved_gib for r in g),
            peak_alloc_gib=max(r.peak_alloc_gib for r in g),
            peak_reserved_gib=max(r.peak_reserved_gib for r in g),
            nvml_process_peak_gib=max(r.nvml_process_peak_gib for r in g),
            scratch_planes_coexist_bool=any(r.scratch_planes_coexist_bool for r in g),
            device_oom_bool=any(r.device_oom_bool for r in g),
            sim_budget_exceeded_bool=any(r.sim_budget_exceeded_bool for r in g),
        ))
    return out


# ------------------------------------------------------------- env manifest
def _cmd(cmd: List[str]) -> Optional[str]:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        return p.stdout.strip() if p.returncode == 0 else None
    except Exception:
        return None


def git_sha(short: bool = True) -> str:
    root = Path(__file__).resolve().parents[1]
    sha = _cmd(["git", "-C", str(root), "rev-parse"] + (["--short"] if short else []) + ["HEAD"])
    dirty = _cmd(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"])
    return (sha or "unknown") + ("-dirty" if dirty else "")


def build_env_manifest(device_index: int = 0, env_id: str = "", resource_id: str = "",
                       allocation_note: str = "") -> Dict[str, object]:
    """Redacted software/hardware manifest: versions, GPUs, topology. No user or host names.

    ``host_fingerprint`` is a salted-free short hash of the hostname so runs from the same host
    can be grouped without revealing it (anonymity rule, spec Section 6.2).
    """
    import torch

    m: Dict[str, object] = {
        "schema_version": C.SCHEMA_VERSION,
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "env_id": env_id,
        "resource_id": resource_id,
        "git_sha": git_sha(),
        "host_fingerprint": hashlib.sha256(socket.gethostname().encode()).hexdigest()[:12],
        "allocation_note": allocation_note,
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "nvcc": (_cmd(["nvcc", "--version"]) or "").splitlines()[-1:] or None,
        "nsys_available": shutil.which("nsys") is not None,
        "ncu_available": shutil.which("ncu") is not None,
    }
    try:
        import flashinfer

        m["flashinfer"] = flashinfer.__version__
    except Exception as exc:  # pragma: no cover
        m["flashinfer"] = f"unavailable: {exc!r}"
    if torch.cuda.is_available():
        gpus = []
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            gpus.append({"index": i, "name": p.name, "sm_arch": f"sm_{p.major}{p.minor}",
                         "sms": p.multi_processor_count, "vram_gib": round(p.total_memory / 2**30, 3)})
        m["visible_gpus"] = gpus
        m["visible_gpu_count"] = len(gpus)
        m["device_index"] = device_index
    m["nvidia_smi_query"] = _cmd(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version,pcie.link.gen.current,pcie.link.width.current,power.limit",
                                  "--format=csv,noheader"])
    m["nvidia_smi_topo"] = _cmd(["nvidia-smi", "topo", "-m"])
    try:
        from telemetry import GpuTelemetry

        m["nvml_static"] = GpuTelemetry(device_index).static_info()
    except Exception:
        pass
    return m


def write_env_manifest(path, manifest: Mapping[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, default=str) + "\n")


# -------------------------------------------------------------------- CLI
def _cli_validate(a) -> int:
    lat = read_rows(a.results, C.LatencyRow) if a.results else []
    mem = read_rows(a.memory, C.IsolatedMemoryRow) if a.memory else []
    report: Dict[str, object] = {"latency_rows": len(lat), "memory_rows": len(mem)}
    for r in lat:
        if r.schema_version != C.SCHEMA_VERSION:
            raise C.ContractError(f"latency row schema_version {r.schema_version!r}")
    if lat and mem:
        idx = C.validate_latency_memory_join(lat, aggregate_memory_replicates(mem) if a.aggregate else mem)
        report["joined_keys"] = len(idx)
    if a.ledger:
        report["ledger"] = C.validate_budget_ledger(read_ledger(a.ledger))
    print(json.dumps(report, indent=2))
    return 0


def _cli_aggregate(a) -> int:
    rows = aggregate_memory_replicates(read_rows(a.memory, C.IsolatedMemoryRow))
    out = Path(a.out)
    if out.exists():
        out.unlink()
    write_memory_rows(out, rows)
    print(f"wrote {len(rows)} aggregated rows -> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="schema + N:1 join + budget ledger checks")
    v.add_argument("--results")
    v.add_argument("--memory")
    v.add_argument("--ledger")
    v.add_argument("--aggregate", action="store_true", help="aggregate memory replicates before joining")
    g = sub.add_parser("aggregate-memory")
    g.add_argument("--memory", required=True)
    g.add_argument("--out", required=True)
    e = sub.add_parser("env", help="print env_manifest.json")
    e.add_argument("--device", type=int, default=0)
    e.add_argument("--out")
    a = ap.parse_args(argv)
    if a.cmd == "validate":
        return _cli_validate(a)
    if a.cmd == "aggregate-memory":
        return _cli_aggregate(a)
    m = build_env_manifest(a.device)
    if a.out:
        write_env_manifest(a.out, m)
    print(json.dumps(m, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    raise SystemExit(main())
