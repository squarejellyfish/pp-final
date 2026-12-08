"""Impl-A benchmark runner: paired latency, isolated peak memory, multi-GPU scaling, STREAM, profiling.

Subcommands (all write under ``--out-dir/<run_id>/``; see docs/impl-a-runtime.md)::

    latency   Paired randomized interleaved Compact/Masked segments (latency ONLY) -> results.csv
    memory    One fresh subprocess per (arm, H, replicate)  (peak memory ONLY)   -> memory_isolated.csv
    scale     torchrun request-shard strong/weak scaling, slowest rank timed     -> scaling.csv
    stream    1-second STREAM-like D2D DRAM copy bandwidth                       -> stream.json
    profile   One arm segment with NVTX ranges + cudaProfilerStart/Stop (nsys / ncu wrappers)

Every subcommand appends one row per process to ``<out-dir>/gpu_ledger.csv`` billing
``num_active_gpus * wall_s`` (spec Section 5.1 unified spending rule).

Traces come either from an Impl-B npz (``--trace-npz PATH [--trace-prefix KEY/]``) or from the
dev-only deterministic synthetic generator (``--B --L --r --pattern ...``).
"""

from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

import contracts as C
import result_export as RX
from arm_base import ReplayArm, components_to_columns, run_segment
from attn_common import DEFAULT_WORKSPACE_BYTES, PagedAttention, SegmentTimer, attention_kernel_names, capture_kernel_names
from layout_compact import CompactArm
from layout_masked import MaskedArm
from layout_indexed import IndexedArm
from replay_trace import ReplayTrace, kv_bytes_per_token, load_npz_trace, make_synthetic_trace, page_round, synthetic_config
from telemetry import GpuTelemetry

ARM_CLASSES = {"compact": CompactArm, "masked": MaskedArm, "indexed": IndexedArm}
DEFAULT_H_GRID = (1, 2, 4, 8, 16, 32, 64)
GIB = float(2**30)


# =============================================================================
# Shared helpers
# =============================================================================

def add_trace_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("trace")
    g.add_argument("--trace-npz", help="Impl-B trace npz (otherwise the dev synthetic generator is used)")
    g.add_argument("--trace-prefix", default="", help="case prefix inside a multi-case npz")
    g.add_argument("--B", type=int, default=1)
    g.add_argument("--L", type=int, default=8192, help="L_orig per sequence (synthetic)")
    g.add_argument("--r", type=float, default=0.25, help="retention ratio (synthetic)")
    g.add_argument("--pattern", default="scattered", choices=["scattered", "clustered"])
    g.add_argument("--dtype", default="bfloat16", choices=list(C.ALLOWED_DTYPES))
    g.add_argument("--obs-order", default="append_before_query", choices=list(C.ALLOWED_OBS_ORDERS))
    g.add_argument("--seed", type=int, default=20261122)
    g.add_argument("--max-steps", type=int, default=64)
    g.add_argument("--split", default="dev", choices=list(C.ALLOWED_SPLITS),
                   help="split of a synthetic trace; --trace-npz traces use the split recorded in the file")


def add_arm_args(ap: argparse.ArgumentParser) -> None:
    g = ap.add_argument_group("arms")
    g.add_argument("--gather-mode", default="auto", choices=["auto", "index_select", "scatter", "scatter_coexist"])
    g.add_argument("--dst-page-order", default="consecutive", choices=["consecutive", "permuted"])
    g.add_argument("--mask-format", default="bool", choices=["bool", "packed_native", "packed_compat", "packed_nosync"])
    g.add_argument("--workspace-mib", type=int, default=DEFAULT_WORKSPACE_BYTES // 2**20)
    g.add_argument("--layers-per-plan", type=int, default=C.DEFAULT_LAYERS_PER_PLAN,
                   help="Decision D2: layers amortized per plan() call in latency/scale/profile (36 = Qwen3-8B; 1 = F4 diagnostic; memory is always 1)")
    g.add_argument("--l2-flush-mib", type=float, default=C.DEFAULT_L2_FLUSH_MIB,
                   help="Target KV pool ring working-set MiB when layers-per-plan > 1 so small cells stream from DRAM (>72 MiB RTX 4090 L2)")


def add_run_args(ap: argparse.ArgumentParser, exp_default: str) -> None:
    g = ap.add_argument_group("run identity")
    g.add_argument("--device", default="cuda:0")
    g.add_argument("--out-dir", default="results_raw")
    g.add_argument("--run-id", default="")
    g.add_argument("--exp-id", default=exp_default, choices=["E0", "E1", "E2", "E3", "E4", "E5"])
    g.add_argument("--env-id", default="", help="default: env_<gpu>_fi<ver>_cu<ver>")
    g.add_argument("--resource-id", default="", help="default: local_gpu<idx> (no host names)")
    g.add_argument("--allocation-note", default="", help="free text for env_manifest (e.g. 'CSIE node, 4x4090 visible')")


def trace_cfg_from_args(a) -> Dict[str, object]:
    return synthetic_config(B=a.B, L=a.L, r=a.r, pattern=a.pattern, max_steps=a.max_steps, seed=a.seed,
                            dtype=a.dtype, observation_order=a.obs_order, split=a.split)


def build_trace(a, device, shard=None) -> ReplayTrace:
    if a.trace_npz:
        tr = load_npz_trace(a.trace_npz, prefix=a.trace_prefix, device=device)
    else:
        tr = make_synthetic_trace(trace_cfg_from_args(a), device=device, shard=shard)
    return tr


def gpu_tag(device) -> str:
    name = torch.cuda.get_device_name(device)
    return "".join(ch for ch in name.lower().replace("nvidia", "").replace("geforce", "") if ch.isalnum()) or "gpu"


def default_env_id(device) -> str:
    import flashinfer

    fi = flashinfer.__version__.replace(".", "")
    cu = (torch.version.cuda or "na").replace(".", "")
    return f"env_{gpu_tag(device)}_fi{fi}_cu{cu}"


def resolve_identity(a, device) -> Tuple[str, str, str]:
    run_id = a.run_id or f"{dt.datetime.now():%Y%m%d_%H%M%S}_{gpu_tag(device)}_{a.exp_id}_{uuid.uuid4().hex[:6]}"
    env_id = a.env_id or default_env_id(device)
    resource_id = a.resource_id or f"local_gpu{torch.device(device).index or 0}"
    return run_id, env_id, resource_id


def make_attention(tr: ReplayTrace, device, workspace_mib: int, fault=None, page_size=None) -> PagedAttention:
    return PagedAttention(device, tr.num_qo_heads, tr.num_kv_heads, tr.head_dim, page_size or tr.page_size, tr.torch_dtype,
                          workspace_bytes=workspace_mib * 2**20, fault=fault)


def make_arm(name: str, tr: ReplayTrace, attn: PagedAttention, H: int, a, timer: Optional[SegmentTimer] = None,
             validate: bool = False, layers_per_plan: Optional[int] = None,
             l2_flush_mib: Optional[float] = None) -> ReplayArm:
    lpp = int(getattr(a, "layers_per_plan", 1) if layers_per_plan is None else layers_per_plan)
    l2 = float(getattr(a, "l2_flush_mib", 0.0) if l2_flush_mib is None else l2_flush_mib)
    kw = dict(timer=timer, validate=validate, poison="zero", layers_per_plan=lpp, l2_flush_mib=l2)
    if name == "compact":
        return CompactArm(tr, attn, H, gather_mode=a.gather_mode, dst_page_order=a.dst_page_order, **kw)
    if name == "indexed":  # rebuttal ablation: keep in place, page size 1, no mask
        return IndexedArm(tr, attn, H, **kw)
    if name == "masked_nosync":  # rebuttal ablation: sync-free packed mask
        return MaskedArm(tr, attn, H, mask_format="packed_nosync", **kw)
    return MaskedArm(tr, attn, H, mask_format=a.mask_format, **kw)


def trace_descr(tr: ReplayTrace) -> Dict[str, object]:
    kept = tr.events[0].counts()
    return {
        "B": tr.B, "L_orig_max": int(max(tr.L_orig)) if tr.L_orig else 0,
        "r": float(tr.meta.get("r", (sum(kept) / max(1, sum(tr.L_orig))))),
        "pattern": str(tr.meta.get("pattern", tr.meta.get("eviction_pattern", "unknown"))),
    }


BUDGET_DEFINITION = "incremental_kv_harness_bytes"
BUDGET_DEFINITION_DETAIL = ("peak_alloc - baseline_alloc, baseline taken after the CUDA context AND the "
                            "FlashInfer workspace exist (the workspace is shared by all 36 layers of a real "
                            "model, so it is excluded from the per-layer budget); includes pools, maps, masks, "
                            "gather scratch, plan buffers and per-step temporaries")


def predicted_peak_bytes(arm: str, tr: ReplayTrace, H: int, workspace_bytes: int = 0, gather_mode: str = "auto") -> int:
    """Spec Section 4.1 peak model for THIS harness (page rounding, append capacity, scratch, maps).

    ``workspace_bytes`` defaults to 0 to match `BUDGET_DEFINITION_DETAIL`.  Used only to fill
    ``feasible`` / ``budget_rejection_type`` on latency rows; the authoritative capacity numbers
    are the isolated-subprocess measurements (``memory_isolated.csv``).
    """
    P = tr.page_size
    S_tok = kv_bytes_per_token(tr.num_kv_heads, tr.head_dim, torch.finfo(tr.torch_dtype).bits // 8)
    kept = tr.events[0].counts()
    cap = max(L + H for L in tr.L_orig)
    maps = 3 * tr.B * cap * 8  # token_to_slot / slot_token / slot_logpos int64
    qo = 3 * tr.max_steps * tr.B * tr.num_qo_heads * tr.head_dim * 2  # q + out buffers (approx.)
    if arm != "compact":
        kv = sum(page_round(L + H, P) for L in tr.L_orig) * S_tok
        mask = tr.B * cap + sum(L + H for L in tr.L_orig)  # alive [B, cap] + flat custom_mask
        return int(kv + 2 * mask + maps + workspace_bytes + qo)
    old = sum(page_round(L, P) for L in tr.L_orig) * S_tok
    new = sum(page_round(k + H, P) for k in kept) * S_tok
    n_kept = sum(kept)
    idx = 6 * n_kept * 8
    scratch = 0 if gather_mode in ("auto", "index_select") else (n_kept * S_tok // 2 if gather_mode == "scatter" else n_kept * S_tok)
    return int(old + new + idx + scratch + maps + workspace_bytes + qo)


def default_budget_gib(device, nominal_vram_gib: Optional[float]) -> float:
    vram = nominal_vram_gib
    if vram is None:
        vram = round(torch.cuda.get_device_properties(device).total_memory / 2**30)
    try:
        return C.qwen3_8b_per_layer_kv_budget_gib(float(vram))
    except C.ContractError as exc:  # e.g. 12 GiB laptop: no room for 15.26 GiB of Qwen3-8B weights
        raise SystemExit(f"{exc}. Pass an explicit --M-budget-gib for this device.")


def err_stats(out: np.ndarray, ref: np.ndarray, dtype: str) -> Tuple[float, float]:
    """max |o - ref| and max |o - ref| / (|ref| + atol_dtype)  (atol guards near-zero references)."""
    _, atol = C.tolerances_for_dtype(dtype)
    d = np.abs(out - ref)
    return float(d.max(initial=0.0)), float((d / (np.abs(ref) + atol)).max(initial=0.0))


def rel_iqr(xs: Sequence[float]) -> float:
    if len(xs) < 4:
        return float("inf")
    q1, med, q3 = np.percentile(xs, [25, 50, 75])
    return float((q3 - q1) / med) if med > 0 else float("inf")


def write_ledger(out_root: Path, run_id, env_id, resource_id, exp_id, n_gpus, wall_s, notes) -> None:
    RX.append_ledger(out_root / "gpu_ledger.csv", C.GpuLedgerRow(
        run_id=run_id, env_id=env_id, resource_id=resource_id, exp_id=exp_id,
        num_active_gpus=int(n_gpus), wall_s=round(float(wall_s), 3), notes=notes))


# =============================================================================
# latency
# =============================================================================

def cmd_latency(a) -> int:
    t_proc0 = time.perf_counter()
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    run_id, env_id, resource_id = resolve_identity(a, device)
    out_root = Path(a.out_dir)
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    RX.write_env_manifest(out / "env_manifest.json", RX.build_env_manifest(device.index or 0, env_id, resource_id, a.allocation_note))
    tel = GpuTelemetry(device.index or 0)
    props = torch.cuda.get_device_properties(device)

    tr = build_trace(a, device)
    tr.validate()
    H_grid = sorted(set(int(h) for h in a.H_grid.split(",")))
    H_max = max(H_grid)
    if H_max > tr.max_steps:
        raise SystemExit(f"max(H_grid)={H_max} > trace max_steps={tr.max_steps}")
    arms = [x for x in a.arms.split(",") if x]
    attn = {arm: make_attention(tr, device, a.workspace_mib, page_size=1 if arm == "indexed" else None) for arm in arms}
    desc = trace_descr(tr)
    budget = a.M_budget_gib if a.M_budget_gib is not None else default_budget_gib(device, a.nominal_vram_gib)
    print(f"[latency] run_id={run_id} trace={tr.trace_id} B={tr.B} L={desc['L_orig_max']} r={desc['r']} "
          f"H_grid={H_grid} arms={arms} layers_per_plan={a.layers_per_plan} l2_flush_mib={a.l2_flush_mib:g} "
          f"M_budget={budget:.4f} GiB", flush=True)

    # 1. Warm-up (JIT / allocator / clocks); untimed.
    t_w = time.perf_counter()
    for _ in range(a.warmup):
        for arm in arms:
            run_segment(make_arm(arm, tr, attn[arm], H_max, a))
    torch.cuda.synchronize(device)
    warmup_s = time.perf_counter() - t_w

    # 2. Dispatched kernel names (one profiled, untimed run per arm; L=1 dispatches identical kernels).
    kernels: Dict[str, List[str]] = {}
    for arm in arms:
        names = capture_kernel_names(
            lambda: run_segment(make_arm(arm, tr, attn[arm], H_max, a, layers_per_plan=1, l2_flush_mib=0.0)),
            device,
        )
        kernels[arm] = names
    # 3. Validation pass: cross-path agreement (+ Impl-B oracle when the trace carries o_ref).
    outs = {}
    ring_sizes: Dict[str, int] = {}
    for arm in arms:
        x = make_arm(arm, tr, attn[arm], H_max, a, validate=a.validate_arms)
        ring_sizes[arm] = x.pool_ring_size
        run_segment(x)
        outs[arm] = x.out.double().cpu().numpy()
        del x
    val: Dict[str, object] = {"has_nan_inf": {k: bool(not np.isfinite(v).all()) for k, v in outs.items()}}
    errs = {arm: (float("nan"), float("nan")) for arm in arms}
    rtol, atol = C.tolerances_for_dtype(tr.dtype)
    if tr.o_ref is not None:
        ref = tr.o_ref[:H_max]
        for arm in arms:
            errs[arm] = err_stats(outs[arm], ref, tr.dtype)
        val["vs_oracle"] = errs
        # Each arm must agree with the independent oracle on its own: cross-path agreement alone
        # would let two equally wrong finite outputs through to the timed trials.
        val["oracle_ok"] = {arm: bool(np.isfinite(outs[arm]).all()
                                      and np.allclose(outs[arm], ref, rtol=rtol, atol=atol)) for arm in arms}
        if not all(val["oracle_ok"].values()) and not a.allow_mismatch:
            raise SystemExit(f"oracle validation failed (rtol={rtol}, atol={atol}): {val}")
    else:
        val["vs_oracle"] = "unavailable"
        if getattr(a, "require_oracle", False) and not a.allow_mismatch:
            raise SystemExit("--require-oracle: trace carries no o_ref; refusing to run timed trials")
        print("[latency] WARNING: trace has no o_ref; only cross-path agreement is checked", flush=True)
    if len(arms) >= 2:
        a0 = outs[arms[0]]
        val["cross_path_max_abs"] = max(float(np.abs(a0 - outs[x]).max()) for x in arms[1:])
        val["cross_path_ok"] = all(bool(np.allclose(a0, outs[x], rtol=rtol, atol=atol)) for x in arms[1:])
        if not val["cross_path_ok"] and not a.allow_mismatch:
            raise SystemExit(f"cross-path validation failed: {val}")
    if any(val["has_nan_inf"].values()) and not a.allow_mismatch:
        raise SystemExit(f"NaN/Inf in outputs: {val}")
    print(f"[latency] warmup {warmup_s:.1f}s; validation {val}", flush=True)

    peak_pred = {arm: predicted_peak_bytes(arm, tr, H_max, gather_mode=a.gather_mode) for arm in arms}

    # 4. Paired randomized interleaved trials.
    rng = np.random.default_rng(a.pair_seed)
    rows: List[C.LatencyRow] = []
    walls: Dict[Tuple[str, int], List[float]] = {}
    horizon_runs = [(H_max, H_grid)] if a.horizon_mode == "nested_prefix" else [(h, [h]) for h in H_grid]
    base_scope = "per_segment_nested_prefix" if a.horizon_mode == "nested_prefix" else "per_segment"
    timing_scope = base_scope if a.layers_per_plan == 1 else f"{base_scope}_L{a.layers_per_plan}"
    pair = 0
    target = a.pairs
    while True:
        for H_run, cks in horizon_runs:
            order = list(arms) if rng.random() < 0.5 else list(reversed(arms))
            arm_order = f"{order[0]}_first"
            for arm in order:
                timer = SegmentTimer(enabled=a.timing == "components")
                t_ctx = time.perf_counter()
                x = make_arm(arm, tr, attn[arm], H_run, a, timer=timer)
                res = run_segment(x, checkpoints=cks)
                ctx_s = time.perf_counter() - t_ctx
                t = tel.sample()
                for H in cks:
                    ck = res.checkpoints[H]
                    walls.setdefault((arm, H), []).append(ck.host_wall_ms)
                    pk = predicted_peak_bytes(arm, tr, H, gather_mode=a.gather_mode) / GIB
                    feas = pk <= budget
                    rows.append(C.LatencyRow(
                        schema_version=C.SCHEMA_VERSION, run_id=run_id, env_id=env_id, resource_id=resource_id,
                        git_sha=RX.git_sha(), gpu_name=props.name, sm_arch=f"sm_{props.major}{props.minor}",
                        num_resources_P=1, backend="flashinfer_fa2",
                        kernel_names_dispatched=";".join(attention_kernel_names(kernels.get(arm, []))),
                        trace_id=tr.trace_id, trace_sha256=tr.trace_sha256, split=tr.split, timing_scope=timing_scope,
                        B=desc["B"], L_orig_max=desc["L_orig_max"], r=desc["r"], pattern=desc["pattern"], H=H,
                        M_budget_gib=round(budget, 6), budget_definition=BUDGET_DEFINITION,
                        arm=arm, pair_idx=pair, arm_order=arm_order, feasible=bool(feas),
                        budget_rejection_type="none" if feas else "simulated_budget",
                        **components_to_columns(ck.comps),
                        t_coord_ms=0.0, t_ctrl_ms=0.0, C_cal_s=0.0,
                        t_segment_cuda_ms=round(ck.cuda_ms, 6), t_segment_host_wall_ms=round(ck.host_wall_ms, 6),
                        max_abs_err_vs_oracle=errs[arm][0], max_rel_err_vs_oracle=errs[arm][1],
                        has_nan_inf=bool(val["has_nan_inf"][arm]),
                        sm_clock_mhz=t["sm_clock_mhz"], mem_clock_mhz=t["mem_clock_mhz"],
                        gpu_temp_c=t["gpu_temp_c"], power_w=t["power_w"], gpu_context_s=round(ctx_s, 4),
                    ))
                del x, timer, res
        pair += 1
        if pair >= target:
            worst = max(rel_iqr(v) for v in walls.values())
            if worst <= a.iqr_threshold or pair >= a.max_pairs:
                break
            target = min(a.max_pairs, target + a.pair_block)
            print(f"[latency] rel IQR {worst:.3f} > {a.iqr_threshold}; extending to R={target}", flush=True)

    RX.write_latency_rows(out / "results.csv", rows)
    summary = {
        "run_id": run_id, "kind": "latency", "env_id": env_id, "resource_id": resource_id, "trace_id": tr.trace_id,
        "trace_sha256": tr.trace_sha256, "trace_meta": {k: v for k, v in tr.meta.items() if k != "generator_cfg"},
        "generator_cfg": tr.meta.get("generator_cfg"), "args": vars(a), "pairs": pair, "warmup_s": warmup_s,
        "layers_per_plan": a.layers_per_plan, "l2_flush_mib": a.l2_flush_mib, "pool_ring_size": ring_sizes,
        "validation": val, "kernels_all": kernels, "predicted_peak_gib": {k: v / GIB for k, v in peak_pred.items()},
        "M_budget_gib": budget, "budget_definition_detail": BUDGET_DEFINITION_DETAIL,
        "foreign_processes": tel.foreign_processes(),
        "median_host_wall_ms": {f"{arm}@H{H}": float(np.median(v)) for (arm, H), v in sorted(walls.items(), key=lambda kv: (kv[0][1], kv[0][0]))},
        "rel_iqr": {f"{arm}@H{H}": rel_iqr(v) for (arm, H), v in walls.items()},
    }
    (out / "run_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    wall = time.perf_counter() - t_proc0
    write_ledger(out_root, run_id, env_id, resource_id, a.exp_id, 1, wall,
                 f"latency {tr.trace_id} H<= {H_max} R={pair} arms={','.join(arms)}")
    print(f"[latency] wrote {len(rows)} rows -> {out/'results.csv'}  (wall {wall:.1f}s)", flush=True)
    for k, v in summary["median_host_wall_ms"].items():
        print(f"    {k:>14s}: median host wall {v:9.3f} ms  relIQR {summary['rel_iqr'][k]:.3f}")
    return 0


# =============================================================================
# memory (parent + isolated child)
# =============================================================================

def cmd_memory(a) -> int:
    t_proc0 = time.perf_counter()
    device = torch.device(a.device)
    run_id, env_id, resource_id = resolve_identity(a, device)
    out_root = Path(a.out_dir)
    out = out_root / run_id
    out.mkdir(parents=True, exist_ok=True)
    RX.write_env_manifest(out / "env_manifest.json", RX.build_env_manifest(device.index or 0, env_id, resource_id, a.allocation_note))
    H_grid = sorted(set(int(h) for h in a.H_grid.split(",")))
    arms = [x for x in a.arms.split(",") if x]
    budget = a.M_budget_gib if a.M_budget_gib is not None else default_budget_gib(device, a.nominal_vram_gib)
    child_args = {k: v for k, v in vars(a).items() if k not in ("func",)}
    # Isolated memory always measures single-layer VRAM against the per-layer M_budget_gib.
    child_args["layers_per_plan"] = 1
    child_args["l2_flush_mib"] = 0.0
    rows: List[C.IsolatedMemoryRow] = []
    side = (out / "memory_details.jsonl").open("a")
    for H in H_grid:
        for arm in arms:
            for rep in range(a.replicates):
                cfg = dict(child_args, arm=arm, H=H, replicate_id=rep, M_budget_gib=budget)
                cmd = [sys.executable, str(Path(__file__).resolve()), "memory-child", "--config-json", json.dumps(cfg)]
                p = subprocess.run(cmd, capture_output=True, text=True, env=os.environ.copy())
                line = next((l for l in reversed(p.stdout.splitlines()) if l.startswith("{")), None)
                if p.returncode != 0 or line is None:
                    sys.stderr.write(p.stderr[-4000:])
                    raise SystemExit(f"memory child failed for arm={arm} H={H} rep={rep} (rc={p.returncode})")
                d = json.loads(line)
                side.write(json.dumps(d) + "\n")
                rows.append(C.IsolatedMemoryRow(
                    run_id=run_id, env_id=env_id, resource_id=resource_id, trace_id=d["trace_id"],
                    trace_sha256=d["trace_sha256"], arm=arm, H=H, replicate_id=rep,
                    baseline_alloc_gib=d["baseline_alloc_gib"], baseline_reserved_gib=d["baseline_reserved_gib"],
                    peak_alloc_gib=d["peak_alloc_gib"], peak_reserved_gib=d["peak_reserved_gib"],
                    nvml_process_peak_gib=d["nvml_process_peak_gib"],
                    scratch_planes_coexist_bool=d["scratch_planes_coexist_bool"],
                    device_oom_bool=d["device_oom_bool"], sim_budget_exceeded_bool=d["sim_budget_exceeded_bool"],
                ))
                print(f"[memory] {arm:7s} H={H:3d} rep={rep}: incr peak alloc {d['incremental_peak_alloc_gib']:.4f} GiB "
                      f"(pred {d['predicted_peak_gib']:.4f}), spike {d['segment_spike_gib']:.4f} GiB, "
                      f"nvml {d['nvml_process_peak_gib']:.3f} GiB, oom={d['device_oom_bool']}", flush=True)
    side.close()
    RX.write_memory_rows(out / "memory_isolated.csv", rows)
    wall = time.perf_counter() - t_proc0
    (out / "run_summary.json").write_text(json.dumps({
        "run_id": run_id, "kind": "memory", "args": child_args, "n_children": len(rows), "wall_s": wall,
        "M_budget_gib": budget, "budget_definition_detail": BUDGET_DEFINITION_DETAIL}, indent=2, default=str) + "\n")
    write_ledger(out_root, run_id, env_id, resource_id, a.exp_id, 1, wall,
                 f"memory {len(rows)} isolated subprocesses")
    print(f"[memory] wrote {len(rows)} rows -> {out/'memory_isolated.csv'} (wall {wall:.1f}s)")
    return 0


def cmd_memory_child(a) -> int:
    """Fresh process: measure one (arm, H) segment's peak memory with nothing else on the allocator."""
    cfg = argparse.Namespace(**json.loads(a.config_json))
    device = torch.device(cfg.device)
    torch.cuda.set_device(device)
    torch.zeros(1, device=device)  # create the CUDA context
    tel = GpuTelemetry(device.index or 0)
    res: Dict[str, object] = {"arm": cfg.arm, "H": cfg.H, "device_oom_bool": False}
    oom = False
    base_alloc = base_res = 0
    try:
        tr = build_trace(cfg, device)
        res["trace_id"], res["trace_sha256"] = tr.trace_id, tr.trace_sha256
        attn = make_attention(tr, device, cfg.workspace_mib)
        # Baseline: context + shared workspace exist; the token-ordered trace payload is a harness
        # staging copy and is excluded by measuring it out explicitly.
        torch.cuda.synchronize(device)
        staging = sum(t.numel() * t.element_size() for t in (tr.k_init, tr.v_init))
        base_alloc = torch.cuda.memory_allocated(device) - staging
        base_res = torch.cuda.memory_reserved(device)
        res["workspace_gib"] = attn.workspace.numel() / GIB
        arm = make_arm(cfg.arm, tr, attn, cfg.H, cfg, layers_per_plan=1, l2_flush_mib=0.0)
        tr.release_init_payload()  # drop the token-ordered staging copy: only the arm's pools remain
        gc.collect()
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        alloc_before = torch.cuda.memory_allocated(device)
        torch.cuda.reset_peak_memory_stats(device)
        nvml_pre = tel.process_used_gib()
        run_segment(arm)
        torch.cuda.synchronize(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_res = torch.cuda.max_memory_reserved(device)
        nvml_post = tel.process_used_gib()
        kept = tr.events[0].counts()
        S_tok = kv_bytes_per_token(tr.num_kv_heads, tr.head_dim, torch.finfo(tr.torch_dtype).bits // 8)
        spike = peak_alloc - alloc_before
        res.update({
            "alloc_before_segment_gib": alloc_before / GIB,
            "segment_spike_gib": spike / GIB,
            "n_kept": int(sum(kept)),
            "gather_mode_used": getattr(arm, "last_gather_mode", None),
            # K and V gather temporaries coexist iff the in-segment spike reaches ~N_kept * S_tok.
            "scratch_planes_coexist_bool": bool(cfg.arm == "compact" and spike >= 0.75 * sum(kept) * S_tok),
            "nvml_pre_gib": nvml_pre,
            "nvml_process_peak_gib": max(nvml_pre, nvml_post),
            "predicted_peak_gib": predicted_peak_bytes(cfg.arm, tr, cfg.H, gather_mode=cfg.gather_mode) / GIB,
        })
    except torch.OutOfMemoryError:
        oom = True
        torch.cuda.synchronize(device)
        peak_alloc = torch.cuda.max_memory_allocated(device)
        peak_res = torch.cuda.max_memory_reserved(device)
        res.setdefault("trace_id", "unknown")
        res.setdefault("trace_sha256", "unknown")
        res.update({"alloc_before_segment_gib": float("nan"), "segment_spike_gib": float("nan"),
                    "scratch_planes_coexist_bool": False, "nvml_process_peak_gib": tel.process_used_gib(),
                    "predicted_peak_gib": float("nan")})
    incr = (peak_alloc - base_alloc) / GIB
    res.update({
        "baseline_alloc_gib": base_alloc / GIB, "baseline_reserved_gib": base_res / GIB,
        "peak_alloc_gib": peak_alloc / GIB, "peak_reserved_gib": peak_res / GIB,
        "incremental_peak_alloc_gib": incr, "M_budget_gib": cfg.M_budget_gib,
        "sim_budget_exceeded_bool": bool(incr > cfg.M_budget_gib), "device_oom_bool": oom,
        "budget_definition": BUDGET_DEFINITION, "budget_definition_detail": BUDGET_DEFINITION_DETAIL,
    })
    print(json.dumps(res), flush=True)
    return 0


# =============================================================================
# scale (torchrun)
# =============================================================================

def cmd_scale(a) -> int:
    import torch.distributed as dist

    t_proc0 = time.perf_counter()
    rank, world = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.device("cuda:0" if a.allow_shared_gpu else f"cuda:{local}")
    torch.cuda.set_device(device)
    if a.dist_backend == "nccl" and a.allow_shared_gpu and world > 1:
        raise SystemExit("NCCL cannot run several ranks on one GPU; use --dist-backend gloo for shared-GPU smoke tests")
    dist.init_process_group(backend=a.dist_backend, rank=rank, world_size=world,
                            device_id=device if a.dist_backend == "nccl" else None)
    P = world
    if a.mode == "strong":
        if a.B_tot % P:
            raise SystemExit(f"B_tot={a.B_tot} not divisible by P={P}")
        B_tot, B_loc = a.B_tot, a.B_tot // P
    else:
        B_tot, B_loc = a.B_per_gpu * P, a.B_per_gpu
    a.B = B_tot
    run_id, env_id, resource_id = resolve_identity(a, device)
    run_id_obj = [run_id]
    dist.broadcast_object_list(run_id_obj, src=0)
    run_id = run_id_obj[0]
    if a.allow_shared_gpu and world > 1:
        resource_id = f"shared_gpu_smoke_P{P}"
    out_root = Path(a.out_dir)
    out = out_root / run_id
    if rank == 0:
        out.mkdir(parents=True, exist_ok=True)
        RX.write_env_manifest(out / "env_manifest.json", RX.build_env_manifest(
            device.index or 0, env_id, resource_id, a.allocation_note + f" | torchrun world={world}"))
    tr = make_synthetic_trace(trace_cfg_from_args(a), device=device, shard=(rank * B_loc, (rank + 1) * B_loc))
    tr.validate()
    arms = [x for x in a.arms.split(",") if x]
    attn = {arm: make_attention(tr, device, a.workspace_mib) for arm in arms}
    props = torch.cuda.get_device_properties(device)
    tel = GpuTelemetry(device.index or 0)
    for _ in range(a.warmup):
        for arm in arms:
            run_segment(make_arm(arm, tr, attn[arm], a.H, a))
    torch.cuda.synchronize(device)
    rng = np.random.default_rng(a.pair_seed)  # same seed on every rank -> same arm order everywhere
    rows: List[C.LatencyRow] = []
    full_trace_id = tr.trace_id.split("_shard")[0]
    for rep in range(a.repeats):
        order = list(arms) if rng.random() < 0.5 else list(reversed(arms))
        for arm in order:
            timer = SegmentTimer(enabled=True)
            x = make_arm(arm, tr, attn[arm], a.H, a, timer=timer)
            torch.cuda.synchronize(device)
            dist.barrier()
            t0 = time.perf_counter()
            res = run_segment(x)  # synchronizes at its end
            t_seg = time.perf_counter() - t0
            tc = time.perf_counter()
            o = x.out if a.dist_backend == "nccl" else x.out.cpu()
            gathered = [torch.empty_like(o) for _ in range(world)]
            dist.all_gather(gathered, o)  # final collection of every shard's outputs
            torch.cuda.synchronize(device)
            t_end = time.perf_counter()
            mine = {"rank": rank, "total_ms": (t_end - t0) * 1e3, "seg_ms": t_seg * 1e3,
                    "coord_ms": (t_end - tc) * 1e3, "cuda_ms": res.checkpoints[a.H].cuda_ms,
                    "comps": res.checkpoints[a.H].comps}
            allr: List[Dict] = [None] * world  # type: ignore[list-item]
            dist.all_gather_object(allr, mine)
            if rank == 0:
                slow = max(allr, key=lambda d: d["total_ms"])
                t = tel.sample()
                rows.append(C.LatencyRow(
                    schema_version=C.SCHEMA_VERSION, run_id=run_id, env_id=env_id, resource_id=resource_id,
                    git_sha=RX.git_sha(), gpu_name=props.name, sm_arch=f"sm_{props.major}{props.minor}",
                    num_resources_P=P, backend="flashinfer_fa2", kernel_names_dispatched="",
                    trace_id=f"{full_trace_id}_{a.mode}_P{P}", trace_sha256=tr.trace_sha256, split=tr.split,
                    timing_scope=(f"slowest_rank_{a.mode}_scaling" if a.layers_per_plan == 1
                                  else f"slowest_rank_{a.mode}_scaling_L{a.layers_per_plan}"), B=B_tot, L_orig_max=a.L, r=a.r,
                    pattern=a.pattern, H=a.H, M_budget_gib=float("nan"), budget_definition="not_applicable",
                    arm=arm, pair_idx=rep, arm_order=f"{order[0]}_first", feasible=True,
                    budget_rejection_type="none", **components_to_columns(slow["comps"]),
                    t_coord_ms=round(slow["coord_ms"], 6), t_ctrl_ms=0.0, C_cal_s=0.0,
                    t_segment_cuda_ms=round(slow["cuda_ms"], 6), t_segment_host_wall_ms=round(slow["total_ms"], 6),
                    max_abs_err_vs_oracle=float("nan"), max_rel_err_vs_oracle=float("nan"),
                    has_nan_inf=bool(not all(torch.isfinite(g).all() for g in gathered)),
                    sm_clock_mhz=t["sm_clock_mhz"], mem_clock_mhz=t["mem_clock_mhz"], gpu_temp_c=t["gpu_temp_c"],
                    power_w=t["power_w"], gpu_context_s=round(slow["total_ms"] / 1e3, 4),
                ))
            del x, gathered
    dist.barrier()
    wall = time.perf_counter() - t_proc0
    walls: List[float] = [None] * world  # type: ignore[list-item]
    dist.all_gather_object(walls, wall)
    if rank == 0:
        RX.write_latency_rows(out / "scaling.csv", rows)
        write_ledger(out_root, run_id, env_id, resource_id, a.exp_id, P, max(walls),
                     f"scale {a.mode} P={P} B_tot={B_tot} L={a.L} H={a.H} R={a.repeats}"
                     + (" SHARED-GPU SMOKE (not a scaling result)" if a.allow_shared_gpu and P > 1 else ""))
        med = {arm: float(np.median([r.t_segment_host_wall_ms for r in rows if r.arm == arm])) for arm in arms}
        print(f"[scale] {a.mode} P={P} B_tot={B_tot}: median slowest-rank segment {med} -> {out/'scaling.csv'}")
    dist.destroy_process_group()
    return 0


# =============================================================================
# stream + profile
# =============================================================================

def cmd_stream(a) -> int:
    t_proc0 = time.perf_counter()
    device = torch.device(a.device)
    run_id, env_id, resource_id = resolve_identity(a, device)
    n = a.mib * 2**20
    src = torch.ones(n // 4, dtype=torch.float32, device=device)
    dst = torch.empty_like(src)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize(device)
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    iters, elapsed = 0, 0.0
    s.record()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < a.seconds:
        dst.copy_(src)
        iters += 1
        if iters % 16 == 0:
            torch.cuda.synchronize(device)
    e.record()
    torch.cuda.synchronize(device)
    elapsed = s.elapsed_time(e) / 1e3
    gbps = 2 * n * iters / elapsed / 1e9
    res = {"run_id": run_id, "env_id": env_id, "resource_id": resource_id, "gpu": torch.cuda.get_device_name(device),
           "buffer_mib": a.mib, "iters": iters, "elapsed_s": elapsed, "d2d_copy_gbps_read_plus_write": gbps,
           "telemetry": GpuTelemetry(device.index or 0).sample()}
    out = Path(a.out_dir) / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "stream.json").write_text(json.dumps(res, indent=2) + "\n")
    write_ledger(Path(a.out_dir), run_id, env_id, resource_id, a.exp_id, 1, time.perf_counter() - t_proc0, "stream D2D")
    print(json.dumps(res, indent=2))
    return 0


def cmd_profile(a) -> int:
    t_proc0 = time.perf_counter()
    device = torch.device(a.device)
    torch.cuda.set_device(device)
    run_id, env_id, resource_id = resolve_identity(a, device)
    tr = build_trace(a, device)
    attn = make_attention(tr, device, a.workspace_mib)
    for _ in range(a.warmup):
        run_segment(make_arm(a.arm, tr, attn, a.H, a))
    timer = SegmentTimer(enabled=False, nvtx=True)
    x = make_arm(a.arm, tr, attn, a.H, a, timer=timer)
    torch.cuda.synchronize(device)
    torch.cuda.profiler.start()
    torch.cuda.nvtx.range_push(f"segment:{a.arm}:H{a.H}")
    res = run_segment(x)
    torch.cuda.nvtx.range_pop()
    torch.cuda.profiler.stop()
    print(json.dumps({"run_id": run_id, "arm": a.arm, "H": a.H, "trace_id": tr.trace_id,
                      "host_wall_ms": res.checkpoints[a.H].host_wall_ms}))
    write_ledger(Path(a.out_dir), run_id, env_id, resource_id, a.exp_id, 1, time.perf_counter() - t_proc0,
                 f"profile {a.arm} H={a.H} {tr.trace_id}")
    return 0


# =============================================================================
# CLI
# =============================================================================

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def budget_args(p):
        p.add_argument("--M-budget-gib", type=float, default=None,
                       help="incremental KV-harness budget; default = Qwen3-8B per-layer budget for nominal VRAM")
        p.add_argument("--nominal-vram-gib", type=float, default=None, help="e.g. 24 for RTX 4090/3090, 12 for 5070 Ti")

    p = sub.add_parser("latency", help="paired interleaved latency (results.csv)")
    add_trace_args(p); add_arm_args(p); add_run_args(p, "E1"); budget_args(p)
    p.add_argument("--arms", default="compact,masked")
    p.add_argument("--H-grid", default=",".join(map(str, DEFAULT_H_GRID)))
    p.add_argument("--horizon-mode", default="nested_prefix", choices=["nested_prefix", "independent"])
    p.add_argument("--pairs", type=int, default=10, help="initial R")
    p.add_argument("--max-pairs", type=int, default=30)
    p.add_argument("--pair-block", type=int, default=5, help="pairs added per extension")
    p.add_argument("--iqr-threshold", type=float, default=0.05, help="extend R while any rel IQR exceeds this")
    p.add_argument("--pair-seed", type=int, default=7)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--timing", default="components", choices=["components", "wall_only"])
    p.add_argument("--validate-arms", action="store_true", help="run arm invariant checks in the validation pass")
    p.add_argument("--allow-mismatch", action="store_true",
                   help="continue past failed oracle / cross-path / NaN checks (debugging only)")
    p.add_argument("--require-oracle", action="store_true",
                   help="fail before timed trials if the trace carries no Impl-B o_ref")
    p.set_defaults(func=cmd_latency)

    p = sub.add_parser("memory", help="isolated-subprocess peak memory (memory_isolated.csv)")
    add_trace_args(p); add_arm_args(p); add_run_args(p, "E1"); budget_args(p)
    p.add_argument("--arms", default="compact,masked")
    p.add_argument("--H-grid", default=",".join(map(str, DEFAULT_H_GRID)))
    p.add_argument("--replicates", type=int, default=1)
    p.set_defaults(func=cmd_memory)

    p = sub.add_parser("memory-child", help=argparse.SUPPRESS)
    p.add_argument("--config-json", required=True)
    p.set_defaults(func=cmd_memory_child)

    p = sub.add_parser("scale", help="torchrun request-shard scaling (scaling.csv)")
    add_trace_args(p); add_arm_args(p); add_run_args(p, "E3")
    p.set_defaults(L=32768, r=0.25, H=16)
    p.add_argument("--mode", default="strong", choices=["strong", "weak"])
    p.add_argument("--B-tot", type=int, default=8)
    p.add_argument("--B-per-gpu", type=int, default=2)
    p.add_argument("--H", type=int, default=16)
    p.add_argument("--arms", default="compact,masked")
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--pair-seed", type=int, default=7)
    p.add_argument("--dist-backend", default="nccl", choices=["nccl", "gloo"])
    p.add_argument("--allow-shared-gpu", action="store_true", help="smoke test: all ranks on cuda:0 (gloo only)")
    p.set_defaults(func=cmd_scale)

    p = sub.add_parser("stream", help="1-second D2D DRAM copy bandwidth (stream.json)")
    add_run_args(p, "E4")
    p.add_argument("--mib", type=int, default=1024)
    p.add_argument("--seconds", type=float, default=1.0)
    p.set_defaults(func=cmd_stream)

    p = sub.add_parser("profile", help="one NVTX-annotated segment for nsys/ncu")
    add_trace_args(p); add_arm_args(p); add_run_args(p, "E4")
    p.add_argument("--arm", default="compact", choices=list(ARM_CLASSES))
    p.add_argument("--H", type=int, default=16)
    p.add_argument("--warmup", type=int, default=3)
    p.set_defaults(func=cmd_profile)
    return ap


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    raise SystemExit(main())
