"""CPU tests for result_export: schema-checked CSV round trips, replicate aggregation, N:1 joins, ledger."""

from __future__ import annotations

import math

import pytest

import contracts as C
import result_export as RX


def _lat(arm="compact", H=4, pair=0, **kw) -> C.LatencyRow:
    base = dict(
        schema_version=C.SCHEMA_VERSION, run_id="r", env_id="e", resource_id="g0", git_sha="abc", gpu_name="X",
        sm_arch="sm_89", num_resources_P=1, backend="flashinfer_fa2", kernel_names_dispatched="k1;k2",
        trace_id="t", trace_sha256="f" * 64, split="dev", timing_scope="per_segment_nested_prefix", B=1,
        L_orig_max=8192, r=0.25, pattern="scattered", H=H, M_budget_gib=0.194,
        budget_definition="incremental_kv_harness_bytes", arm=arm, pair_idx=pair, arm_order="compact_first",
        feasible=True, budget_rejection_type="none", t_index_ms=0.1, t_copy_ms=0.2, t_mask_build_ms=0.0,
        t_mask_pack_ms=0.0, t_init_plan_ms=0.3, t_init_maint_total_ms=0.6, t_append_sum_ms=0.1,
        t_step_mask_upd_sum_ms=0.0, t_replan_sum_ms=1.0, t_attn_cuda_sum_ms=0.5, t_coord_ms=0.0, t_ctrl_ms=0.0,
        C_cal_s=0.0, t_segment_cuda_ms=2.0, t_segment_host_wall_ms=2.1, max_abs_err_vs_oracle=float("nan"),
        max_rel_err_vs_oracle=float("nan"), has_nan_inf=False, sm_clock_mhz=2520, mem_clock_mhz=10501,
        gpu_temp_c=50, power_w=100.0, gpu_context_s=0.1)
    base.update(kw)
    return C.LatencyRow(**base)


def _mem(arm="compact", H=4, rep=0, peak=0.19, coexist=False) -> C.IsolatedMemoryRow:
    return C.IsolatedMemoryRow(run_id="m", env_id="e", resource_id="g0", trace_id="t", trace_sha256="f" * 64,
                               arm=arm, H=H, replicate_id=rep, baseline_alloc_gib=0.0, baseline_reserved_gib=0.0,
                               peak_alloc_gib=peak, peak_reserved_gib=peak + 0.01, nvml_process_peak_gib=0.8,
                               scratch_planes_coexist_bool=coexist, device_oom_bool=False,
                               sim_budget_exceeded_bool=peak > 0.194)


def test_latency_csv_roundtrip(tmp_path):
    p = tmp_path / "results.csv"
    rows = [_lat(arm=a, H=h, pair=i) for i in range(2) for a in C.ALLOWED_ARMS for h in (1, 4)]
    assert RX.write_latency_rows(p, rows) == len(rows)
    back = RX.read_rows(p, C.LatencyRow)
    assert len(back) == len(rows)
    for a, b in zip(rows, back):
        for k, v in a.to_dict().items():
            w = getattr(b, k)
            if isinstance(v, float) and math.isnan(v):
                assert math.isnan(w)
            else:
                assert w == v, k


def test_append_refuses_schema_drift(tmp_path):
    p = tmp_path / "x.csv"
    RX.append_rows(p, ("a", "b"), [{"a": 1, "b": 2}])
    with pytest.raises(C.ContractError):
        RX.append_rows(p, ("a", "c"), [{"a": 1, "c": 2}])
    with pytest.raises(C.ContractError):
        RX.append_rows(p, ("a", "b"), [{"a": 1}])


def test_replicate_aggregation_enables_n_to_1_join(tmp_path):
    mem = [_mem("compact", 4, 0, 0.19), _mem("compact", 4, 1, 0.21, coexist=True), _mem("masked", 4, 0, 0.12)]
    lat = [_lat("compact", 4, i) for i in range(3)] + [_lat("masked", 4, i) for i in range(3)]
    with pytest.raises(C.ContractError, match="Many-to-many"):
        C.validate_latency_memory_join(lat, mem)
    agg = RX.aggregate_memory_replicates(mem)
    idx = C.validate_latency_memory_join(lat, agg)
    comp = idx[("e", "g0", "t", "f" * 64, "compact", 4)]
    assert comp.peak_alloc_gib == pytest.approx(0.21) and comp.scratch_planes_coexist_bool
    assert comp.sim_budget_exceeded_bool


def test_ledger_roundtrip_and_budget(tmp_path):
    p = tmp_path / "gpu_ledger.csv"
    RX.append_ledger(p, C.GpuLedgerRow("a", "e", "g0", "E0", 1, 1800.0, "pilot"))
    RX.append_ledger(p, C.GpuLedgerRow("b", "e", "g0-3", "E3", 4, 900.0, "scale P=4"))
    rows = RX.read_ledger(p)
    s = C.validate_budget_ledger(rows)
    assert s["core_gpu_hr"] == pytest.approx(0.5 + 1.0)
    assert s["core_within_cap"] == 1.0


def test_validate_cli(tmp_path, capsys):
    lp, mp, gp = tmp_path / "r.csv", tmp_path / "m.csv", tmp_path / "l.csv"
    RX.write_latency_rows(lp, [_lat("compact", 4), _lat("masked", 4)])
    RX.write_memory_rows(mp, [_mem("compact", 4), _mem("masked", 4)])
    RX.append_ledger(gp, C.GpuLedgerRow("a", "e", "g0", "E1", 1, 60.0))
    assert RX.main(["validate", "--results", str(lp), "--memory", str(mp), "--ledger", str(gp)]) == 0
    out = capsys.readouterr().out
    assert '"joined_keys": 2' in out
