"""CPU unit tests for v1.2 data contracts, join guards, crossovers, and CI classification."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C


def _make_manifest_entry(trace_id: str, family_id: str, split: str, max_steps: int = 64):
    return C.TraceManifestEntry(
        schema_version=C.SCHEMA_VERSION,
        trace_id=trace_id,
        family_id=family_id,
        split=split,
        rng_seed=20261122,
        dtype="float16",
        kv_layout="NHD_tuple",
        page_size=16,
        num_qo_heads=32,
        num_kv_heads=8,
        head_dim=128,
        batch_size=2,
        horizon_grid_H=(1, 2, 4, 8, 16, 32, 64),
        observation_order="append_before_query",
        eviction_pattern="scattered",
        retention_target=0.25,
        max_steps=max_steps,
        trace_sha256="a" * 64,
    )


def _make_latency_row(arm: str = "compact", H: int = 16, pair_idx: int = 0):
    return C.LatencyRow(
        schema_version=C.SCHEMA_VERSION,
        run_id="r1",
        env_id="env1",
        resource_id="gpu0",
        git_sha="deadbeef",
        gpu_name="RTX 4090",
        sm_arch="sm_89",
        num_resources_P=1,
        backend="flashinfer_fa2",
        kernel_names_dispatched="fa2_none",
        trace_id="t1",
        trace_sha256="a" * 64,
        split="dev",
        timing_scope="per_segment",
        B=2,
        L_orig_max=8192,
        r=0.25,
        pattern="scattered",
        H=H,
        M_budget_gib=1.0,
        budget_definition="incremental_kv_harness_bytes",
        arm=arm,
        pair_idx=pair_idx,
        arm_order="compact_first",
        feasible=True,
        budget_rejection_type="none",
        t_index_ms=0.01,
        t_copy_ms=0.20,
        t_mask_build_ms=0.0,
        t_mask_pack_ms=0.0,
        t_init_plan_ms=0.04,
        t_init_maint_total_ms=0.25,
        t_append_sum_ms=0.05,
        t_step_mask_upd_sum_ms=0.0,
        t_replan_sum_ms=0.20,
        t_attn_cuda_sum_ms=1.00,
        t_coord_ms=0.0,
        t_ctrl_ms=0.02,
        C_cal_s=0.0,
        t_segment_cuda_ms=1.50,
        t_segment_host_wall_ms=1.58,
        max_abs_err_vs_oracle=0.0004,
        max_rel_err_vs_oracle=0.0003,
        has_nan_inf=False,
        sm_clock_mhz=2520,
        mem_clock_mhz=10501,
        gpu_temp_c=60,
        power_w=180.0,
        gpu_context_s=0.5,
    )


def _make_memory_row(arm: str = "compact", H: int = 16, replicate_id: int = 0):
    return C.IsolatedMemoryRow(
        run_id="r1",
        env_id="env1",
        resource_id="gpu0",
        trace_id="t1",
        trace_sha256="a" * 64,
        arm=arm,
        H=H,
        replicate_id=replicate_id,
        baseline_alloc_gib=0.01,
        baseline_reserved_gib=0.02,
        peak_alloc_gib=0.20,
        peak_reserved_gib=0.26,
        nvml_process_peak_gib=0.55,
        scratch_planes_coexist_bool=False,
        device_oom_bool=False,
        sim_budget_exceeded_bool=False,
    )


def test_manifest_split_and_horizon_guards():
    e1 = _make_manifest_entry("dev_01", "fam_A", "dev", max_steps=64)
    e2 = _make_manifest_entry("ho_01", "fam_B", "held_out", max_steps=64)
    C.validate_manifest_splits([e1, e2])

    # Split leakage on same family must fail
    try:
        C.validate_manifest_splits([e1, _make_manifest_entry("ho_02", "fam_A", "held_out")])
        raise AssertionError("Expected split leakage error")
    except C.ContractError:
        pass

    # max_steps < max(horizon_grid_H) must fail
    try:
        C.validate_manifest_splits([_make_manifest_entry("dev_bad", "fam_C", "dev", max_steps=32)])
        raise AssertionError("Expected max_steps error")
    except C.ContractError:
        pass


def test_n_to_1_join_and_mixed_horizon_guard():
    lat = [_make_latency_row("compact", 16, pair_idx=i) for i in range(5)]
    mem = [_make_memory_row("compact", 16)]
    idx = C.validate_latency_memory_join(lat, mem)
    assert len(idx) == 1

    # Duplicate isolated memory row for same key must be rejected (M:N guard)
    try:
        C.validate_latency_memory_join(lat, [_make_memory_row("compact", 16, 0), _make_memory_row("compact", 16, 1)])
        raise AssertionError("Expected M:N duplicate rejection")
    except C.ContractError:
        pass

    # Wrong horizon must be rejected (mixed-horizon guard)
    try:
        C.validate_latency_memory_join(lat, [_make_memory_row("compact", 32)])
        raise AssertionError("Expected missing (arm, H) key rejection")
    except C.ContractError:
        pass


def test_cumulative_crossover_regressions():
    # 1. Standard crossover: dM0=+0.56, d_step=+0.36 -> crosses between H=1 and H=2
    std_delta = {h: -0.56 + 0.36 * h for h in (1, 2, 4, 8, 16)}
    b_std = C.find_cumulative_brackets([1, 2, 4, 8, 16], std_delta, noise_seg_ms=0.03)
    assert b_std == [C.CrossoverBracket(1, 2, "masked_to_compact")], b_std

    # 2. Reverse crossover: dM0=-2.0, d_step=-0.5 -> compact wins H<4, ties H=4, loses H>4
    rev_delta = {h: 2.0 - 0.5 * h for h in (1, 2, 3, 4, 5, 6, 8)}
    b_rev = C.find_cumulative_brackets([1, 2, 3, 4, 5, 6, 8], rev_delta, noise_seg_ms=1e-6)
    assert b_rev == [C.CrossoverBracket(3, 5, "compact_to_masked")], b_rev

    # 3. Multi-crossing variable-step case: initial compact penalty 3 ms, step diffs +6, -10, +10 -> cum +3, -7, +3
    multi_delta = {1: 3.0, 2: -7.0, 3: 3.0}
    b_multi = C.find_cumulative_brackets([1, 2, 3], multi_delta, noise_seg_ms=1e-6)
    assert b_multi == [
        C.CrossoverBracket(1, 2, "compact_to_masked"),
        C.CrossoverBracket(2, 3, "masked_to_compact"),
    ], b_multi


def test_pointwise_ci_four_outcomes():
    assert C.classify_pointwise_ci_grid({1: (-0.5, 0.4), 4: (-0.2, 0.3), 16: (-0.1, 0.1)}) == "insufficient_evidence"
    assert C.classify_pointwise_ci_grid({1: (-0.4, -0.1), 8: (0.2, 0.6)}) == "resolved_crossover"
    assert C.classify_pointwise_ci_grid({1: (0.1, 0.3), 8: (0.5, 0.9)}) == "sampled_range_advantage"
    assert C.classify_pointwise_ci_grid({1: (-0.1, 0.2), 8: (0.4, 0.8)}) == "partially_resolved"


def test_budget_ledger_multi_gpu_billing():
    rows = [
        C.GpuLedgerRow("r0", "e", "g", "E0", num_active_gpus=1, wall_s=3600 * 1.5),
        C.GpuLedgerRow("r1", "e", "g", "E1", num_active_gpus=1, wall_s=3600 * 2.0),
        C.GpuLedgerRow("r2", "e", "g", "E2", num_active_gpus=1, wall_s=3600 * 2.0),
        C.GpuLedgerRow("r3", "e", "g", "E3", num_active_gpus=4, wall_s=675.0),  # 4 * 675 / 3600 = 0.75 GPU-hr
        C.GpuLedgerRow("r4", "e", "g", "E4", num_active_gpus=1, wall_s=1800.0),  # 0.50 GPU-hr
        C.GpuLedgerRow("r5", "e", "g", "E5", num_active_gpus=1, wall_s=3600 * 1.25),
    ]
    summary = C.validate_budget_ledger(rows)
    assert abs(summary["core_gpu_hr"] - 6.75) < 1e-9
    assert abs(summary["total_gpu_hr"] - 8.00) < 1e-9
    assert summary["core_within_cap"] == 1.0
    assert summary["total_within_cap"] == 1.0


def test_qwen3_8b_hybrid_dtype_trace_source_and_budget():
    # Both bfloat16 (Qwen3-8B native) and float16 (fallback) are accepted; float32 is rejected.
    bf16_real = C.TraceManifestEntry(
        schema_version=C.SCHEMA_VERSION,
        trace_id="ho_qwen3_l18_32k",
        family_id="fam_qwen3_32k",
        split="held_out",
        rng_seed=20261123,
        dtype="bfloat16",
        kv_layout="NHD_tuple",
        page_size=16,
        num_qo_heads=32,
        num_kv_heads=8,
        head_dim=128,
        batch_size=1,
        horizon_grid_H=(1, 2, 4, 8, 16, 32, 64),
        observation_order="append_before_query",
        eviction_pattern="qwen3_attn_score",
        retention_target=0.25,
        max_steps=64,
        trace_sha256="b" * 64,
        trace_source="qwen3_8b_real",
        model_name="Qwen/Qwen3-8B",
        layer_idx=18,
    )
    bf16_real.validate()

    assert C.tolerances_for_dtype("float16") == (2e-3, 2e-3)
    assert C.tolerances_for_dtype("bfloat16") == (1.5e-2, 1.5e-2)

    budget_24g = C.qwen3_8b_per_layer_kv_budget_gib(24.0)
    assert abs(budget_24g - (7.0 / 36.0)) < 1e-6, budget_24g

    # Real Qwen3-8B trace without valid layer_idx must fail
    try:
        C.TraceManifestEntry(
            **{**bf16_real.__dict__, "layer_idx": None}
        ).validate()
        raise AssertionError("Expected missing layer_idx error")
    except C.ContractError:
        pass

    # Unsupported dtype must fail
    try:
        C.TraceManifestEntry(
            **{**bf16_real.__dict__, "dtype": "float32"}
        ).validate()
        raise AssertionError("Expected unsupported dtype error")
    except C.ContractError:
        pass


def test_compute_pool_ring_size_anti_l2_and_vram_guard():
    MIB = 1 << 20
    # N=1 or l2_flush=0 always yields 1 (zero overhead for tests & isolated memory)
    assert C.compute_pool_ring_size(1, 8 * MIB, 128 * MIB) == 1
    assert C.compute_pool_ring_size(36, 8 * MIB, 0) == 1
    # B=1, L=8k, r=0.25 Compact: 8 MiB active, 40 MiB peak/slot -> K=16 (128 MiB ring, 640 MiB peak)
    assert C.compute_pool_ring_size(36, 8 * MIB, 128 * MIB, peak_per_slot_bytes=40 * MIB) == 16
    # B=1, L=8k Masked: 32 MiB active -> K=4 (128 MiB ring)
    assert C.compute_pool_ring_size(36, 32 * MIB, 128 * MIB, peak_per_slot_bytes=32 * MIB) == 4
    # B=1, L=32k, r=0.5 Compact: 64 MiB active, 192 MiB peak/slot -> K=2
    assert C.compute_pool_ring_size(36, 64 * MIB, 128 * MIB, peak_per_slot_bytes=192 * MIB) == 2
    # Large pools (>= 128 MiB) need only K=1
    assert C.compute_pool_ring_size(36, 128 * MIB, 128 * MIB, peak_per_slot_bytes=512 * MIB) == 1
    assert C.compute_pool_ring_size(36, 256 * MIB, 128 * MIB, peak_per_slot_bytes=768 * MIB) == 1
    # Ring never exceeds layers_per_plan
    assert C.compute_pool_ring_size(4, 8 * MIB, 128 * MIB, peak_per_slot_bytes=40 * MIB) == 4
    # Ring respects max_ring_bytes cap for small-VRAM GPUs
    assert C.compute_pool_ring_size(36, 8 * MIB, 128 * MIB, peak_per_slot_bytes=40 * MIB, max_ring_bytes=200 * MIB) == 5
    # Invalid layers_per_plan must fail
    try:
        C.compute_pool_ring_size(0, 8 * MIB, 128 * MIB)
        raise AssertionError("Expected layers_per_plan error")
    except C.ContractError:
        pass


if __name__ == "__main__":
    test_manifest_split_and_horizon_guards()
    test_n_to_1_join_and_mixed_horizon_guard()
    test_cumulative_crossover_regressions()
    test_pointwise_ci_four_outcomes()
    test_budget_ledger_multi_gpu_billing()
    test_qwen3_8b_hybrid_dtype_trace_source_and_budget()
    test_compute_pool_ring_size_anti_l2_and_vram_guard()
    print("ALL CONTRACT TESTS PASSED (7/7)")
