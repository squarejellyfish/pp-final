"""Executable data contracts and schema validators for Copy or Keep? (v1.2).

Standard-library only so Impl-A (GPU), Impl-B (CPU oracle/controller), and
Paper-A/B (plotting scripts) share identical column names, keys, and invariants
without coupling implementations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

SCHEMA_VERSION = "1.2"
ALLOWED_SPLITS = ("dev", "cal", "held_out")
ALLOWED_ARMS = ("compact", "masked", "indexed", "masked_nosync")  # last two: rebuttal ablations
ALLOWED_DTYPES = ("bfloat16", "float16")
ALLOWED_TRACE_SOURCES = ("synthetic", "qwen3_8b_real")
DEFAULT_TOLERANCES_BY_DTYPE: Dict[str, Tuple[float, float]] = {
    "float16": (2e-3, 2e-3),
    "bfloat16": (1.5e-2, 1.5e-2),
}
QWEN3_8B_NUM_LAYERS = 36
QWEN3_8B_WEIGHTS_GIB_BF16 = 15.26
DEFAULT_LAYERS_PER_PLAN = QWEN3_8B_NUM_LAYERS
DEFAULT_L2_FLUSH_MIB = 128.0
DEFAULT_MAX_RING_MIB = 1024.0
ALLOWED_OBS_ORDERS = ("query_before_append", "append_before_query")
ALLOWED_CROSSING_OUTCOMES = (
    "resolved_crossover",
    "sampled_range_advantage",
    "partially_resolved",
    "insufficient_evidence",
)
CORE_EXPERIMENTS = ("E0", "E1", "E2", "E3", "E4")
CORE_BUDGET_CAP_GPU_HR = 6.75
RESERVE_BUDGET_GPU_HR = 1.25
HARD_BUDGET_CAP_GPU_HR = 8.00

ISOLATED_MEM_KEY_FIELDS = (
    "env_id",
    "resource_id",
    "trace_id",
    "trace_sha256",
    "arm",
    "H",
)


class ContractError(ValueError):
    """Raised when a manifest, result row, join, or budget violates v1.2 contracts."""


@dataclass(frozen=True)
class EventSpec:
    event_step: int
    coordinate_system: str
    seq_orig_lens: Tuple[int, ...]
    survivor_counts: Tuple[int, ...]
    survivor_token_ids_npz_key: str
    logical_pos_npz_key: str
    initial_page_permutation_npz_key: str

    def validate(self) -> None:
        if self.coordinate_system != "immutable_token_id":
            raise ContractError(
                f"coordinate_system must be 'immutable_token_id', got {self.coordinate_system!r}"
            )
        if len(self.seq_orig_lens) != len(self.survivor_counts):
            raise ContractError("seq_orig_lens and survivor_counts length mismatch")
        for orig, kept in zip(self.seq_orig_lens, self.survivor_counts):
            if orig < 0 or kept < 0 or kept > orig:
                raise ContractError(f"Invalid lengths: orig={orig}, kept={kept}")


@dataclass(frozen=True)
class TraceManifestEntry:
    schema_version: str
    trace_id: str
    family_id: str
    split: str
    rng_seed: int
    dtype: str
    kv_layout: str
    page_size: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    batch_size: int
    horizon_grid_H: Tuple[int, ...]
    observation_order: str
    eviction_pattern: str
    retention_target: float
    max_steps: int
    trace_sha256: str
    trace_source: str = "synthetic"
    model_name: str = "Qwen/Qwen3-8B"
    layer_idx: Optional[int] = None

    def validate(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ContractError(
                f"Expected schema_version {SCHEMA_VERSION!r}, got {self.schema_version!r}"
            )
        if self.split not in ALLOWED_SPLITS:
            raise ContractError(f"Invalid split {self.split!r}")
        if self.observation_order not in ALLOWED_OBS_ORDERS:
            raise ContractError(f"Invalid observation_order {self.observation_order!r}")
        if self.dtype not in ALLOWED_DTYPES:
            raise ContractError(f"Expected dtype in {ALLOWED_DTYPES!r}, got {self.dtype!r}")
        if self.trace_source not in ALLOWED_TRACE_SOURCES:
            raise ContractError(
                f"Expected trace_source in {ALLOWED_TRACE_SOURCES!r}, got {self.trace_source!r}"
            )
        if self.trace_source == "qwen3_8b_real":
            if self.layer_idx is None or not (0 <= self.layer_idx < QWEN3_8B_NUM_LAYERS):
                raise ContractError(
                    f"qwen3_8b_real traces require 0 <= layer_idx < {QWEN3_8B_NUM_LAYERS}, got {self.layer_idx!r}"
                )
        if self.kv_layout != "NHD_tuple":
            raise ContractError(f"Expected kv_layout 'NHD_tuple', got {self.kv_layout!r}")
        if self.page_size <= 0 or self.head_dim <= 0 or self.batch_size <= 0:
            raise ContractError("page_size, head_dim, and batch_size must be positive")
        if self.num_qo_heads % self.num_kv_heads != 0:
            raise ContractError("num_qo_heads must be a multiple of num_kv_heads")
        if not self.horizon_grid_H or any(h <= 0 for h in self.horizon_grid_H):
            raise ContractError("horizon_grid_H must contain positive integers")
        if self.max_steps < max(self.horizon_grid_H):
            raise ContractError(
                f"max_steps ({self.max_steps}) < max(horizon_grid_H) ({max(self.horizon_grid_H)})"
            )
        if not self.trace_sha256 or len(self.trace_sha256) < 16:
            raise ContractError("trace_sha256 must be a non-empty hex digest")


@dataclass(frozen=True)
class LatencyRow:
    schema_version: str
    run_id: str
    env_id: str
    resource_id: str
    git_sha: str
    gpu_name: str
    sm_arch: str
    num_resources_P: int
    backend: str
    kernel_names_dispatched: str
    trace_id: str
    trace_sha256: str
    split: str
    timing_scope: str
    B: int
    L_orig_max: int
    r: float
    pattern: str
    H: int
    M_budget_gib: float
    budget_definition: str
    arm: str
    pair_idx: int
    arm_order: str
    feasible: bool
    budget_rejection_type: str
    t_index_ms: float
    t_copy_ms: float
    t_mask_build_ms: float
    t_mask_pack_ms: float
    t_init_plan_ms: float
    t_init_maint_total_ms: float
    t_append_sum_ms: float
    t_step_mask_upd_sum_ms: float
    t_replan_sum_ms: float
    t_attn_cuda_sum_ms: float
    t_coord_ms: float
    t_ctrl_ms: float
    C_cal_s: float
    t_segment_cuda_ms: float
    t_segment_host_wall_ms: float
    max_abs_err_vs_oracle: float
    max_rel_err_vs_oracle: float
    has_nan_inf: bool
    sm_clock_mhz: int
    mem_clock_mhz: int
    gpu_temp_c: int
    power_w: float
    gpu_context_s: float

    def join_key(self) -> Tuple[str, str, str, str, str, int]:
        return (
            self.env_id,
            self.resource_id,
            self.trace_id,
            self.trace_sha256,
            self.arm,
            self.H,
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class IsolatedMemoryRow:
    run_id: str
    env_id: str
    resource_id: str
    trace_id: str
    trace_sha256: str
    arm: str
    H: int
    replicate_id: int
    baseline_alloc_gib: float
    baseline_reserved_gib: float
    peak_alloc_gib: float
    peak_reserved_gib: float
    nvml_process_peak_gib: float
    scratch_planes_coexist_bool: bool
    device_oom_bool: bool
    sim_budget_exceeded_bool: bool

    def join_key(self) -> Tuple[str, str, str, str, str, int]:
        return (
            self.env_id,
            self.resource_id,
            self.trace_id,
            self.trace_sha256,
            self.arm,
            self.H,
        )

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class GpuLedgerRow:
    run_id: str
    env_id: str
    resource_id: str
    exp_id: str
    num_active_gpus: int
    wall_s: float
    notes: str = ""

    @property
    def gpu_hours_billed(self) -> float:
        return (self.num_active_gpus * self.wall_s) / 3600.0


@dataclass(frozen=True)
class CrossoverBracket:
    h_lo: int
    h_hi: int
    direction: str  # "masked_to_compact" | "compact_to_masked"


@dataclass(frozen=True)
class Decision:
    path: str  # "compact" | "masked" | "infeasible"
    brackets: Tuple[CrossoverBracket, ...]
    H_star_const: Optional[float]
    T_pred_ms: Optional[float]
    peak_gib: float
    budget_rejection_type: str = "none"


def tolerances_for_dtype(dtype: str) -> Tuple[float, float]:
    """Return (rtol, atol) calibrated to IEEE binary16 or bfloat16 mantissa precision."""
    if dtype not in DEFAULT_TOLERANCES_BY_DTYPE:
        raise ContractError(f"Unsupported dtype for tolerance lookup: {dtype!r}")
    return DEFAULT_TOLERANCES_BY_DTYPE[dtype]


def qwen3_8b_per_layer_kv_budget_gib(
    vram_gib: float,
    weights_gib: float = QWEN3_8B_WEIGHTS_GIB_BF16,
    runtime_overhead_gib: float = 1.74,
    num_layers: int = QWEN3_8B_NUM_LAYERS,
) -> float:
    """Derive realistic per-layer KV budget from a 36-layer Qwen3-8B deployment envelope."""
    if num_layers <= 0:
        raise ContractError("num_layers must be positive")
    avail = vram_gib - weights_gib - runtime_overhead_gib
    if avail <= 0.0:
        raise ContractError(
            f"No KV headroom for {weights_gib:.2f} GiB weights + {runtime_overhead_gib:.2f} GiB overhead in {vram_gib:.2f} GiB VRAM"
        )
    return avail / float(num_layers)


def compute_pool_ring_size(
    layers_per_plan: int,
    active_pool_bytes: int,
    l2_flush_bytes: int,
    peak_per_slot_bytes: Optional[int] = None,
    max_ring_bytes: int = int(DEFAULT_MAX_RING_MIB * (1 << 20)),
) -> int:
    """Choose K distinct KV pools for N-layer plan amortization so repeated layers stream from DRAM.

    When ``layers_per_plan == 1`` or ``l2_flush_bytes <= 0``, returns ``1`` (no ring overhead, used
    for unit tests and isolated single-layer peak-memory runs).  Otherwise picks the smallest
    ``K <= layers_per_plan`` with ``K * active_pool_bytes >= l2_flush_bytes``, capped by
    ``max_ring_bytes // peak_per_slot_bytes`` so small-VRAM targets (12 GiB laptop) stay safe.
    """
    if layers_per_plan < 1:
        raise ContractError(f"layers_per_plan must be >= 1, got {layers_per_plan}")
    if layers_per_plan == 1 or l2_flush_bytes <= 0 or active_pool_bytes <= 0:
        return 1
    needed = (l2_flush_bytes + active_pool_bytes - 1) // active_pool_bytes
    slot_peak = active_pool_bytes if peak_per_slot_bytes is None else max(peak_per_slot_bytes, active_pool_bytes)
    max_by_mem = max(1, max_ring_bytes // slot_peak) if max_ring_bytes > 0 and slot_peak > 0 else layers_per_plan
    return max(1, min(layers_per_plan, needed, max_by_mem))


def latency_csv_columns() -> Tuple[str, ...]:
    return tuple(f.name for f in fields(LatencyRow))


def memory_csv_columns() -> Tuple[str, ...]:
    return tuple(f.name for f in fields(IsolatedMemoryRow))


def validate_manifest_splits(entries: Sequence[TraceManifestEntry]) -> None:
    """Reject split leakage across trace_id or family_id and validate each entry."""
    seen_traces: Dict[str, str] = {}
    seen_families: Dict[str, str] = {}
    for entry in entries:
        entry.validate()
        if entry.trace_id in seen_traces:
            raise ContractError(f"Duplicate trace_id in manifest: {entry.trace_id!r}")
        seen_traces[entry.trace_id] = entry.split
        if entry.family_id in seen_families and seen_families[entry.family_id] != entry.split:
            raise ContractError(
                f"Split leakage for family_id {entry.family_id!r}: "
                f"{seen_families[entry.family_id]!r} vs {entry.split!r}"
            )
        seen_families[entry.family_id] = entry.split


def validate_latency_memory_join(
    latency_rows: Sequence[LatencyRow],
    memory_rows: Sequence[IsolatedMemoryRow],
) -> Dict[Tuple[str, str, str, str, str, int], IsolatedMemoryRow]:
    """Enforce strict N:1 join on (env_id, resource_id, trace_id, trace_sha256, arm, H)."""
    mem_index: Dict[Tuple[str, str, str, str, str, int], IsolatedMemoryRow] = {}
    for m in memory_rows:
        if m.arm not in ALLOWED_ARMS:
            raise ContractError(f"Invalid arm in memory row: {m.arm!r}")
        key = m.join_key()
        if key in mem_index:
            raise ContractError(
                f"Many-to-many join prevented: duplicate isolated memory key {key!r}. "
                "Aggregate replicates to one validated capacity estimate before joining."
            )
        mem_index[key] = m

    for r in latency_rows:
        if r.arm not in ALLOWED_ARMS:
            raise ContractError(f"Invalid arm in latency row: {r.arm!r}")
        if r.split not in ALLOWED_SPLITS:
            raise ContractError(f"Invalid split in latency row: {r.split!r}")
        key = r.join_key()
        if key not in mem_index:
            raise ContractError(f"Missing isolated memory record for latency key {key!r}")

    return mem_index


def validate_budget_ledger(
    rows: Iterable[GpuLedgerRow],
    core_cap_hr: float = CORE_BUDGET_CAP_GPU_HR,
    hard_cap_hr: float = HARD_BUDGET_CAP_GPU_HR,
) -> Dict[str, float]:
    """Compute billed GPU-hours across all active GPUs and check unified 6.75 / 8.00 caps."""
    core_hr = 0.0
    reserve_hr = 0.0
    for row in rows:
        if row.num_active_gpus <= 0 or row.wall_s < 0:
            raise ContractError(f"Invalid ledger entry: {row}")
        if row.exp_id in CORE_EXPERIMENTS:
            core_hr += row.gpu_hours_billed
        elif row.exp_id == "E5":
            reserve_hr += row.gpu_hours_billed
        else:
            raise ContractError(f"Unknown exp_id {row.exp_id!r}; expected E0..E5")
    total_hr = core_hr + reserve_hr
    return {
        "core_gpu_hr": core_hr,
        "reserve_gpu_hr": reserve_hr,
        "total_gpu_hr": total_hr,
        "core_within_cap": float(core_hr <= core_cap_hr + 1e-9),
        "total_within_cap": float(total_hr <= hard_cap_hr + 1e-9),
    }


def find_cumulative_brackets(
    H_grid: Sequence[int],
    delta_T_by_H: Mapping[int, float],
    noise_seg_ms: float,
) -> List[CrossoverBracket]:
    """Detect all standard, reverse, and multi-crossing brackets from cumulative curves.

    delta_T_by_H[h] = T_masked(h) - T_compact(h) in ms:
      > +noise_seg_ms -> compact faster (+1)
      < -noise_seg_ms -> masked faster  (-1)
    """
    if noise_seg_ms < 0:
        raise ContractError("noise_seg_ms must be non-negative")
    brackets: List[CrossoverBracket] = []
    prev_h: Optional[int] = None
    prev_sign = 0
    for h in sorted(H_grid):
        d = delta_T_by_H[h]
        if abs(d) <= noise_seg_ms:
            continue
        sign = 1 if d > 0 else -1
        if prev_sign != 0 and sign != prev_sign and prev_h is not None:
            direction = "masked_to_compact" if sign > 0 else "compact_to_masked"
            brackets.append(CrossoverBracket(h_lo=prev_h, h_hi=h, direction=direction))
        prev_h, prev_sign = h, sign
    return brackets


def classify_pointwise_ci_grid(
    ci_by_H: Mapping[int, Tuple[float, float]],
) -> str:
    """Classify paired masked-minus-compact pointwise 95% CIs across prespecified H grid.

    Returns one of ALLOWED_CROSSING_OUTCOMES:
      - 'insufficient_evidence': every CI spans zero (neither arm demonstrated dominance).
      - 'resolved_crossover': at least one strictly positive CI and one strictly negative CI.
      - 'sampled_range_advantage': all CIs resolve to the exact same strict sign.
      - 'partially_resolved': some resolve to one sign while others span zero.
    """
    if not ci_by_H:
        raise ContractError("ci_by_H cannot be empty")
    signs: List[int] = []
    for h in sorted(ci_by_H):
        lo, hi = ci_by_H[h]
        if lo > hi:
            raise ContractError(f"Invalid CI at H={h}: lo={lo} > hi={hi}")
        if lo > 0.0:
            signs.append(1)
        elif hi < 0.0:
            signs.append(-1)
        else:
            signs.append(0)

    has_pos = any(s > 0 for s in signs)
    has_neg = any(s < 0 for s in signs)
    if not has_pos and not has_neg:
        return "insufficient_evidence"
    if has_pos and has_neg:
        return "resolved_crossover"
    if all(s == signs[0] for s in signs):
        return "sampled_range_advantage"
    return "partially_resolved"
