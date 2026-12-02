"""Cost-aware Copy-vs-Keep controller (Impl-B; spec section 4).

    T(S, H) = M0(S) + sum_{t=1..H} step(S, t) + T_ctrl          (S in {compact, masked})

over the memory-feasible set {S : M_peak(S, H) <= M_budget}.  The winner at integer H comes from
the full cumulative curves; crossover brackets use ``contracts.find_cumulative_brackets``; ties
within ``noise_seg_ms`` go to the lower predicted peak memory arm.

Models
  * :class:`TabulatedCostModel` -- explicit per-arm init and per-step costs (regression tests,
    hand analysis).
  * :class:`LinearCostModel` -- four non-negative ridge components fitted on the reference GPU
    (spec 4.4): init_compact, init_masked, step_compact, step_masked, each linear in DRAM bytes,
    scatter indicator and batch size.
  * :class:`AdaptedCostModel` -- low-rank target adaptation f_target,k = s_k * f_src,k + delta_k
    with a rank-2 identifiability check (spec 4.4).
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field, replace
from typing import Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

import contracts as C

ARMS = ("compact", "masked")
GIB = float(1 << 30)
MIB = float(1 << 20)
COMPONENTS = ("init_compact", "init_masked", "step_compact", "step_masked")
FEATURES: Dict[str, Tuple[str, ...]] = {
    # initial maintenance: index translation + K/V gather (compact) | mask build/pack (masked)
    "init_compact": ("one", "copy_mib", "kept_mtok", "scatter", "B"),
    "init_masked": ("one", "mask_mib", "B"),
    # per-step total = append + mask update + replan + attention read
    "step_compact": ("one", "read_mib", "B"),
    "step_masked": ("one", "read_mib", "scatter", "B"),
}
BYTE_FEATURES = ("copy_mib", "mask_mib", "read_mib")


# ---------------------------------------------------------------------------
# Workload description
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Workload:
    L_orig: Tuple[int, ...]
    L_kept: Tuple[int, ...]
    pattern: str
    H: int
    H_max: int = 64
    page_size: int = 16
    num_kv_heads: int = 8
    head_dim: int = 128
    elem_bytes: int = 2

    def __post_init__(self):
        if len(self.L_orig) != len(self.L_kept) or not self.L_orig:
            raise C.ContractError("L_orig and L_kept must be non-empty and equal length")
        if any(k < 0 or k > o for o, k in zip(self.L_orig, self.L_kept)):
            raise C.ContractError("need 0 <= L_kept <= L_orig per sequence")
        if self.H < 1:
            raise C.ContractError("H must be >= 1")

    @property
    def B(self) -> int:
        return len(self.L_orig)

    @property
    def N_orig(self) -> int:
        return int(sum(self.L_orig))

    @property
    def N_kept(self) -> int:
        return int(sum(self.L_kept))

    @property
    def S_tok(self) -> int:
        return 2 * self.num_kv_heads * self.head_dim * self.elem_bytes

    @property
    def scatter(self) -> float:
        return 1.0 if self.pattern == "scattered" else 0.0

    def at_H(self, h: int) -> "Workload":
        return replace(self, H=int(h))

    @classmethod
    def uniform(cls, B: int, L: int, r: float, pattern: str, H: int, **kw) -> "Workload":
        return cls(tuple([L] * B), tuple([int(round(r * L))] * B), pattern, H, **kw)

    @classmethod
    def from_manifest_entry(cls, entry: Mapping[str, object], H: int) -> "Workload":
        ev = entry["events"][0]
        return cls(
            L_orig=tuple(int(x) for x in entry["seq_orig_lens"]),
            L_kept=tuple(int(x) for x in ev["survivor_counts"]),
            pattern=str(entry["eviction_pattern"]),
            H=int(H),
            H_max=int(entry["max_steps"]),
            page_size=int(entry["page_size"]),
            num_kv_heads=int(entry["num_kv_heads"]),
            head_dim=int(entry["head_dim"]),
        )


def features(component: str, wl: Workload, t: Optional[int] = None) -> np.ndarray:
    names = FEATURES[component]
    vals = {"one": 1.0, "B": float(wl.B), "scatter": wl.scatter}
    if component == "init_compact":
        vals["copy_mib"] = 2.0 * wl.N_kept * wl.S_tok / MIB
        vals["kept_mtok"] = wl.N_kept / 1e6
    elif component == "init_masked":
        vals["mask_mib"] = wl.N_orig / MIB
    else:
        if t is None:
            raise ValueError("step components need t")
        base = wl.N_kept if component == "step_compact" else wl.N_orig
        vals["read_mib"] = (base + wl.B * t) * wl.S_tok / MIB
    return np.asarray([vals[n] for n in names], dtype=np.float64)


def cumulative_step_features(component: str, wl: Workload, H: int) -> np.ndarray:
    return np.sum([features(component, wl, t) for t in range(1, H + 1)], axis=0)


# ---------------------------------------------------------------------------
# Peak memory model (spec 4.1)
# ---------------------------------------------------------------------------

SCRATCH_FACTORS = {"index_select_out": 0.0, "sequential": 0.5, "coexist": 1.0}


@dataclass(frozen=True)
class MemoryParams:
    ws_gib: float = 0.0  # FlashInfer workspace if counted inside the budget
    qo_meta_gib: float = 0.0
    alloc_slack_gib: float = 0.0
    scratch_mode: str = "index_select_out"
    packed_mask: bool = False

    def __post_init__(self):
        if self.scratch_mode not in SCRATCH_FACTORS:
            raise C.ContractError(f"scratch_mode must be one of {tuple(SCRATCH_FACTORS)}")


def _page_round(L: int, P: int) -> int:
    return -(-L // P) * P


def predict_peak_mem_gib(arm: str, wl: Workload, mem: MemoryParams = MemoryParams()) -> float:
    P, S = wl.page_size, wl.S_tok
    fixed = mem.ws_gib + mem.qo_meta_gib + mem.alloc_slack_gib
    if arm == "masked":
        kv = sum(_page_round(L + wl.H, P) for L in wl.L_orig) * S
        slots = wl.N_orig + wl.B * wl.H
        mask = slots + (math.ceil(slots / 8) if mem.packed_mask else 0)
        return (kv + mask) / GIB + fixed
    if arm == "compact":
        old = sum(_page_round(L, P) for L in wl.L_orig) * S
        new = sum(_page_round(k + wl.H, P) for k in wl.L_kept) * S
        idx = 8 * wl.N_kept
        scratch = SCRATCH_FACTORS[mem.scratch_mode] * wl.N_kept * S
        return (old + new + idx + scratch) / GIB + fixed
    raise C.ContractError(f"unknown arm {arm!r}")


# ---------------------------------------------------------------------------
# Cost models
# ---------------------------------------------------------------------------

class CostModel(Protocol):
    t_ctrl_ms: float

    def init_ms(self, arm: str, wl: Workload) -> float: ...

    def step_ms(self, arm: str, wl: Workload, t: int) -> float: ...


def predict_init_maint_ms(arm: str, wl: Workload, model: CostModel) -> float:
    return float(model.init_ms(arm, wl))


def predict_steps_sum_ms(arm: str, H: int, wl: Workload, model: CostModel) -> float:
    return float(sum(model.step_ms(arm, wl, t) for t in range(1, H + 1)))


def predict_total_curve_ms(arm: str, H: int, wl: Workload, model: CostModel) -> float:
    return predict_init_maint_ms(arm, wl, model) + predict_steps_sum_ms(arm, H, wl, model) + model.t_ctrl_ms


@dataclass
class TabulatedCostModel:
    """Explicit costs: ``init[arm]`` ms and ``steps[arm]`` either a constant ms/step or a list
    indexed by t-1."""

    init: Mapping[str, float]
    steps: Mapping[str, object]
    t_ctrl_ms: float = 0.0

    def init_ms(self, arm: str, wl: Workload) -> float:
        return float(self.init[arm])

    def step_ms(self, arm: str, wl: Workload, t: int) -> float:
        s = self.steps[arm]
        if isinstance(s, (int, float)):
            return float(s)
        return float(s[t - 1])


@dataclass
class LinearCostModel:
    coef: Dict[str, np.ndarray]
    t_ctrl_ms: float = 0.0
    meta: Dict[str, object] = field(default_factory=dict)

    def component(self, kind: str, arm: str) -> str:
        return f"{kind}_{arm}"

    def init_ms(self, arm: str, wl: Workload) -> float:
        k = self.component("init", arm)
        return float(features(k, wl) @ self.coef[k])

    def step_ms(self, arm: str, wl: Workload, t: int) -> float:
        k = self.component("step", arm)
        return float(features(k, wl, t) @ self.coef[k])

    def bw_rescaled(self, bw_ratio: float) -> "LinearCostModel":
        """Comparator 4: scale DRAM-byte slopes by BW_source / BW_target, keep everything else."""
        coef = {}
        for k, w in self.coef.items():
            w = w.copy()
            for i, n in enumerate(FEATURES[k]):
                if n in BYTE_FEATURES:
                    w[i] *= bw_ratio
            coef[k] = w
        return LinearCostModel(coef, self.t_ctrl_ms, {**self.meta, "bw_ratio": bw_ratio})

    def to_json(self) -> Dict[str, object]:
        return {"kind": "linear", "features": {k: list(FEATURES[k]) for k in COMPONENTS},
                "coef": {k: [float(x) for x in v] for k, v in self.coef.items()},
                "t_ctrl_ms": self.t_ctrl_ms, "meta": self.meta}

    @classmethod
    def from_json(cls, doc: Mapping[str, object]) -> "LinearCostModel":
        if doc.get("kind") != "linear":
            raise C.ContractError("not a linear cost model document")
        for k in COMPONENTS:
            if list(doc["features"][k]) != list(FEATURES[k]):
                raise C.ContractError(f"feature set for {k} changed since the model was frozen")
        return cls({k: np.asarray(v, dtype=np.float64) for k, v in doc["coef"].items()},
                   float(doc.get("t_ctrl_ms", 0.0)), dict(doc.get("meta", {})))


@dataclass
class AdaptedCostModel:
    """f_target,k(x) = scale[k] * f_source,k(x) + shift[k]  (shift in ms, per step for step_*)."""

    source: CostModel
    scale: Dict[str, float]
    shift: Dict[str, float]
    t_ctrl_ms: float = 0.0
    report: Dict[str, object] = field(default_factory=dict)

    def init_ms(self, arm: str, wl: Workload) -> float:
        k = f"init_{arm}"
        return self.scale[k] * self.source.init_ms(arm, wl) + self.shift[k]

    def step_ms(self, arm: str, wl: Workload, t: int) -> float:
        k = f"step_{arm}"
        return self.scale[k] * self.source.step_ms(arm, wl, t) + self.shift[k]

    def to_json(self) -> Dict[str, object]:
        src = self.source.to_json() if hasattr(self.source, "to_json") else None
        return {"kind": "low_rank_adapted", "scale": self.scale, "shift": self.shift,
                "t_ctrl_ms": self.t_ctrl_ms, "report": self.report, "source": src}

    @classmethod
    def from_json(cls, doc: Mapping[str, object]) -> "AdaptedCostModel":
        return cls(LinearCostModel.from_json(doc["source"]), dict(doc["scale"]), dict(doc["shift"]),
                   float(doc.get("t_ctrl_ms", 0.0)), dict(doc.get("report", {})))


def load_model(path) -> CostModel:
    doc = json.loads(open(path).read())
    return AdaptedCostModel.from_json(doc) if doc.get("kind") == "low_rank_adapted" else LinearCostModel.from_json(doc)


# ---------------------------------------------------------------------------
# Decision (spec 4.3)
# ---------------------------------------------------------------------------

def _constant_step_delta(wl: Workload, model: CostModel, H_hi: int) -> Optional[float]:
    d = [model.step_ms("masked", wl, t) - model.step_ms("compact", wl, t) for t in range(1, H_hi + 1)]
    if max(d) - min(d) <= 1e-12 * max(1.0, abs(d[0])):
        return d[0]
    return None


def select_layout(wl: Workload, model: CostModel, M_budget_gib: float, noise_seg_ms: float,
                  noise_step_ms: Optional[float] = None, mem: MemoryParams = MemoryParams()) -> C.Decision:
    peak = {a: predict_peak_mem_gib(a, wl, mem) for a in ARMS}
    feasible = [a for a in ARMS if peak[a] <= M_budget_gib]
    if not feasible:
        return C.Decision("infeasible", (), None, None, min(peak.values()), "both_over_budget")
    if len(feasible) == 1:
        s = feasible[0]
        other = "masked" if s == "compact" else "compact"
        return C.Decision(s, (), None, predict_total_curve_ms(s, wl.H, wl, model), peak[s],
                          f"{other}_over_budget")

    H_hi = max(wl.H, wl.H_max)
    H_grid = [h for h in range(1, H_hi + 1)
              if all(predict_peak_mem_gib(a, wl.at_H(h), mem) <= M_budget_gib for a in ARMS)]
    # cumulative curves, computed incrementally
    delta: Dict[int, float] = {}
    tc = predict_init_maint_ms("compact", wl, model)
    tm = predict_init_maint_ms("masked", wl, model)
    grid = set(H_grid)
    for h in range(1, H_hi + 1):
        tc += model.step_ms("compact", wl, h)
        tm += model.step_ms("masked", wl, h)
        if h in grid:
            delta[h] = tm - tc
    brackets = tuple(C.find_cumulative_brackets(H_grid, delta, noise_seg_ms))

    H_star = None
    if noise_step_ms is not None:
        d_step = _constant_step_delta(wl, model, H_hi)
        if d_step is not None and abs(d_step) > noise_step_ms:
            dM0 = predict_init_maint_ms("compact", wl, model) - predict_init_maint_ms("masked", wl, model)
            if dM0 * d_step > 0:
                H_star = dM0 / d_step

    T_c = predict_total_curve_ms("compact", wl.H, wl, model)
    T_m = predict_total_curve_ms("masked", wl.H, wl, model)
    if abs(T_m - T_c) <= noise_seg_ms:
        s = "masked" if peak["masked"] <= peak["compact"] else "compact"
        return C.Decision(s, brackets, H_star, T_m if s == "masked" else T_c, min(peak.values()))
    if T_c < T_m:
        return C.Decision("compact", brackets, H_star, T_c, peak["compact"])
    return C.Decision("masked", brackets, H_star, T_m, peak["masked"])


# ---------------------------------------------------------------------------
# Fitting (spec 4.4)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Observation:
    """Aggregated measurement of one (trace, arm, H) cell."""

    wl: Workload
    arm: str
    init_ms: float  # measured initial maintenance (t_init_maint_total_ms)
    total_ms: float  # measured segment time (init + H steps), excluding T_ctrl
    trace_id: str = ""

    @property
    def steps_ms(self) -> float:
        return self.total_ms - self.init_ms


def nn_ridge(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3,
             unpenalized: Sequence[int] = (0,)) -> np.ndarray:
    """min ||Xw - y||^2 + ridge * ||D w||^2  s.t. w >= 0, columns RMS-normalised first."""
    from scipy.optimize import nnls

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    scale = np.sqrt((X ** 2).mean(axis=0))
    scale[scale == 0] = 1.0
    Xs = X / scale
    pen = np.eye(X.shape[1]) * math.sqrt(ridge * X.shape[0])
    for i in unpenalized:
        pen[i, i] = 0.0
    A = np.vstack([Xs, pen])
    b = np.concatenate([y, np.zeros(X.shape[1])])
    w, _ = nnls(A, b, maxiter=50 * X.shape[1])
    return w / scale


def fit_linear_model(obs: Sequence[Observation], ridge: float = 1e-3, t_ctrl_ms: float = 0.0,
                     meta: Optional[Dict[str, object]] = None) -> LinearCostModel:
    coef: Dict[str, np.ndarray] = {}
    fit_report: Dict[str, object] = {}
    for arm in ARMS:
        rows = [o for o in obs if o.arm == arm]
        if not rows:
            raise C.ContractError(f"no observations for arm {arm!r}")
        # init component: one row per unique trace (init does not depend on H)
        seen: Dict[str, Observation] = {}
        init_rows: Dict[str, List[float]] = {}
        for o in rows:
            key = o.trace_id or repr(o.wl.at_H(1))
            seen[key] = o
            init_rows.setdefault(key, []).append(o.init_ms)
        k = f"init_{arm}"
        X = np.stack([features(k, seen[key].wl) for key in seen])
        y = np.asarray([float(np.median(init_rows[key])) for key in seen])
        coef[k] = nn_ridge(X, y, ridge)
        fit_report[k] = _fit_stats(X @ coef[k], y)
        k = f"step_{arm}"
        X = np.stack([cumulative_step_features(k, o.wl, o.wl.H) for o in rows])
        y = np.asarray([o.steps_ms for o in rows])
        coef[k] = nn_ridge(X, y, ridge)
        fit_report[k] = _fit_stats(X @ coef[k], y)
    return LinearCostModel(coef, t_ctrl_ms, {**(meta or {}), "ridge": ridge, "fit": fit_report,
                                             "n_obs": len(obs)})


def _fit_stats(pred: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    rel = np.abs(pred - y) / np.maximum(np.abs(y), 1e-9)
    ss_res = float(((pred - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return {"n": int(y.size), "median_rel_err": float(np.median(rel)), "max_rel_err": float(rel.max()),
            "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")}


def adapt_low_rank(source: CostModel, cal_obs: Sequence[Observation], min_scale: float = 1e-6,
                   t_ctrl_ms: Optional[float] = None) -> AdaptedCostModel:
    """Fit (scale_k > 0, shift_k) per component on target calibration cells (spec 4.4).

    Raises ``ContractError`` if any component's design ``[f_src, 1]`` (init) or
    ``[sum_t f_src, H]`` (step) is rank-deficient.  Condition numbers are reported.
    Exception (F12): if the source component is itself feature-independent (every
    non-intercept coefficient is 0, e.g. host-bound ``init_masked`` on the 4090),
    scale and shift are aliased by construction, so scale is pinned to 1 and only
    the shift is fitted; the report records ``"fallback": "shift_only"``.
    """
    from scipy.optimize import lsq_linear

    scale: Dict[str, float] = {}
    shift: Dict[str, float] = {}
    report: Dict[str, object] = {}
    for arm in ARMS:
        rows = [o for o in cal_obs if o.arm == arm]
        uniq: Dict[str, List[Observation]] = {}
        for o in rows:
            uniq.setdefault(o.trace_id or repr(o.wl.at_H(1)), []).append(o)
        A = np.asarray([[source.init_ms(arm, v[0].wl), 1.0] for v in uniq.values()])
        y = np.asarray([float(np.median([o.init_ms for o in v])) for v in uniq.values()])
        scale[f"init_{arm}"], shift[f"init_{arm}"], report[f"init_{arm}"] = _two_param_fit(
            A, y, min_scale, lsq_linear, f"init_{arm}", _source_is_constant(source, f"init_{arm}"))
        A = np.asarray([[predict_steps_sum_ms(arm, o.wl.H, o.wl, source), float(o.wl.H)] for o in rows])
        y = np.asarray([o.steps_ms for o in rows])
        scale[f"step_{arm}"], shift[f"step_{arm}"], report[f"step_{arm}"] = _two_param_fit(
            A, y, min_scale, lsq_linear, f"step_{arm}", _source_is_constant(source, f"step_{arm}"))
    return AdaptedCostModel(source, scale, shift,
                            source.t_ctrl_ms if t_ctrl_ms is None else t_ctrl_ms, report)


def _source_is_constant(source, k: str) -> bool:
    coef = getattr(source, "coef", None)
    return coef is not None and k in coef and not np.any(np.asarray(coef[k])[1:])


def _two_param_fit(A, y, min_scale, lsq_linear, name, source_constant=False):
    if A.shape[0] < 2:
        raise C.ContractError(f"{name}: need >= 2 calibration rows, got {A.shape[0]}")
    rank = int(np.linalg.matrix_rank(A))
    cond = float(np.linalg.cond(A))
    if source_constant:
        # [f_src, 1] (init) / [c*H, H] (step) are collinear by construction: pin s=1, fit delta only.
        d = float(np.linalg.lstsq(A[:, 1:], y - A[:, 0], rcond=None)[0][0])
        return 1.0, d, {"rank": rank, "cond": cond, "n_rows": int(A.shape[0]), "dof_resid": int(A.shape[0] - 1),
                        "fallback": "shift_only", "scale": 1.0, "shift": d, **_fit_stats(A[:, 0] + d * A[:, 1], y)}
    if rank < 2:
        raise C.ContractError(f"{name}: calibration design is rank {rank} < 2 (cond={cond:.3g}); "
                              "low-rank adaptation is not identifiable")
    res = lsq_linear(A, y, bounds=([min_scale, -np.inf], [np.inf, np.inf]))
    s, d = float(res.x[0]), float(res.x[1])
    return s, d, {"rank": rank, "cond": cond, "n_rows": int(A.shape[0]), "dof_resid": int(A.shape[0] - 2),
                  "scale": s, "shift": d, **_fit_stats(A @ res.x, y)}


def decision_to_dict(dec: C.Decision) -> Dict[str, object]:
    d = asdict(dec)
    d["brackets"] = [asdict(b) for b in dec.brackets]
    return d
