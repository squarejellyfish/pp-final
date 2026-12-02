"""cost_controller: the 3 mandatory regression tests (spec 4.3) plus memory, fitting, adaptation."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
from cost_controller import (FEATURES, LinearCostModel, MemoryParams, Observation,  # noqa: E402
                             TabulatedCostModel, Workload, AdaptedCostModel, adapt_low_rank,
                             cumulative_step_features, features, fit_linear_model, load_model,
                             predict_peak_mem_gib, predict_total_curve_ms, select_layout)

MEM_STD = MemoryParams(ws_gib=0.175)  # spec test 1: M_ws+slack = 0.175 GiB


def _bracket_tuples(dec):
    return [(b.h_lo, b.h_hi, b.direction) for b in dec.brackets]


# --------------------------------------------------------------------- test 1
def _standard():
    wl = Workload.uniform(B=4, L=32768, r=0.25, pattern="scattered", H=1, H_max=16)
    model = TabulatedCostModel(init={"compact": 0.68, "masked": 0.12},
                               steps={"compact": 0.22, "masked": 0.58}, t_ctrl_ms=0.02)
    return wl, model


def test_regression_1_standard_crossover():
    wl, model = _standard()
    old = 4 * 32768 * 4096 / 2 ** 30
    assert old == 0.5
    assert predict_peak_mem_gib("compact", wl.at_H(1), MemoryParams()) == pytest.approx(0.125 + 0.5, abs=1e-3)

    d1 = select_layout(wl.at_H(1), model, 2.0, noise_seg_ms=0.03, noise_step_ms=0.0, mem=MEM_STD)
    assert d1.path == "masked" and d1.T_pred_ms == pytest.approx(0.72)
    assert predict_total_curve_ms("compact", 1, wl, model) == pytest.approx(0.92)
    assert d1.H_star_const == pytest.approx(0.56 / 0.36) and round(d1.H_star_const, 4) == 1.5556
    assert _bracket_tuples(d1) == [(1, 2, "masked_to_compact")]

    for h in (2, 4, 16):
        assert select_layout(wl.at_H(h), model, 2.0, 0.03, mem=MEM_STD).path == "compact"
    d16 = select_layout(wl.at_H(16), model, 2.0, 0.03, mem=MEM_STD)
    assert d16.T_pred_ms == pytest.approx(4.22)
    assert predict_total_curve_ms("masked", 16, wl, model) == pytest.approx(9.42)

    # tight budget: compact peak 0.800 > 0.72 -> masked forced even at H=16
    assert predict_peak_mem_gib("compact", wl.at_H(16), MEM_STD) == pytest.approx(0.800, abs=1e-3)
    assert predict_peak_mem_gib("masked", wl.at_H(16), MEM_STD) <= 0.72
    dt = select_layout(wl.at_H(16), model, 0.72, 0.03, mem=MEM_STD)
    assert dt.path == "masked" and dt.budget_rejection_type == "compact_over_budget"
    assert select_layout(wl.at_H(16), model, 0.5, 0.03, mem=MEM_STD).path == "infeasible"


# --------------------------------------------------------------------- test 2
def test_regression_2_reverse_crossover():
    wl = Workload.uniform(B=1, L=4096, r=0.5, pattern="clustered", H=1, H_max=8)
    model = TabulatedCostModel(init={"compact": 1.0, "masked": 3.0},
                               steps={"compact": 1.0, "masked": 0.5})  # dM0=-2, d_step=-0.5
    assert predict_peak_mem_gib("masked", wl) < predict_peak_mem_gib("compact", wl)
    expect = {1: "compact", 2: "compact", 3: "compact", 4: "masked", 5: "masked", 6: "masked", 8: "masked"}
    for h, path in expect.items():
        d = select_layout(wl.at_H(h), model, 10.0, noise_seg_ms=1e-6, noise_step_ms=0.0)
        assert d.path == path, h
        assert d.H_star_const == pytest.approx(4.0)
        assert _bracket_tuples(d) == [(3, 5, "compact_to_masked")]
    # H=4 is an exact tie -> lower predicted peak memory (masked)
    assert predict_total_curve_ms("compact", 4, wl, model) == predict_total_curve_ms("masked", 4, wl, model)


# --------------------------------------------------------------------- test 3
def test_regression_3_multi_crossing():
    wl = Workload.uniform(B=1, L=2048, r=0.5, pattern="scattered", H=1, H_max=3)
    step_c = [10.0, 20.0, 10.0]
    step_m = [16.0, 10.0, 20.0]  # masked - compact = [+6, -10, +10]
    model = TabulatedCostModel(init={"compact": 3.0, "masked": 0.0}, steps={"compact": step_c, "masked": step_m})
    cum = [predict_total_curve_ms("masked", h, wl, model) - predict_total_curve_ms("compact", h, wl, model)
           for h in (1, 2, 3)]
    assert cum == pytest.approx([3.0, -7.0, 3.0])
    expect = {1: "compact", 2: "masked", 3: "compact"}
    for h, path in expect.items():
        d = select_layout(wl.at_H(h), model, 10.0, noise_seg_ms=1e-6, noise_step_ms=0.0)
        assert d.path == path
        assert _bracket_tuples(d) == [(1, 2, "compact_to_masked"), (2, 3, "masked_to_compact")]
        assert d.H_star_const is None  # variable step costs -> no scalar approximation


# ------------------------------------------------------------- memory model
def test_peak_memory_components():
    wl = Workload((17, 33), (5, 16), "scattered", H=3)
    S = 4096
    masked = ((32 + 48) * S + (50 + 6)) / 2 ** 30
    assert predict_peak_mem_gib("masked", wl) == pytest.approx(masked)
    packed = predict_peak_mem_gib("masked", wl, MemoryParams(packed_mask=True))
    assert packed == pytest.approx(masked + 7 / 2 ** 30)
    compact = ((32 + 48) * S + (16 + 32) * S + 8 * 21) / 2 ** 30
    assert predict_peak_mem_gib("compact", wl) == pytest.approx(compact)
    co = predict_peak_mem_gib("compact", wl, MemoryParams(scratch_mode="coexist"))
    assert co == pytest.approx(compact + 21 * S / 2 ** 30)
    with pytest.raises(C.ContractError):
        MemoryParams(scratch_mode="magic")


def test_qwen_budget_example():
    """Spec 1.4: B=1, L=32k, r=0.5 under 0.194 GiB/layer.  Masked (0.125) is feasible; compact is
    infeasible only when gather scratch is live (Impl-A measured 0.190 GiB for the zero-scratch
    index_select(out=) path, 0.221 sequential, 0.252 coexist)."""
    budget = C.qwen3_8b_per_layer_kv_budget_gib(24.0)
    wl = Workload.uniform(1, 32768, 0.5, "scattered", H=64)
    assert predict_peak_mem_gib("masked", wl) == pytest.approx(0.125, abs=1e-3)
    assert predict_peak_mem_gib("compact", wl) == pytest.approx(0.188, abs=2e-3) and \
        predict_peak_mem_gib("compact", wl) < budget
    for mode, expect in (("sequential", 0.219), ("coexist", 0.250)):
        peak = predict_peak_mem_gib("compact", wl, MemoryParams(scratch_mode=mode))
        assert peak == pytest.approx(expect, abs=2e-3) and peak > budget


# ----------------------------------------------------------- fit and adapt
TRUE = {
    "init_compact": np.asarray([0.05, 0.004, 0.3, 0.02, 0.01]),
    "init_masked": np.asarray([0.03, 0.02, 0.005]),
    "step_compact": np.asarray([0.30, 0.0011, 0.002]),
    "step_masked": np.asarray([0.35, 0.0013, 0.04, 0.003]),
}


def _grid_workloads():
    out = []
    for L in (8192, 32768, 65536):
        for B in (1, 4):
            for r in (0.25, 0.5):
                for p in ("clustered", "scattered"):
                    out.append(Workload.uniform(B, L, r, p, H=1))
    return out


def _simulate(model, wls, Hs=(1, 2, 4, 8, 16, 32, 64), noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    obs = []
    for i, wl in enumerate(wls):
        for arm in ("compact", "masked"):
            for H in Hs:
                w = wl.at_H(H)
                init = model.init_ms(arm, w)
                tot = init + sum(model.step_ms(arm, w, t) for t in range(1, H + 1))
                f = 1 + noise * rng.standard_normal()
                obs.append(Observation(w, arm, init * f, tot * f, trace_id=f"t{i}"))
    return obs


def test_fit_recovers_known_linear_model():
    truth = LinearCostModel({k: v.copy() for k, v in TRUE.items()})
    obs = _simulate(truth, _grid_workloads())
    fit = fit_linear_model(obs, ridge=1e-9)
    for k in TRUE:
        assert fit.meta["fit"][k]["max_rel_err"] < 1e-3, (k, fit.meta["fit"][k])
        assert np.all(fit.coef[k] >= 0)
    wl = Workload.uniform(4, 16384, 0.4, "scattered", H=20)
    for arm in ("compact", "masked"):
        assert predict_total_curve_ms(arm, 20, wl, fit) == pytest.approx(
            predict_total_curve_ms(arm, 20, wl, truth), rel=1e-3)


def test_model_json_round_trip(tmp_path):
    m = LinearCostModel({k: v.copy() for k, v in TRUE.items()}, t_ctrl_ms=0.02)
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m.to_json()))
    m2 = load_model(p)
    wl = Workload.uniform(1, 8192, 0.25, "clustered", H=8)
    assert predict_total_curve_ms("masked", 8, wl, m2) == predict_total_curve_ms("masked", 8, wl, m)
    bad = m.to_json()
    bad["features"]["init_masked"] = ["one"]
    with pytest.raises(C.ContractError):
        LinearCostModel.from_json(bad)


def test_low_rank_adaptation_recovers_scale_and_shift(tmp_path):
    source = LinearCostModel({k: v.copy() for k, v in TRUE.items()})
    s_true = {"init_compact": 1.4, "init_masked": 1.2, "step_compact": 1.6, "step_masked": 1.5}
    d_true = {"init_compact": 0.05, "init_masked": -0.01, "step_compact": 0.02, "step_masked": 0.03}
    target = AdaptedCostModel(source, s_true, d_true)
    cal = [Workload.uniform(1, 8192, 0.25, "clustered", 1), Workload.uniform(4, 65536, 0.5, "clustered", 1),
           Workload.uniform(4, 32768, 0.25, "scattered", 1), Workload.uniform(1, 32768, 0.5, "scattered", 1)]
    adapted = adapt_low_rank(source, _simulate(target, cal))
    for k in s_true:
        assert adapted.scale[k] == pytest.approx(s_true[k], rel=1e-6)
        assert adapted.shift[k] == pytest.approx(d_true[k], abs=1e-6)
        assert adapted.report[k]["rank"] == 2 and np.isfinite(adapted.report[k]["cond"])
    p = tmp_path / "a.json"
    p.write_text(json.dumps(adapted.to_json(), default=float))
    again = load_model(p)
    wl = Workload.uniform(4, 8192, 0.5, "scattered", H=16)
    assert predict_total_curve_ms("compact", 16, wl, again) == pytest.approx(
        predict_total_curve_ms("compact", 16, wl, target))


def test_low_rank_rank_check_rejects_degenerate_calibration():
    source = LinearCostModel({k: v.copy() for k, v in TRUE.items()})
    same = [Workload.uniform(1, 8192, 0.25, "clustered", 1)] * 4
    obs = _simulate(source, same, Hs=(1, 2, 4))
    obs = [Observation(o.wl, o.arm, o.init_ms, o.total_ms, trace_id=f"c{i % 4}") for i, o in enumerate(obs)]
    with pytest.raises(C.ContractError, match="rank"):
        adapt_low_rank(source, obs)


def test_low_rank_shift_only_fallback_for_constant_source_component():
    coef = {k: v.copy() for k, v in TRUE.items()}
    coef["init_masked"] = np.array([1.0, 0.0, 0.0])          # host-bound source: no feature dependence
    source = LinearCostModel(coef)
    target = AdaptedCostModel(source, {k: 1.0 for k in coef}, {k: 0.0 for k in coef} | {"init_masked": -0.3})
    cal = [Workload.uniform(1, 8192, 0.25, "clustered", 1), Workload.uniform(4, 65536, 0.5, "clustered", 1),
           Workload.uniform(4, 32768, 0.25, "scattered", 1), Workload.uniform(1, 32768, 0.5, "scattered", 1)]
    adapted = adapt_low_rank(source, _simulate(target, cal))
    assert adapted.report["init_masked"]["fallback"] == "shift_only"
    assert adapted.scale["init_masked"] == 1.0
    assert adapted.shift["init_masked"] == pytest.approx(-0.3, abs=1e-9)
    assert "fallback" not in adapted.report["init_compact"]


def test_feature_vectors_match_declared_names():
    wl = Workload.uniform(2, 1024, 0.5, "scattered", H=4)
    for k, names in FEATURES.items():
        f = features(k, wl, 1 if k.startswith("step") else None)
        assert f.shape == (len(names),) and f[0] == 1.0
    cs = cumulative_step_features("step_compact", wl, 4)
    assert cs[0] == 4.0
    assert cs[1] == pytest.approx(sum((1024 + 2 * t) * 4096 for t in range(1, 5)) / 2 ** 20)
