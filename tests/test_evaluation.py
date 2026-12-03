"""evaluation: bootstrap CIs, 4-outcome classification, fit/adapt/evaluate CLI on synthetic CSVs."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
import evaluation as E  # noqa: E402
from cost_controller import AdaptedCostModel, LinearCostModel, Workload  # noqa: E402


def test_bootstrap_ci_covers_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(1.0, 0.1, 30)
    lo, hi = E.bootstrap_ci(x, n_boot=4000, seed=1)
    assert lo < x.mean() < hi and hi - lo < 0.15
    with pytest.raises(C.ContractError):
        E.bootstrap_ci(np.asarray([1.0]))


def _rows_for(trace_id, sha, deltas_by_H, base=10.0, n_pairs=12, sd=0.01, seed=0, split="dev"):
    rng = np.random.default_rng(seed)
    rows = []
    for H, delta in deltas_by_H.items():
        for p in range(n_pairs):
            c = base + H * 0.1 + rng.normal(0, sd)
            jitter = sd if p % 2 else -sd  # paired noise with exactly zero mean
            for arm, t in (("compact", c), ("masked", c + delta + jitter)):
                rows.append({"trace_id": trace_id, "trace_sha256": sha, "split": split, "arm": arm, "H": H,
                             "pair_idx": p, "feasible": True, "has_nan_inf": False,
                             "t_segment_host_wall_ms": t, "t_init_maint_total_ms": 0.1})
    return rows


@pytest.mark.parametrize("deltas, outcome", [
    ({1: -0.5, 2: -0.2, 4: 0.3, 8: 0.9}, "resolved_crossover"),
    ({1: 0.5, 2: 0.6, 4: 0.7}, "sampled_range_advantage"),
    ({1: 0.0, 2: 0.0, 4: 0.0}, "insufficient_evidence"),
    ({1: 0.0, 2: 0.0, 4: 0.5}, "partially_resolved"),
])
def test_crossover_outcomes(deltas, outcome):
    rows = _rows_for("t", "s", deltas)
    rep = E.crossover_report(rows, n_boot=2000)
    assert rep[0]["outcome"] == outcome
    if outcome == "resolved_crossover":
        assert rep[0]["point_brackets"] == [(2, 4, "masked_to_compact")]


# ---------------------------------------------------------------- end to end
def _manifest(tmp_path):
    entries = []
    configs = [("dev", 8192, 1, 0.25, "clustered"), ("dev", 65536, 4, 0.5, "scattered"),
               ("dev", 32768, 4, 0.25, "clustered"), ("dev", 8192, 4, 0.5, "scattered"),
               ("dev", 32768, 1, 0.5, "clustered"), ("dev", 65536, 1, 0.25, "scattered"),
               ("cal", 8192, 1, 0.25, "clustered"), ("cal", 65536, 4, 0.5, "clustered"),
               ("cal", 32768, 4, 0.25, "scattered"), ("cal", 32768, 1, 0.5, "scattered"),
               ("held_out", 8192, 1, 0.5, "scattered"), ("held_out", 32768, 4, 0.5, "clustered"),
               ("held_out", 65536, 1, 0.25, "clustered"), ("held_out", 8192, 4, 0.25, "scattered")]
    for i, (split, L, B, r, p) in enumerate(configs):
        tid = f"{split}_{i}"
        entries.append({
            "schema_version": "1.2", "trace_id": tid, "family_id": f"fam_{tid}", "split": split,
            "rng_seed": i, "dtype": "bfloat16", "kv_layout": "NHD_tuple", "page_size": 16,
            "num_qo_heads": 32, "num_kv_heads": 8, "head_dim": 128, "batch_size": B,
            "horizon_grid_H": [1, 2, 4, 8, 16, 32, 64], "observation_order": "append_before_query",
            "eviction_pattern": p, "retention_target": r, "max_steps": 64, "trace_sha256": f"{i:064x}",
            "trace_source": "synthetic", "path": f"{tid}.npz", "seq_orig_lens": [L] * B,
            "events": [{"event_step": 0, "coordinate_system": "immutable_token_id",
                        "survivor_counts": [int(round(r * L))] * B}],
        })
    doc = {"schema_version": "1.2", "manifest_version": "v1", "entries": entries}
    path = tmp_path / "manifest_v1.json"
    path.write_text(json.dumps(doc))
    return path, doc


SRC = LinearCostModel({
    "init_compact": np.asarray([0.05, 0.004, 0.3, 0.02, 0.01]),
    "init_masked": np.asarray([0.03, 0.02, 0.005]),
    "step_compact": np.asarray([0.30, 0.0011, 0.002]),
    "step_masked": np.asarray([0.35, 0.0013, 0.04, 0.003]),
})
TGT = AdaptedCostModel(SRC, {"init_compact": 1.5, "init_masked": 1.2, "step_compact": 1.7, "step_masked": 1.3},
                       {"init_compact": 0.05, "init_masked": 0.0, "step_compact": 0.02, "step_masked": 0.01})


def _ident(name):
    return {"env_id": f"env_{name}", "resource_id": f"res_{name}"}


def _write_results(tmp_path, doc, model, name, noise=0.002, pairs=3):
    rng = np.random.default_rng(len(name))
    rows, mem = [], []
    for e in doc["entries"]:
        for H in e["horizon_grid_H"]:
            wl = Workload.from_manifest_entry(e, H)
            for p in range(pairs):
                for arm in ("compact", "masked"):
                    init = model.init_ms(arm, wl)
                    tot = init + sum(model.step_ms(arm, wl, t) for t in range(1, H + 1))
                    f = 1 + noise * rng.standard_normal()
                    rows.append({**_ident(name), "run_id": f"{name}_run0", "trace_id": e["trace_id"],
                             "trace_sha256": e["trace_sha256"], "split": e["split"],
                             "arm": arm, "H": H, "pair_idx": p, "feasible": True, "has_nan_inf": False,
                             "t_init_maint_total_ms": init * f, "t_segment_host_wall_ms": tot * f})
            for arm in ("compact", "masked"):
                from cost_controller import predict_peak_mem_gib
                mem.append({**_ident(name), "trace_id": e["trace_id"], "trace_sha256": e["trace_sha256"],
                            "arm": arm, "H": H, "baseline_alloc_gib": 0.01,
                            "peak_alloc_gib": 0.01 + predict_peak_mem_gib(arm, wl), "device_oom_bool": False})
    rp, mp = tmp_path / f"{name}.csv", tmp_path / f"{name}_mem.csv"
    E.write_rows(rp, rows)
    E.write_rows(mp, mem)
    return rp, mp


def test_fit_adapt_evaluate_cli(tmp_path):
    mpath, doc = _manifest(tmp_path)
    r4090, _ = _write_results(tmp_path, doc, SRC, "r4090")
    r3090, mem3090 = _write_results(tmp_path, doc, TGT, "r3090")

    assert E.main(["fit", "--results", str(r4090), "--manifest", str(mpath), "--ridge", "1e-9",
                   "--out", str(tmp_path / "m4090.json")]) == 0
    fit = json.loads((tmp_path / "m4090.json").read_text())
    assert all(v["median_rel_err"] < 0.01 for v in fit["meta"]["fit"].values())

    assert E.main(["adapt", "--source", str(tmp_path / "m4090.json"), "--results", str(r3090),
                   "--manifest", str(mpath), "--out", str(tmp_path / "m3090.json")]) == 0
    ad = json.loads((tmp_path / "m3090.json").read_text())
    assert ad["scale"]["step_compact"] == pytest.approx(1.7, rel=0.05)
    assert all(rep["rank"] == 2 for rep in ad["report"].values())

    budget = 0.30  # 64k/B1/r25: masked 0.25 GiB fits, compact 0.31 GiB does not
    out = tmp_path / "eval"
    assert E.main(["evaluate", "--results", str(r3090), "--memory", str(mem3090), "--manifest", str(mpath),
                   "--source", str(tmp_path / "m4090.json"), "--adapted", str(tmp_path / "m3090.json"),
                   "--budget-gib", str(budget), "--c-cal-s", "300", "--bw-ratio", "1.1",
                   "--out-dir", str(out)]) == 0
    summary = {r["policy"]: r for r in csv.DictReader(open(out / "regret_summary.csv"))}
    assert set(summary) == {"low_rank_adapted", "always_compact", "always_masked", "unchanged_source", "bw_rescaled"}
    assert float(summary["low_rank_adapted"]["median_regret"]) < 0.02
    assert float(summary["low_rank_adapted"]["feasibility_violation_rate"]) == 0.0
    assert float(summary["always_compact"]["feasibility_violation_rate"]) > 0.0
    amort = list(csv.DictReader(open(out / "amortization.csv")))
    assert {a["baseline"] for a in amort} >= {"always_masked", "unchanged_source"}

    assert E.main(["crossover", "--results", str(r4090), "--manifest", str(mpath), "--n-boot", "500",
                   "--out", str(tmp_path / "x.csv")]) == 0


def test_rows_with_unknown_sha_are_rejected(tmp_path):
    mpath, doc = _manifest(tmp_path)
    rows = [{"trace_id": "dev_0", "trace_sha256": "f" * 64, "split": "dev", "H": 1}]
    with pytest.raises(C.ContractError):
        E.observations(rows, doc, ["dev"])


def test_amortization_formula():
    dec = []
    for tid in ("a", "b"):
        dec.append({"policy": "p", "trace_id": tid, "H": 1, "T_choice_ms": 100.0, "feasibility_violation": False})
        dec.append({"policy": "b", "trace_id": tid, "H": 1, "T_choice_ms": 150.0, "feasibility_violation": False})
    a = E.amortization(dec, "p", "b", {"p": 10.0, "b": 0.0})
    assert a["mean_saved_s"] == pytest.approx(0.05) and a["N_amort"] == pytest.approx(200.0)
    a = E.amortization(dec, "b", "p", {"p": 10.0, "b": 0.0})
    assert a["N_amort"] == float("inf")


# ------------------------------------------------- memory-evidence join (spec 2.5 N:1 on full key)
def _lat(tid="t0", sha="a" * 64, arm="compact", H=1, env="env", res="res", **kw):
    return {"env_id": env, "resource_id": res, "trace_id": tid, "trace_sha256": sha, "arm": arm, "H": H,
            "pair_idx": 0, "feasible": True, "has_nan_inf": False, **kw}


def _mem(tid="t0", sha="a" * 64, arm="compact", H=1, env="env", res="res", peak=0.1, oom=False):
    return {"env_id": env, "resource_id": res, "trace_id": tid, "trace_sha256": sha, "arm": arm, "H": H,
            "baseline_alloc_gib": 0.0, "peak_alloc_gib": peak, "device_oom_bool": oom}


def test_feasibility_joins_on_full_key_and_is_conservative():
    lat = [_lat(arm=a) for a in ("compact", "masked")]
    mem = [_mem(arm="compact", peak=0.1), _mem(arm="compact", peak=0.5), _mem(arm="masked", peak=0.1)]
    assert E.measured_feasibility(lat, mem, budget_gib=0.3) == {("t0", "compact", 1): False,
                                                               ("t0", "masked", 1): True}


_MEM_KW = {"env_id": "env", "resource_id": "res", "trace_sha256": "sha"}


@pytest.mark.parametrize("field, value", [("env_id", "other_env"), ("resource_id", "other_res"),
                                          ("trace_sha256", "b" * 64)])
def test_feasibility_rejects_wrong_identity_memory(field, value):
    with pytest.raises(C.ContractError, match="missing isolated memory"):
        E.measured_feasibility([_lat()], [_mem(**{_MEM_KW[field]: value})], 0.3)


def test_feasibility_rejects_missing_evidence_and_missing_columns():
    with pytest.raises(C.ContractError, match="missing isolated memory"):
        E.measured_feasibility([_lat()], [], 0.3)
    bad = _mem()
    del bad["env_id"]
    with pytest.raises(C.ContractError, match="join column"):
        E.measured_feasibility([_lat()], [bad], 0.3)
    with pytest.raises(C.ContractError, match="mix identities"):
        E.measured_feasibility([_lat(), _lat(env="env2")], [_mem(), _mem(env="env2")], 0.3)


def test_evaluate_policies_rejects_cells_without_feasibility():
    doc = {"entries": [{"trace_id": "t0", "split": "held_out"}]}
    cells = {("t0", a, 1): E.Cell(1.0, 0.1, 1) for a in ("compact", "masked")}
    with pytest.raises(C.ContractError, match="no measured feasibility"):
        E.evaluate_policies([E.fixed_policy("compact")], cells, doc, {}, "held_out")


def test_evaluate_cli_rejects_wrong_identity_memory(tmp_path):
    mpath, doc = _manifest(tmp_path)
    r, _ = _write_results(tmp_path, doc, TGT, "r3090")
    _, mem_other = _write_results(tmp_path, doc, TGT, "r5070")  # same traces, other env/resource
    (tmp_path / "m.json").write_text("{}")
    with pytest.raises(C.ContractError, match="missing isolated memory"):
        E.main(["evaluate", "--results", str(r), "--memory", str(mem_other), "--manifest", str(mpath),
                "--source", str(tmp_path / "m.json"), "--adapted", str(tmp_path / "m.json"),
                "--budget-gib", "0.3", "--c-cal-s", "1", "--out-dir", str(tmp_path / "e")])


# ------------------------------------------------------------- paired differences across runs
def test_paired_differences_keep_repeated_runs_apart():
    rows = []
    for run, delta in (("run_a", 4.0), ("run_b", 6.0)):
        rows += [_lat(arm="compact", run_id=run, t_segment_host_wall_ms=10.0),
                 _lat(arm="masked", run_id=run, t_segment_host_wall_ms=10.0 + delta)]
    assert sorted(E.paired_differences(rows, "t0", 1).tolist()) == [4.0, 6.0]


def test_paired_differences_reject_duplicates():
    rows = [_lat(arm="compact", run_id="r", t_segment_host_wall_ms=1.0),
            _lat(arm="compact", run_id="r", t_segment_host_wall_ms=2.0),
            _lat(arm="masked", run_id="r", t_segment_host_wall_ms=3.0)]
    with pytest.raises(C.ContractError, match="duplicate latency row"):
        E.paired_differences(rows, "t0", 1)


def test_usable_keeps_analytically_infeasible_rows():
    # bench_runner times every arm; `feasible` is only its analytic estimate, measured memory decides.
    rows = [{"feasible": False, "has_nan_inf": False}, {"feasible": True, "has_nan_inf": True}]
    assert E.usable(rows) == [rows[0]]
