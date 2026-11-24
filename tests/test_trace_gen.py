"""CPU tests for the deterministic trace generator and manifest plan."""

import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
import trace_gen as G  # noqa: E402
from cpu_oracle import run_oracle  # noqa: E402
from trace_io import load_manifest, verify_manifest_files  # noqa: E402


def _small(pattern="scattered", **kw):
    return G.TraceConfig(L=300, B=2, r=0.25, pattern=pattern, max_steps=8, **kw)


def test_deterministic_and_seed_sensitive():
    a = G.make_synthetic_trace(_small())
    b = G.make_synthetic_trace(_small())
    assert a.content_sha256() == b.content_sha256()
    c = G.make_synthetic_trace(_small(seed=1))
    assert a.content_sha256() != c.content_sha256()
    d = G.make_synthetic_trace(_small(split="held_out"))  # different family -> different payload
    assert a.content_sha256() != d.content_sha256()


@pytest.mark.parametrize("pattern", ["scattered", "clustered"])
def test_survivor_counts_and_structure(pattern):
    rng = np.random.default_rng(0)
    for L, r in [(8192, 0.25), (8192, 0.5), (1000, 0.37), (17, 1.0), (17, 0.0)]:
        n = int(round(r * L))
        s = G.select_survivors(rng, L, n, pattern, cluster_len=256)
        assert s.size == n and np.all(np.diff(s) > 0) and (n == 0 or (s[0] >= 0 and s[-1] < L))
    s = G.select_survivors(rng, 8192, 2048, "clustered", cluster_len=256)
    runs = 1 + int(np.sum(np.diff(s) > 1))
    assert runs <= 8  # 2048 / 256 blocks, merged when adjacent
    s = G.select_survivors(rng, 8192, 2048, "scattered")
    assert 1 + int(np.sum(np.diff(s) > 1)) > 500


def test_synthetic_trace_layout():
    tr = G.make_synthetic_trace(_small("clustered"))
    assert tr.B == 2 and tr.max_steps == 8 and tr.events[0].after_step == 0
    assert tr.events[0].counts() == [75, 75]
    assert tr.k_init.dtype == np.float16
    assert tr.q_logical_pos[0].tolist() == [300, 300]  # append_before_query: query = new token
    assert sorted(tr.init_page_ids.tolist()) == list(range(2 * 19))
    res = run_oracle(tr)
    assert np.isfinite(res.o_ref).all()
    assert res.visible_counts[-1].tolist() == [83, 83]


def test_default_plan_splits_and_balance():
    plan = G.default_plan()
    cnt = Counter(c.split for c in plan)
    assert cnt == {"dev": 16, "held_out": 8, "cal": 4}
    assert len({c.trace_id for c in plan}) == len(plan)
    held = [(c.L, c.B, c.r, c.pattern) for c in plan if c.split == "held_out"]
    assert not set(held) & set(G.CAL_CONFIGS)
    assert G._balanced(held)
    cal = [(c.L, c.B, c.r, c.pattern) for c in plan if c.split == "cal"]
    assert cal == list(G.CAL_CONFIGS)
    assert all(c.max_steps == 64 for c in plan)
    assert G.default_plan() == plan  # deterministic


def test_build_small_manifest(tmp_path):
    plan = [G.TraceConfig(L=256, B=b, r=0.5, pattern=p, split=s, max_steps=64)
            for (b, p, s) in [(1, "scattered", "dev"), (2, "clustered", "held_out"), (1, "clustered", "cal")]]
    m = G.build_manifest(tmp_path, plan, oracle="small", verbose=False)
    doc = load_manifest(m)
    assert [e["split"] for e in doc["entries"]] == ["dev", "held_out", "cal"]
    assert all(e["has_oracle"] for e in doc["entries"])
    assert doc["entries"][1]["seq_orig_lens"] == [256, 256]
    assert doc["entries"][1]["events"][0]["survivor_counts"] == [128, 128]
    assert doc["entries"][0]["horizon_grid_H"] == [1, 2, 4, 8, 16, 32, 64]
    assert verify_manifest_files(m, check_oracle=True) == [c.trace_id for c in plan]


def test_trace_from_capture_and_snapkv():
    rng = np.random.default_rng(0)
    T, hq, hkv, d, S = 200, 32, 8, 128, 8
    caps = [{"q": rng.standard_normal((T, hq, d)), "k": rng.standard_normal((T, hkv, d)),
             "v": rng.standard_normal((T, hkv, d))} for _ in range(2)]
    # make token 50 a strong attention target for the observation window
    for cap in caps:
        cap["k"][50] = cap["q"][T - S - 1].reshape(hkv, 4, d).mean(1) * 4
    tr = G.trace_from_capture("real_l3", "dev", caps, r=0.25, max_steps=S, layer_idx=3)
    assert tr.meta["trace_source"] == "qwen3_8b_real" and tr.meta["layer_idx"] == 3
    assert tr.L_orig.tolist() == [T - S] * 2
    for s in tr.events[0].survivor_token_ids:
        ids = s.tolist()
        assert len(ids) == 48 and {0, 1, 2, 3, 50} <= set(ids) and set(range(160, 192)) <= set(ids)
    assert np.isfinite(run_oracle(tr).o_ref).all()
    with pytest.raises(C.ContractError):
        G.trace_from_capture("x", "dev", [{k: v[:20] for k, v in caps[0].items()}], r=0.5, max_steps=S)


def test_cli_one_and_dry_run(tmp_path, capsys):
    out = tmp_path / "t.npz"
    assert G.main(["one", "--L", "64", "--B", "2", "--r", "0.5", "--max-steps", "4", "--oracle",
                   "--out", str(out)]) == 0
    assert out.exists()
    assert G.main(["manifest", "--dry-run"]) == 0
    assert "held_out" in capsys.readouterr().out
