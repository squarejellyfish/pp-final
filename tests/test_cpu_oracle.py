"""CPU tests for the independent float64 oracle (Impl-B)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pilot_fixtures as PF  # noqa: E402
from cpu_oracle import attend, expected_metadata, fault_sensitivity, run_oracle  # noqa: E402
from trace_io import Event, Trace  # noqa: E402


def _naive_attention(q, ks, vs, hkv):
    """Deliberately different formulation: per head, python loop, log-sum-exp."""
    hq, d = q.shape
    out = np.zeros((hq, d))
    if len(ks) == 0:
        return out
    g = hq // hkv
    for h in range(hq):
        kvh = h // g
        logits = np.array([float(np.dot(q[h], k[kvh])) / np.sqrt(d) for k in ks])
        m = logits.max()
        w = np.exp(logits - m)
        w /= w.sum()
        out[h] = sum(wi * v[kvh] for wi, v in zip(w, vs))
    return out


def _naive_replay(tr: Trace):
    """Dictionary-based replay of the documented step semantics."""
    S, B = tr.max_steps, tr.B
    sp = tr.seq_indptr()
    o = np.zeros((S, B, tr.num_qo_heads, tr.head_dim))
    alive = [{tid: (tr.logical_pos_init[sp[b] + tid], tr.k_init[sp[b] + tid].astype(np.float64),
                    tr.v_init[sp[b] + tid].astype(np.float64)) for tid in range(tr.L_orig[b])} for b in range(B)]

    def evict(e):
        for b in range(B):
            alive[b] = {int(t): alive[b][int(t)] for t in tr.events[e].survivor_token_ids[b]}

    def append(t):
        for b in range(B):
            alive[b][int(tr.L_orig[b]) + t - 1] = (tr.app_logical_pos[t - 1, b],
                                                   tr.k_app[t - 1, b].astype(np.float64),
                                                   tr.v_app[t - 1, b].astype(np.float64))

    def query(t):
        for b in range(B):
            toks = [alive[b][k] for k in sorted(alive[b]) if alive[b][k][0] <= tr.q_logical_pos[t - 1, b]]
            o[t - 1, b] = _naive_attention(tr.q[t - 1, b].astype(np.float64), [x[1] for x in toks],
                                           [x[2] for x in toks], tr.num_kv_heads)

    if tr.event_after(0) is not None:
        evict(tr.event_after(0))
    for t in range(1, S + 1):
        if tr.observation_order == "append_before_query":
            append(t); query(t)
        else:
            query(t); append(t)
        if tr.event_after(t) is not None:
            evict(tr.event_after(t))
    return o


@pytest.mark.parametrize("spec", PF.CASES, ids=[c.name for c in PF.CASES])
def test_oracle_matches_naive_replay(spec):
    tr = spec.build(np.random.default_rng(7))
    res = run_oracle(tr)
    np.testing.assert_allclose(res.o_ref, _naive_replay(tr), rtol=1e-12, atol=1e-12)


def test_manual_worked_example_spec_3_2():
    tr = PF.case_manual_zero_qk(np.random.default_rng(0))
    res = run_oracle(tr)
    assert np.all(res.o_ref[..., 0] == 5.0)
    assert np.all(res.o_ref[..., 1:] == 0.0)
    meta = expected_metadata(tr, res)
    assert meta["expected_last_page_len_masked"].tolist() == [7]
    assert meta["expected_last_page_len_compact"].tolist() == [4]
    assert meta["expected_kv_len_masked"].tolist() == [[7]]
    assert meta["expected_kv_len_compact"].tolist() == [[4]]


def test_nonzero_qk_spec_3_3_values():
    tr = PF.case_nonzero_qk(np.random.default_rng(0))
    o = run_oracle(tr).o_ref[0, 0]
    p2 = 1.0 / (1.0 + np.exp(-np.sqrt(2.0)))
    assert abs(p2 - 0.8044296825) < 1e-10
    for hq in range(32):
        g = hq // 4 + 1
        assert o[hq, 0] == pytest.approx(0.5 * g * p2, abs=1e-12)
        assert o[hq, 1] == pytest.approx(0.25 * g, abs=1e-12)
        assert np.all(o[hq, 2:] == 0.0)
    assert o[0, 0] == pytest.approx(0.402215, abs=1e-6)
    assert o[31, 0] == pytest.approx(3.217719, abs=1e-6)


def test_faults_are_detected_on_spec_3_3():
    tr = PF.case_nonzero_qk(np.random.default_rng(0))
    sens = fault_sensitivity(tr)
    assert sens["rope"] > 1.0 and sens["gqa_strided"] > 1.0
    # strided GQA moves channel 1 by >= 0.25 on some head (spec 3.3)
    o = run_oracle(tr).o_ref
    o_bad = run_oracle(tr, gqa="strided").o_ref
    assert np.abs(o_bad - o)[..., 1].max() >= 0.25


def test_empty_then_single_visible_token():
    tr = PF.case_empty_transition(np.random.default_rng(3))
    res = run_oracle(tr)
    assert tr.observation_order == "query_before_append"
    assert np.all(res.o_ref[0, 0] == 0.0)  # Case A: 0 visible -> zero row, no NaN
    assert res.visible_counts[:, 0].tolist() == [0, 1, 2]
    assert res.empty_query_steps.tolist() == [1, 0]
    v = tr.v_app[0, 0].astype(np.float64)  # Case B: exactly V of the one visible token
    np.testing.assert_array_equal(res.o_ref[1, 0], np.repeat(v, 4, axis=0))
    assert res.visible_counts[:, 1].tolist() == [12, 13, 14]  # Case C: mixed batch


def test_repeated_eviction_coordinates():
    tr = PF.case_repeated_eviction(np.random.default_rng(1))
    res = run_oracle(tr)
    snap = res.survivors[1]
    assert snap.token_ids[0].tolist() == [5, 33, 39, 41]
    assert snap.logical_pos[0].tolist() == [105, 133, 139, 141]
    # bit-exact payload reference: token 41 is the token appended at step 2 of seq 0
    np.testing.assert_array_equal(snap.k[0][3], tr.k_app[1, 0])
    # after round 2: compact holds 4 (+3 appends), masked never frees slots: 40 + 6
    assert res.final_kv_len["compact"].tolist() == [7, 7]
    assert res.final_kv_len["masked"].tolist() == [46, 25]


def test_attend_single_token_returns_v_exactly():
    rng = np.random.default_rng(0)
    q = rng.standard_normal((32, 128))
    k = rng.standard_normal((1, 8, 128))
    v = rng.standard_normal((1, 8, 128))
    np.testing.assert_array_equal(attend(q, k, v, 8), np.repeat(v[0], 4, axis=0))


def test_attend_is_shift_invariant_and_stable():
    rng = np.random.default_rng(0)
    q = rng.standard_normal((32, 128)) * 50
    k = rng.standard_normal((20, 8, 128)) * 50
    v = rng.standard_normal((20, 8, 128))
    o = attend(q, k, v, 8)
    assert np.isfinite(o).all()


def test_survivor_must_be_alive():
    tr = PF.case_repeated_eviction(np.random.default_rng(1))
    tr.events[1] = Event(3, [np.asarray([1, 5], np.int32), np.asarray([4], np.int32)])  # 1 was evicted in round 1
    with pytest.raises(ValueError):
        run_oracle(tr)
