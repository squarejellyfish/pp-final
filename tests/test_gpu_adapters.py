"""Impl-A GPU self-check: both arms vs. an fp64 semantic reference on all 9 pilot cases.

Gate P1/P2 evidence on Impl-A's side, independent of Impl-B's goldens
(`test_pilot_equivalence.py` consumes those once `pilot_tiny_v1.npz` lands).

Run:  pytest -v tests/test_gpu_adapters.py --device cuda:0
"""

from __future__ import annotations

import numpy as np
import pytest

# GPU-only module: skip at collection (before any torch / FlashInfer import) on the documented
# CPU-only install (requirements-cpu.txt), instead of failing with an import error.
torch = pytest.importorskip("torch")
pytest.importorskip("flashinfer")

import contracts as C
import impl_a_fixtures as F
from arm_base import run_segment
from attn_common import PagedAttention
from layout_compact import CompactArm
from layout_masked import MaskedArm
from reference_fp64 import expected_visible_tokens, reference_outputs
from replay_trace import make_synthetic_trace, synthetic_config

DTYPES = ["float16", "bfloat16"]
ARMS = {"compact": CompactArm, "masked": MaskedArm}


def _attn(tr, device, fault=None):
    return PagedAttention(device, tr.num_qo_heads, tr.num_kv_heads, tr.head_dim, tr.page_size,
                          tr.torch_dtype, fault=fault)


def run_arm(arm_name, tr, device, H=None, fault=None, checkpoints=(), **kw):
    H = tr.max_steps if H is None else H
    kw.setdefault("poison", "nan")  # any read of an unwritten slot would surface as NaN
    kw.setdefault("validate", True)
    arm = ARMS[arm_name](tr, _attn(tr, device, fault), H, **kw)
    res = run_segment(arm, checkpoints)
    torch.cuda.synchronize(device)
    return arm, arm.out.double().cpu().numpy(), res


def assert_close(out, ref, dtype, what=""):
    rtol, atol = C.tolerances_for_dtype(dtype)
    assert np.isfinite(out).all(), f"{what}: NaN/Inf in output"
    err = np.abs(out - ref)
    assert np.allclose(out, ref, rtol=rtol, atol=atol), (
        f"{what}: max_abs={err.max():.3g} at {np.unravel_index(err.argmax(), err.shape)}")


def close(out, ref, dtype) -> bool:
    rtol, atol = C.tolerances_for_dtype(dtype)
    return bool(np.isfinite(out).all() and np.allclose(out, ref, rtol=rtol, atol=atol))


# ----------------------------------------------------------- all positive cases
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("arm", list(ARMS))
@pytest.mark.parametrize("case", list(F.POSITIVE_CASES))
def test_case_matches_fp64_reference(case, arm, dtype, device):
    tr = F.POSITIVE_CASES[case](dtype=dtype, device=device)
    tr.validate()
    _, out, _ = run_arm(arm, tr, device)
    assert_close(out, reference_outputs(tr, tr.max_steps), dtype, f"{case}/{arm}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", list(F.POSITIVE_CASES))
def test_cross_path_agreement(case, dtype, device):
    tr = F.POSITIVE_CASES[case](dtype=dtype, device=device)
    _, oc, _ = run_arm("compact", tr, device)
    _, om, _ = run_arm("masked", tr, device)
    assert_close(oc, om, dtype, f"{case}: compact vs masked")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", list(F.POSITIVE_CASES))
def test_semantic_tokens_and_positions_match(case, dtype, device):
    tr = F.POSITIVE_CASES[case](dtype=dtype, device=device)
    exp = expected_visible_tokens(tr, tr.max_steps)
    for arm in ARMS:
        a, _, _ = run_arm(arm, tr, device)
        got = a.semantic_view()
        for b in range(tr.B):
            np.testing.assert_array_equal(got[b][0], exp[b][0], err_msg=f"{case}/{arm} token ids seq {b}")
            np.testing.assert_array_equal(got[b][1], exp[b][1], err_msg=f"{case}/{arm} logical_pos seq {b}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", list(F.POSITIVE_CASES))
def test_kept_kv_bit_exact(case, dtype, device):
    """Bit-exact (0 ULP) K/V of every visible token vs. the trace payload, in both arms."""
    tr = F.POSITIVE_CASES[case](dtype=dtype, device=device)
    exp = expected_visible_tokens(tr, tr.max_steps)
    ip = tr.seq_indptr()
    for arm in ARMS:
        a, _, _ = run_arm(arm, tr, device)
        for b in range(tr.B):
            k, v = a.visible_kv(b)
            L = tr.L_orig[b]
            rows_k = [tr.k_init[ip[b] + t] if t < L else tr.k_app[t - L, b] for t in exp[b][0]]
            rows_v = [tr.v_init[ip[b] + t] if t < L else tr.v_app[t - L, b] for t in exp[b][0]]
            if not rows_k:
                assert k.shape[0] == 0
                continue
            assert torch.equal(k, torch.stack(rows_k)), f"{case}/{arm} K seq {b}"
            assert torch.equal(v, torch.stack(rows_v)), f"{case}/{arm} V seq {b}"


# --------------------------------------------------------------- case specifics
@pytest.mark.parametrize("dtype", DTYPES)
def test_manual_zero_qk_value_mask_byte_and_metadata(dtype, device):
    from flashinfer import segment_packbits

    tr = F.manual_zero_qk_0to5(dtype=dtype, device=device)
    c, oc, _ = run_arm("compact", tr, device)
    m, om, _ = run_arm("masked", tr, device)
    for o in (oc, om):
        assert o[0, 0, :, 0] == pytest.approx(np.full(32, 5.0), abs=1e-6)
        assert np.all(o[0, 0, :, 1:] == 0)
    assert m.last_mask.tolist() == [True, False, True, False, False, True]
    packed, _ = segment_packbits(m.last_mask, torch.tensor([0, 6], dtype=torch.int32, device=device),
                                 bitorder="little")
    assert packed.tolist() == [0x25]
    assert m.last_meta.kv_last_page_len.tolist() == [6]
    assert c.last_meta.kv_last_page_len.tolist() == [3]


@pytest.mark.parametrize("dtype", DTYPES)
def test_nonzero_qk_closed_form(dtype, device):
    tr = F.nonzero_qk_rope_gqa_rescaled(dtype=dtype, device=device)
    exp = F.nonzero_qk_expected()
    for arm in ARMS:
        _, o, _ = run_arm(arm, tr, device)
        assert_close(o[0, 0], exp, dtype, f"closed form/{arm}")


@pytest.mark.parametrize("arm", list(ARMS))
def test_negative_fault_injection_rope_and_gqa_detected(arm, device):
    """Spec 3.3: forced second RoPE and strided GQA must FAIL the tolerance check."""
    tr = F.nonzero_qk_rope_gqa_rescaled(dtype="float16", device=device)
    exp = F.nonzero_qk_expected()
    _, ok, _ = run_arm(arm, tr, device)
    assert close(ok[0, 0], exp, "float16")
    _, og, _ = run_arm(arm, tr, device, fault="gqa_strided")
    assert not close(og[0, 0], exp, "float16"), f"{arm}: strided-GQA fault not detected"
    # The fault is the intended one: it matches a reference computed with h % H_kv mapping.
    assert close(og, reference_outputs(tr, 1, gqa="strided"), "float16")
    _, orp, _ = run_arm(arm, tr, device, fault="rope")
    if arm == "masked":
        assert not close(orp[0, 0], exp, "float16"), "masked: forced ROPE_LLAMA not detected"
    else:
        # Finding F2 (docs/impl-a-runtime.md): in this fixture the only non-zero survivor key sits in the
        # LAST compact slot, so FlashInfer's in-kernel RoPE (positions = slot index, query at kv_len-1)
        # applies a relative rotation of 0 and the compact arm is blind to the fault.  The fault is
        # still caught by the masked arm and by the cross-path check below.
        _, orm, _ = run_arm("masked", tr, device, fault="rope")
        assert not close(orp, orm, "float16") or not close(orp[0, 0], exp, "float16")


def test_rope_fault_detected_on_compact_with_offset_survivor(device):
    """Companion to F2: when the informative key is not in the last compact slot, compact fails too."""
    tr = F.nonzero_qk_rope_gqa_rescaled(dtype="float16", device=device)
    tr.events[0].survivor_token_ids = [np.array([0, 2, 3], dtype=np.int32)]
    ref = reference_outputs(tr, 1)
    _, ok, _ = run_arm("compact", tr, device)
    assert close(ok, ref, "float16")
    _, orp, _ = run_arm("compact", tr, device, fault="rope")
    assert not close(orp, ref, "float16")


@pytest.mark.parametrize("L_orig,L_kept", F.PARTIAL_PAGE_VARIANTS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_partial_last_page_residues(L_orig, L_kept, dtype, device):
    tr = F.partial_last_page(dtype=dtype, L_orig=L_orig, L_kept=L_kept, device=device)
    ref = reference_outputs(tr, tr.max_steps)
    for arm in ARMS:
        _, o, _ = run_arm(arm, tr, device)
        assert_close(o, ref, dtype, f"partial {L_orig}/{L_kept}/{arm}")


def test_ragged_destination_page_starts(device):
    """Per-request destination pages start at whole-page boundaries (+append reserve), never at the
    tight-packing prefix [0, 5, 21, 42] (spec 2.6 Rule 2)."""
    tr = F.unequal_batch_non_mult8_ragged_dst(device=device)
    H = tr.max_steps
    c = CompactArm(tr, _attn(tr, device), H, poison="nan", validate=True)
    starts = [int(t[0]) * 16 for t in c.epochs[1].page_tables]
    caps = [k + H for k in (5, 16, 21, 1)]
    exp, acc = [], 0
    for cap in caps:
        exp.append(acc)
        acc += -(-cap // 16) * 16
    assert starts == exp == [0, 16, 48, 80]
    assert starts != [0, 5, 21, 42]
    run_segment(c)
    assert c.last_gather_mode == "index_select"
    # Masked metadata keeps original lengths; compact uses kept lengths (+H appends).
    m, _, _ = run_arm("masked", tr, device)
    assert m.expected_meta_full()["kv_len"].tolist() == [17 + H, 33 + H, 64 + H, 19 + H]
    assert c.expected_meta_full()["kv_len"].tolist() == [5 + H, 16 + H, 21 + H, 1 + H]


@pytest.mark.parametrize("mode", ["scatter", "scatter_coexist"])
@pytest.mark.parametrize("order", ["consecutive", "permuted"])
def test_gather_modes_bit_identical(mode, order, device):
    tr = F.unequal_batch_non_mult8_ragged_dst(device=device)
    _, base, _ = run_arm("compact", tr, device)
    a, o, _ = run_arm("compact", tr, device, gather_mode=mode, dst_page_order=order)
    assert a.last_gather_mode == mode
    np.testing.assert_array_equal(o, base)


def test_auto_gather_falls_back_to_scatter_for_permuted_dst(device):
    tr = F.unequal_batch_non_mult8_ragged_dst(device=device)
    a, o, _ = run_arm("compact", tr, device, dst_page_order="permuted")
    assert a.last_gather_mode == "scatter"
    assert_close(o, reference_outputs(tr, tr.max_steps), "float16")
    with pytest.raises(ValueError):
        CompactArm(tr, _attn(tr, device), tr.max_steps, gather_mode="index_select", dst_page_order="permuted")


@pytest.mark.parametrize("fmt", ["packed_compat", "packed_nosync"])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", list(F.POSITIVE_CASES))
def test_packed_formats_match_bool(case, dtype, fmt, device):
    tr = F.POSITIVE_CASES[case](dtype=dtype, device=device)
    _, ob, _ = run_arm("masked", tr, device, mask_format="bool")
    _, op, _ = run_arm("masked", tr, device, mask_format=fmt)
    np.testing.assert_array_equal(op, ob)


def test_packed_nosync_plan_does_not_block_host(device):
    """Finding F3: plan(custom_mask=bool) waits for queued GPU work; packed_nosync must not."""
    import time

    tr = F.unequal_batch_non_mult8_ragged_dst(device=device)
    big = torch.randn(4096, 4096, device=device)
    timings = {}
    for fmt in ("bool", "packed_nosync"):
        arm = MaskedArm(tr, _attn(tr, device), tr.max_steps, mask_format=fmt)
        arm.apply_event(0, 0)
        arm.refresh(0, init=True)  # warm
        torch.cuda.synchronize(device)
        for _ in range(20):
            big @ big  # queue ~tens of ms of GPU work
        t0 = time.perf_counter()
        arm.refresh(0, init=False)
        timings[fmt] = time.perf_counter() - t0
        torch.cuda.synchronize(device)
    assert timings["packed_nosync"] < 0.25 * timings["bool"], timings


def test_packed_native_status_on_installed_wheel(device):
    """Gate P2 optional path: documents whether documented packed_custom_mask usage works.

    On flashinfer 0.7.5.post1 this mismatches (Finding F1); the test records the status rather
    than failing, so a fixed wheel is detected automatically.
    """
    import flashinfer

    tr = F.unequal_batch_non_mult8_ragged_dst(device=device)
    _, ob, _ = run_arm("masked", tr, device, mask_format="bool")
    _, op, _ = run_arm("masked", tr, device, mask_format="packed_native", poison="zero")
    matches = bool(np.isfinite(op).all() and np.allclose(op, ob, rtol=2e-3, atol=2e-3))
    if flashinfer.__version__ == "0.7.5.post1":
        assert not matches, "packed_native unexpectedly matches on 0.7.5.post1 -- re-check Finding F1"
    else:
        pytest.skip(f"packed_native matches bool: {matches} on flashinfer {flashinfer.__version__}")


@pytest.mark.parametrize("order", ["query_before_append", "append_before_query"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_empty_survivor_transition(order, dtype, device):
    tr = F.empty_survivor_observation_transition(dtype=dtype, observation_order=order, device=device)
    v_first = tr.v_app[0, 0].double().cpu().numpy()  # [H_kv, d]
    v_first_q = np.repeat(v_first, 4, axis=0)  # contiguous GQA expansion -> [H_q, d]
    rtol, atol = C.tolerances_for_dtype(dtype)
    for arm in ARMS:
        a, o, _ = run_arm(arm, tr, device)
        if order == "query_before_append":
            assert np.all(o[0, 0] == 0.0), f"{arm}: Case A row must be exactly 0"
            np.testing.assert_allclose(o[1, 0], v_first_q, rtol=rtol, atol=atol)  # Case B
            assert a.empty_query_steps == 1
        else:
            np.testing.assert_allclose(o[0, 0], v_first_q, rtol=rtol, atol=atol)
            assert a.empty_query_steps == 0
        assert np.abs(o[:, 1]).max() > 0  # Case C: seq 1 non-empty throughout


def test_repeated_eviction_per_arm_slot_resolution(device):
    tr = F.repeated_eviction_2rounds_divergent_coords(device=device)
    # After round 1 + 3 appends (H=3): token 33 at compact slot 5 vs masked slot 33.
    c3, _, _ = run_arm("compact", tr, device, H=3)
    m3, _, _ = run_arm("masked", tr, device, H=3)
    assert int(c3.token_to_slot[0, 33]) == 5 and int(m3.token_to_slot[0, 33]) == 33
    # Physical page ids differ too: compact slot 5 -> fresh dst page 0; masked slot 33 -> trace page 1.
    assert int(c3.page_tables[0][5 // 16]) == 0 and int(m3.page_tables[0][33 // 16]) == 1
    # ... and logical_pos (133) differs from token id (33) and from both slots.
    sv = dict(zip(*c3.semantic_view()[0]))
    assert sv[33] == 133
    # Full run through round 2: compact resolves 41 -> slot 8, masked keeps 41.
    c, oc, _ = run_arm("compact", tr, device)
    m, om, _ = run_arm("masked", tr, device)
    assert int(c.token_to_slot[0, 41]) == 2 and int(m.token_to_slot[0, 41]) == 41  # rank in [5, 33, 41]
    assert_close(oc, reference_outputs(tr, tr.max_steps), "float16", "compact")
    assert_close(om, reference_outputs(tr, tr.max_steps), "float16", "masked")


def test_nested_prefix_checkpoints_do_not_change_outputs(device):
    tr = F.append_crossing_page_h8(device=device)
    for arm in ARMS:
        _, o1, _ = run_arm(arm, tr, device)
        _, o2, res = run_arm(arm, tr, device, checkpoints=(1, 2, 4, 8))
        np.testing.assert_array_equal(o1, o2)
        assert sorted(res.checkpoints) == [1, 2, 4, 8]


@pytest.mark.parametrize("pattern", ["scattered", "clustered"])
@pytest.mark.parametrize("dtype", DTYPES)
def test_synthetic_trace_both_arms(pattern, dtype, device):
    cfg = synthetic_config(B=3, L=[700, 1000, 333], r=0.25, pattern=pattern, max_steps=6, dtype=dtype, seed=11)
    tr = make_synthetic_trace(cfg, device=device)
    tr.validate()
    ref = reference_outputs(tr, 6)
    _, oc, _ = run_arm("compact", tr, device)
    _, om, _ = run_arm("masked", tr, device)
    assert_close(oc, ref, dtype, "compact")
    assert_close(om, ref, dtype, "masked")


def test_masked_enforces_query_time_causality(device):
    """mask[b, j] requires logical_pos[j] <= q_pos (spec 2.3).  With q_pos=4, survivor 5 is invisible:
    O = (1 + 4) / 2 = 2.5.  The compact arm has no mask, so its validator must reject the trace."""
    tr = F.manual_zero_qk_0to5(device=device)
    tr.q_logical_pos[:] = 4
    _, om, _ = run_arm("masked", tr, device)
    assert om[0, 0, :, 0] == pytest.approx(np.full(32, 2.5), abs=1e-6)
    assert_close(om, reference_outputs(tr, 1), "float16")
    with pytest.raises(AssertionError, match="logical_pos > q_pos"):
        run_arm("compact", tr, device)


def test_npz_roundtrip_through_pilot_equivalence(tmp_path, device):
    """Proposed npz layout: export -> load_npz_trace -> the E0 integration checks (incl. fault cases)."""
    from test_pilot_equivalence import check_case, list_cases

    path = tmp_path / "selfcheck.npz"
    F.export_selfcheck_npz(path)
    cases = list_cases(path)
    assert len(cases) == 2 * len(F.POSITIVE_CASES)
    reports = [check_case(path, c, device) for c in cases]
    assert any(r.get("fault_rope_detected") for r in reports)
    assert any(r.get("fault_gqa_strided_detected") for r in reports)


def _bench_latency(npz, prefix, out_dir, device, *extra):
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "src" / "bench_runner.py"), "latency", "--trace-npz", str(npz),
           "--trace-prefix", prefix, "--device", str(device), "--exp-id", "E0", "--out-dir", str(out_dir),
           "--pairs", "1", "--max-pairs", "1", "--warmup", "1", "--H-grid", "1,2",
           "--M-budget-gib", "0.194", *extra]  # explicit: <17 GiB GPUs have no Qwen3-8B default
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.mark.parametrize("corrupt", ["o_ref", "drop_o_ref"])
def test_bench_rejects_oracle_disagreement_before_timed_trials(tmp_path, device, corrupt):
    """Both arms agree with each other, but not with o_ref -> no timed trials (and no results.csv)."""
    from pathlib import Path
    prefix = "partial_last_page.bf16/"
    fx = Path(__file__).resolve().parents[1] / "fixtures" / "pilot_tiny_v1.npz"
    with np.load(fx, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k.startswith(prefix)}
    extra = ()
    if corrupt == "o_ref":
        arrays[prefix + "o_ref"] = arrays[prefix + "o_ref"] + 0.1  # outside o_ref's content hash
    else:
        del arrays[prefix + "o_ref"]
        extra = ("--require-oracle",)
    npz = tmp_path / "t.npz"
    np.savez(npz, cases=np.array([prefix]), **arrays)
    r = _bench_latency(npz, prefix, tmp_path / "out", device, *extra)
    assert r.returncode != 0
    assert ("oracle validation failed" if corrupt == "o_ref" else "--require-oracle") in r.stdout + r.stderr
    assert not list((tmp_path / "out").glob("*/results.csv"))


# ------------------------------------------------- rebuttal: keep-indexed ablation arm
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", list(F.POSITIVE_CASES))
def test_indexed_arm_matches_fp64_reference(case, dtype, device):
    from layout_indexed import IndexedArm
    tr = F.POSITIVE_CASES[case](dtype=dtype, device=device)
    attn = PagedAttention(device, tr.num_qo_heads, tr.num_kv_heads, tr.head_dim, 1, tr.torch_dtype)
    arm = IndexedArm(tr, attn, tr.max_steps, poison="nan")
    run_segment(arm)
    torch.cuda.synchronize(device)
    assert_close(arm.out.double().cpu().numpy(), reference_outputs(tr, tr.max_steps), dtype, f"{case}/indexed")
