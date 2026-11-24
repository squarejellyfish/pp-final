"""CPU checks on the committed Gate-P1 fixture ``fixtures/pilot_tiny_v1.npz`` (Impl-B side).

Verifies that the file is reproducible from the generator, that every o_ref equals a fresh
oracle run, that an ideal low-precision GPU computation stays within the dtype tolerance
(no false rejects), and that both fault injections exceed it (negative tests can fail).
"""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
import pilot_fixtures as PF  # noqa: E402
from cpu_oracle import fault_sensitivity, run_oracle  # noqa: E402
from trace_io import iter_schedule, list_cases, read_trace, round_to_bf16_grid  # noqa: E402

FIXTURE = ROOT / "fixtures" / "pilot_tiny_v1.npz"
pytestmark = pytest.mark.skipif(not FIXTURE.exists(), reason="run `python src/trace_gen.py pilot` first")

EXPECTED_CASES = [f"{c.name}.{tag}/" for c in PF.CASES for tag in ("bf16", "fp16")]


def _cast(x, dtype):
    x = np.asarray(x, dtype=np.float32)
    return x.astype(np.float16).astype(np.float32) if dtype == "float16" else round_to_bf16_grid(x, 0.0)


def _low_precision_replay(tr):
    """Emulate an FA2-like kernel: fp32 logits/softmax, P cast to dtype for P@V, fp32 accumulate,
    output cast to dtype."""
    ref = run_oracle(tr)
    out = np.zeros_like(ref.o_ref)
    sp = tr.seq_indptr()
    alive = [list(range(int(tr.L_orig[b]))) for b in range(tr.B)]
    kall = [np.concatenate([tr.k_init[sp[b]:sp[b + 1]], tr.k_app[:, b]]).astype(np.float32) for b in range(tr.B)]
    vall = [np.concatenate([tr.v_init[sp[b]:sp[b + 1]], tr.v_app[:, b]]).astype(np.float32) for b in range(tr.B)]
    g = tr.group_size
    for op, i in iter_schedule(tr):
        if op == "evict":
            alive = [list(map(int, s)) for s in tr.events[i].survivor_token_ids]
        elif op == "append":
            for b in range(tr.B):
                alive[b].append(int(tr.L_orig[b]) + i - 1)
        else:
            for b in range(tr.B):
                if not alive[b]:
                    continue
                k, v = kall[b][alive[b]], vall[b][alive[b]]
                q = tr.q[i - 1, b].astype(np.float32).reshape(tr.num_kv_heads, g, -1)
                s = np.einsum("hgd,nhd->hgn", q, k) / np.float32(np.sqrt(tr.head_dim))
                p = np.exp(s - s.max(-1, keepdims=True)).astype(np.float32)
                denom = p.sum(-1, keepdims=True)
                o = np.einsum("hgn,nhd->hgd", _cast(p, tr.dtype), v) / denom
                out[i - 1, b] = _cast(o, tr.dtype).reshape(tr.num_qo_heads, -1)
    return out


FP64_RECOMPUTE_TOL = 1e-12


@pytest.fixture(scope="module")
def regenerated():
    return PF.build_pilot_traces()


def test_fixture_has_all_cases():
    assert list_cases(FIXTURE) == EXPECTED_CASES


@pytest.mark.parametrize("prefix", EXPECTED_CASES)
def test_case_is_valid_reproducible_and_oracle_consistent(prefix, regenerated):
    tr = read_trace(FIXTURE, prefix)  # validates structure + recorded trace_sha256
    gen = regenerated[prefix]
    assert tr.content_sha256() == gen.content_sha256(), "fixture differs from generator output"
    # The stored o_ref was computed on another machine; a float64 recompute may differ in the last
    # bits from BLAS/einsum summation order (~1e-15 observed on macOS ARM64 vs Linux x86-64).  The
    # bound N*eps*max|V| for N <= ~200 tokens is ~1e-13, so 1e-12 still catches any real oracle
    # change while sitting 9 orders below the fp16/bf16 Gate P1 tolerance (2e-3).  Inputs, hashes,
    # integer metadata and copied payloads stay exact (asserted above and below).
    np.testing.assert_allclose(tr.o_ref, run_oracle(tr).o_ref, rtol=FP64_RECOMPUTE_TOL, atol=FP64_RECOMPUTE_TOL)
    assert tr.dtype in C.ALLOWED_DTYPES and tr.trace_id.endswith(prefix.split(".")[-1].rstrip("/"))
    for k in ("k_init", "v_init", "q", "k_app", "v_app"):
        a = getattr(tr, k).astype(np.float32)
        assert np.array_equal(a, round_to_bf16_grid(a, 0.0)), f"{k} not on the bf16 grid"
    for k, v in gen.expected.items():
        np.testing.assert_array_equal(tr.expected[k], v)


@pytest.mark.parametrize("prefix", EXPECTED_CASES)
def test_ideal_low_precision_kernel_passes_tolerance(prefix):
    tr = read_trace(FIXTURE, prefix)
    rtol, atol = C.tolerances_for_dtype(tr.dtype)
    o = _low_precision_replay(tr)
    assert np.allclose(o, tr.o_ref, rtol=rtol, atol=atol), float(np.abs(o - tr.o_ref).max())


@pytest.mark.parametrize("prefix", [p for p in EXPECTED_CASES
                                    if p.startswith(("nonzero_qk", "negative_fault"))])
def test_fault_cases_exceed_tolerance(prefix):
    tr = read_trace(FIXTURE, prefix)
    assert set(tr.fault_cases) == {"rope", "gqa_strided"}
    sens = fault_sensitivity(tr, tr.o_ref)
    assert all(v > 2.0 for v in sens.values()), sens


def test_spec_case_metadata():
    tr = read_trace(FIXTURE, "manual_zero_qk_0to5.bf16/")
    assert tr.expected["expected_last_page_len_masked"].tolist() == [7]
    assert tr.expected["expected_last_page_len_compact"].tolist() == [4]
    tr = read_trace(FIXTURE, "unequal_batch_non_mult8_ragged_dst.bf16/")
    assert tr.L_orig.tolist() == [17, 33, 64, 19]
    assert tr.events[0].counts() == [5, 16, 21, 1]
    tr = read_trace(FIXTURE, "permuted_pages_sentinels.bf16/")
    assert tr.init_page_ids.tolist() == [3, 1, 5, 0, 4]
