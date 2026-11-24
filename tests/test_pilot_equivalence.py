"""Blocking E0 integration test (Gate P1/P2) against Impl-B's independent fixture + oracle goldens.

    pytest -v tests/test_pilot_equivalence.py --fixture fixtures/pilot_tiny_v1.npz --device cuda:0

Fixture layout (proposed in docs/impl-a-runtime.md, "Trace interface"):

* ``cases``                          -- 1-D string array of case prefixes, e.g. ``"manual_zero_qk_0to5/"``
* ``<prefix>meta_json``, ``<prefix>L_orig``, ... -- one trace per prefix (see `replay_trace.load_npz_trace`)
* ``<prefix>o_ref``                  -- **required** Impl-B float64 oracle output ``[max_steps, B, H_q, d]``
* ``<prefix>expected_last_page_len_{compact,masked}`` -- optional per-arm metadata at the final query
* ``<prefix>expected_{kv_len,num_pages}_{compact,masked}`` -- optional per-arm ``[max_steps, B]`` metadata
  seen by each query (Impl-B extension, docs/impl-b.md section 3)
* ``<prefix>fault_cases``            -- optional string array; any of ``"rope"``, ``"gqa_strided"`` that
  MUST make this case fail tolerance (spec case 9 ``negative_fault_injections``)

Skips (does not fail) when the fixture file is absent so the suite stays green before Impl-B lands it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pytest

# GPU-only module: skip at collection (before any torch / FlashInfer import) on the documented
# CPU-only install (requirements-cpu.txt), instead of failing with an import error.
torch = pytest.importorskip("torch")
pytest.importorskip("flashinfer")

import contracts as C
from arm_base import run_segment
from attn_common import PagedAttention
from layout_compact import CompactArm
from layout_masked import MaskedArm
from replay_trace import load_npz_trace

ARMS = {"compact": CompactArm, "masked": MaskedArm}


def list_cases(path: Path) -> List[str]:
    z = np.load(path, allow_pickle=False)
    return [str(c) for c in z["cases"]] if "cases" in z.files else [""]


def _run(arm: str, tr, device, fault=None):
    attn = PagedAttention(device, tr.num_qo_heads, tr.num_kv_heads, tr.head_dim, tr.page_size, tr.torch_dtype,
                          fault=fault)
    a = ARMS[arm](tr, attn, tr.max_steps, poison="nan", validate=fault is None)
    seen = {"kv_len": [], "num_pages": []}
    attend = a.attend

    def recording_attend(s: int) -> None:  # per-query physical metadata, before the kernel runs
        m = a.expected_meta_full()
        seen["kv_len"].append(m["kv_len"])
        seen["num_pages"].append(m["num_pages"])
        attend(s)

    a.attend = recording_attend
    run_segment(a)
    a.seen_meta = {k: np.stack(v) for k, v in seen.items()}
    torch.cuda.synchronize(device)
    return a, a.out.double().cpu().numpy()


def check_case(path: Path, prefix: str, device) -> Dict[str, object]:
    """Run both arms on one fixture case; raise AssertionError on any Gate P1 violation."""
    tr = load_npz_trace(path, prefix=prefix, device=device)
    z = np.load(path, allow_pickle=False)
    if tr.o_ref is None:
        raise AssertionError(f"{prefix}: fixture lacks the required Impl-B oracle output 'o_ref'")
    rtol, atol = C.tolerances_for_dtype(tr.dtype)
    ref = tr.o_ref[: tr.max_steps]
    outs, report = {}, {"case": prefix, "dtype": tr.dtype}
    for arm in ARMS:
        a, o = _run(arm, tr, device)
        assert np.isfinite(o).all(), f"{prefix}/{arm}: NaN/Inf"
        err = float(np.abs(o - ref).max())
        report[f"{arm}_max_abs_err"] = err
        assert np.allclose(o, ref, rtol=rtol, atol=atol), f"{prefix}/{arm}: max_abs_err {err:.3g} vs oracle"
        key = prefix + f"expected_last_page_len_{arm}"
        if key in z.files:
            got = a.expected_meta_full()["last_page_len"]
            np.testing.assert_array_equal(got, z[key], err_msg=f"{prefix}/{arm}: last_page_len")
        for field in ("kv_len", "num_pages"):
            key = prefix + f"expected_{field}_{arm}"
            if key in z.files:
                np.testing.assert_array_equal(a.seen_meta[field], z[key][: tr.max_steps],
                                              err_msg=f"{prefix}/{arm}: per-query {field}")
                report[f"{arm}_{field}_checked"] = True
        outs[arm] = o
    assert np.allclose(outs["compact"], outs["masked"], rtol=rtol, atol=atol), f"{prefix}: cross-path mismatch"
    fk = prefix + "fault_cases"
    for fault in ([str(x) for x in z[fk]] if fk in z.files else []):
        detected = False
        for arm in ARMS:
            _, o = _run(arm, tr, device, fault=fault)
            detected |= not (np.isfinite(o).all() and np.allclose(o, ref, rtol=rtol, atol=atol))
        assert detected, f"{prefix}: fault {fault!r} was NOT detected by any arm (negative test must fail)"
        report[f"fault_{fault}_detected"] = True
    return report


def pytest_generate_tests(metafunc):
    if "case_prefix" in metafunc.fixturenames:
        path = Path(metafunc.config.getoption("--fixture"))
        cases = list_cases(path) if path.exists() else ["<missing>"]
        metafunc.parametrize("case_prefix", cases)


def test_pilot_case(case_prefix, fixture_path, device):
    if not fixture_path.exists():
        pytest.skip(f"{fixture_path} not found (Impl-B pilot_tiny_v1.npz pending)")
    report = check_case(fixture_path, case_prefix, device)
    print(report)
