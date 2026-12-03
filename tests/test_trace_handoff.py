"""Impl-B -> Impl-A trace handoff goes through the authoritative validator (trace_io.read_trace).

Needs torch (CPU is enough) but not CUDA or FlashInfer.
"""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import contracts as C  # noqa: E402
from replay_trace import load_npz_trace  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "fixtures" / "pilot_tiny_v1.npz"
PREFIX = "partial_last_page.bf16/"


def _rewrite(tmp_path, edit):
    with np.load(FIXTURE, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k.startswith(PREFIX)}
    arrays = {k[len(PREFIX):]: v.copy() for k, v in arrays.items()}
    edit(arrays)
    out = tmp_path / "edited.npz"
    np.savez(out, cases=np.array([PREFIX]), **{PREFIX + k: v for k, v in arrays.items()})
    return out


def test_fixture_loads_with_recorded_content_hash():
    tr = load_npz_trace(FIXTURE, prefix=PREFIX)
    meta = json.loads(str(np.load(FIXTURE)[PREFIX + "meta_json"]))
    assert tr.trace_sha256 == meta["trace_sha256"] and tr.o_ref is not None


def test_finite_query_edit_keeping_recorded_hash_is_rejected(tmp_path):
    def edit(a):
        a["q"][0, 0, 0, 0] += np.float16(0.5)  # finite, semantically valid, hash left stale
    path = _rewrite(tmp_path, edit)
    with pytest.raises(C.ContractError, match="trace_sha256 mismatch"):
        load_npz_trace(path, prefix=PREFIX)


def test_trace_without_content_hash_is_rejected(tmp_path):
    def edit(a):
        meta = json.loads(str(a["meta_json"]))
        del meta["trace_sha256"]
        a["meta_json"] = np.array(json.dumps(meta))
    with pytest.raises(C.ContractError, match="no trace_sha256"):
        load_npz_trace(_rewrite(tmp_path, edit), prefix=PREFIX)


def test_split_mismatch_is_rejected():
    tr = load_npz_trace(FIXTURE, prefix=PREFIX)
    other = next(s for s in C.ALLOWED_SPLITS if s != tr.split)
    with pytest.raises(C.ContractError, match="split"):
        load_npz_trace(FIXTURE, prefix=PREFIX, split=other)
