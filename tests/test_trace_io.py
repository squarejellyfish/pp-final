"""CPU tests for trace_io: npz round trip, content hashing, validation, manifest guards."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
import pilot_fixtures as PF  # noqa: E402
from trace_io import (Event, is_exact_in_half_dtypes, list_cases, load_manifest,  # noqa: E402
                      manifest_entry_from_trace, read_trace, round_to_bf16_grid, validate_manifest_doc,
                      validate_rows_against_manifest, validate_trace, verify_manifest_files, write_manifest,
                      write_traces)


def _tr(seed=0):
    return PF.case_partial_last_page(np.random.default_rng(seed))


def test_round_trip_single_and_multi(tmp_path):
    a, b = _tr(0), PF.case_repeated_eviction(np.random.default_rng(1))
    write_traces(tmp_path / "one.npz", {"": a})
    assert list_cases(tmp_path / "one.npz") == [""]
    r = read_trace(tmp_path / "one.npz")
    assert r.content_sha256() == a.content_sha256()
    np.testing.assert_array_equal(r.k_init, a.k_init)
    write_traces(tmp_path / "multi.npz", {"a/": a, "b/": b}, compress=True)
    assert list_cases(tmp_path / "multi.npz") == ["a/", "b/"]
    rb = read_trace(tmp_path / "multi.npz", "b/")
    assert [e.after_step for e in rb.events] == [0, 3]
    assert rb.events[1].survivor_token_ids[0].tolist() == [5, 33, 39, 41]


def test_content_hash_is_stable_and_sensitive():
    a, b = _tr(0), _tr(0)
    assert a.content_sha256() == b.content_sha256()
    b.k_init = b.k_init.copy()
    b.k_init[0, 0, 0] += 1.0
    assert a.content_sha256() != b.content_sha256()
    c = _tr(0)
    c.events[0].survivor_token_ids[0] = c.events[0].survivor_token_ids[0][:-1]
    assert a.content_sha256() != c.content_sha256()
    d = _tr(0)
    d.dtype = "float16"
    assert a.content_sha256() != d.content_sha256()


def test_tampered_file_is_rejected(tmp_path):
    a = _tr(0)
    p = tmp_path / "t.npz"
    write_traces(p, {"": a})
    with np.load(p) as z:
        arrays = dict(z)
    arrays["k_init"] = arrays["k_init"].copy()
    arrays["k_init"][3, 1, 2] = 7.0
    np.savez(p, **arrays)
    with pytest.raises(C.ContractError, match="sha256"):
        read_trace(p)


@pytest.mark.parametrize("mutate, msg", [
    (lambda t: setattr(t.events[0], "survivor_token_ids",
                       [s[::-1].copy() for s in t.events[0].survivor_token_ids]), "sorted"),
    (lambda t: t.events[0].survivor_token_ids.__setitem__(0, np.asarray([0, 0], np.int32)), "sorted"),
    (lambda t: t.events[0].survivor_token_ids.__setitem__(0, np.asarray([999], np.int32)), "not alive"),
    (lambda t: t.k_init.__setitem__((0, 0, 0), np.nan), "NaN"),
    (lambda t: t.q_logical_pos.__setitem__((0, 0), 0), "q_logical_pos"),
    (lambda t: setattr(t, "split", "test"), "split"),
    (lambda t: setattr(t, "observation_order", "whenever"), "observation_order"),
    (lambda t: setattr(t, "init_page_ids", np.zeros_like(t.init_page_ids)), "distinct"),
    (lambda t: setattr(t, "events", []), "no eviction"),
    (lambda t: setattr(t, "events", [Event(99, t.events[0].survivor_token_ids)]), "after_step"),
    (lambda t: setattr(t, "q", t.q[:, :1]), "shape"),
    (lambda t: setattr(t, "fault_cases", ("bitflip",)), "fault"),
])
def test_validate_rejects(mutate, msg):
    t = _tr(0)
    mutate(t)
    with pytest.raises(C.ContractError, match=msg):
        validate_trace(t)


def test_bf16_grid_rounding():
    x = np.asarray([1.0, 1.00390625, 1.005, 3.21771873, -2.5e-5, 1e-6, 0.0], np.float32)
    r = round_to_bf16_grid(x)
    assert r[0] == 1.0 and r[1] == 1.0  # tie to even
    assert r[2] == np.float32(1.0078125)
    assert r[4] == 0.0 and r[5] == 0.0  # flushed below the binary16 normal range
    assert is_exact_in_half_dtypes(r)
    assert not is_exact_in_half_dtypes(np.asarray([1.001], np.float32))


def _entry(tr, path, split, family=None):
    tr.split = split
    tr.meta["family_id"] = family or f"fam_{tr.trace_id}"
    return manifest_entry_from_trace(tr, path)


def test_manifest_write_verify_and_leakage(tmp_path):
    a, b = _tr(0), _tr(1)
    a.trace_id, b.trace_id = "t_a", "t_b"
    ea = _entry(a, "a.npz", "dev", "famX")
    eb = _entry(b, "b.npz", "held_out", "famY")
    write_traces(tmp_path / "a.npz", {"": a})
    write_traces(tmp_path / "b.npz", {"": b})
    m = write_manifest(tmp_path / "manifest_v1.json", [ea, eb])
    assert verify_manifest_files(m) == ["t_a", "t_b"]
    doc = load_manifest(m)
    assert doc["entries"][0]["seq_orig_lens"] == [37, 33, 39, 47]

    leaky = json.loads(json.dumps(doc))
    leaky["entries"][1]["family_id"] = "famX"
    with pytest.raises(C.ContractError, match="leakage"):
        validate_manifest_doc(leaky)
    dup = json.loads(json.dumps(doc))
    dup["entries"].append(dict(dup["entries"][0]))
    with pytest.raises(C.ContractError):
        validate_manifest_doc(dup)

    # file changed after the manifest was frozen
    b2 = _tr(2)
    b2.trace_id, b2.split = "t_b", "held_out"
    write_traces(tmp_path / "b.npz", {"": b2})
    with pytest.raises(C.ContractError, match="sha256"):
        verify_manifest_files(m)


def test_rows_against_manifest(tmp_path):
    a = _tr(0)
    a.trace_id = "t_a"
    doc = {"entries": [_entry(a, "a.npz", "dev")]}
    sha = doc["entries"][0]["trace_sha256"]
    validate_rows_against_manifest([{"trace_id": "t_a", "trace_sha256": sha, "split": "dev", "H": 3}], doc)
    for bad in ({"trace_id": "nope", "trace_sha256": sha},
                {"trace_id": "t_a", "trace_sha256": "0" * 64},
                {"trace_id": "t_a", "trace_sha256": sha, "split": "held_out"},
                {"trace_id": "t_a", "trace_sha256": sha, "H": 4}):
        with pytest.raises(C.ContractError):
            validate_rows_against_manifest([bad], doc)
