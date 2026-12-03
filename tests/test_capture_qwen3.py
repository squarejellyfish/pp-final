"""CPU tests for scripts/capture_qwen3_traces.py (stream slicing, trace/manifest builder, CLI)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
from trace_io import load_manifest, read_trace, verify_manifest_files  # noqa: E402


def _load_capture_module():
    spec = importlib.util.spec_from_file_location(
        "capture_qwen3_traces", ROOT / "scripts" / "capture_qwen3_traces.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


CAP = _load_capture_module()


def test_slice_token_streams_disjoint_and_strict():
    streams = CAP.slice_token_streams(list(range(20)), count=2, total_len=8)
    assert streams == [list(range(0, 8)), list(range(8, 16))]
    with pytest.raises(C.ContractError):
        CAP.slice_token_streams(list(range(10)), count=2, total_len=8)
    wrapped = CAP.slice_token_streams([1, 2, 3], count=2, total_len=4, allow_wrap=True)
    assert wrapped == [[1, 2, 3, 1], [2, 3, 1, 2]]


def test_build_real_traces_and_manifest_roundtrip(tmp_path):
    rng = np.random.default_rng(42)
    L, S = 96, 8
    T = L + S
    caps = [
        {
            "q": rng.standard_normal((T, 32, 128)).astype(np.float32),
            "k": rng.standard_normal((T, 8, 128)).astype(np.float32),
            "v": rng.standard_normal((T, 8, 128)).astype(np.float32),
        }
        for _ in range(2)
    ]
    manifest_path, entries = CAP.build_real_traces_and_manifest(
        {L: {0: caps, 35: caps}},
        tmp_path,
        batch_sizes=(1, 2),
        ratios=(0.25, 0.5),
        split="held_out",
        max_steps=S,
        obs_window=16,
        oracle_max_L=L,
        prompt_source="unit_test",
    )
    assert manifest_path.exists()
    assert len(entries) == 2 * 2 * 2  # 2 layers x 2 batch sizes x 2 ratios
    doc = load_manifest(manifest_path)
    assert len(verify_manifest_files(manifest_path)) == len(entries)
    for e in doc["entries"]:
        assert e["trace_source"] == "qwen3_8b_real"
        assert e["layer_idx"] in (0, 35)
        assert e["has_oracle"] is True
        tr = read_trace(tmp_path / e["path"])
        assert tr.o_ref is not None
        assert tr.meta["prompt_source"] == "unit_test"


def test_build_real_traces_rejects_bad_layer(tmp_path):
    rng = np.random.default_rng(0)
    cap = {
        "q": rng.standard_normal((80, 32, 128)).astype(np.float32),
        "k": rng.standard_normal((80, 8, 128)).astype(np.float32),
        "v": rng.standard_normal((80, 8, 128)).astype(np.float32),
    }
    with pytest.raises(C.ContractError):
        CAP.build_real_traces_and_manifest({64: {36: [cap]}}, tmp_path, max_steps=16, obs_window=8)


def test_parser_defaults():
    args = CAP.build_parser().parse_args(["--synthetic-tokens"])
    assert args.model == "Qwen/Qwen3-8B"
    assert args.layers == "0,17,35"
    assert args.lengths == "8192,32768"
    assert args.dtype == "bfloat16"
