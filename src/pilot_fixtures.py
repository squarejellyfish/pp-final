"""Builders for ``fixtures/pilot_tiny_v1.npz``: the 9 blocking Gate-P1 cases (spec 3.2-3.4, 6.1).

Every case is emitted twice, once per dtype (``<name>.bf16/`` primary, ``<name>.fp16/`` fallback),
with identical payloads: all values lie on the bfloat16 grid inside the binary16 normal range, so
they are exact in both dtypes and share one float64 oracle output.

Geometry is production Qwen3-8B per-layer shape: H_q=32, H_kv=8, d=128, page_size=16.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

from cpu_oracle import attach_oracle, fault_sensitivity
from trace_io import Event, Trace, is_exact_in_half_dtypes, round_to_bf16_grid, validate_trace

PAYLOAD_KEYS = ("k_init", "v_init", "q", "k_app", "v_app")

FIXTURE_VERSION = "pilot_tiny_v1"
SEED = 20261124
HQ, HKV, D, P = 32, 8, 128, 16
DTYPE_TAGS = {"bfloat16": "bf16", "float16": "fp16"}


@dataclass
class CaseSpec:
    name: str
    description: str
    build: Callable[[np.random.Generator], Trace]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _q16(x: np.ndarray) -> np.ndarray:
    return round_to_bf16_grid(x)


def _scattered(rng: np.random.Generator, L: int, n: int) -> np.ndarray:
    return np.sort(rng.choice(L, size=n, replace=False)).astype(np.int32)


def _skeleton(name: str, L_orig: Sequence[int], max_steps: int, order: str,
              rng: np.random.Generator, events: List[Event],
              page_ids: Optional[Sequence[int]] = None, pos_offset: int = 0,
              scale_qk: float = 1.0, scale_v: float = 1.0) -> Trace:
    """Random bf16-grid payload with contiguous positions ``pos_offset + token_id``."""
    L = np.asarray(L_orig, dtype=np.int32)
    B, N = L.size, int(L.sum())
    n_pages = int(((L + P - 1) // P).sum())
    if page_ids is None:
        page_ids = rng.permutation(n_pages)
    logical_pos_init = np.concatenate([np.arange(l, dtype=np.int32) + pos_offset for l in L]) \
        if N else np.zeros(0, np.int32)
    app = np.stack([L + pos_offset + t for t in range(max_steps)]).astype(np.int32)  # [S, B]
    qpos = app if order == "append_before_query" else app - 1
    return Trace(
        trace_id=name, split="dev", dtype="bfloat16", page_size=P,
        num_qo_heads=HQ, num_kv_heads=HKV, head_dim=D, observation_order=order,
        L_orig=L,
        k_init=_q16(rng.standard_normal((N, HKV, D)) * scale_qk),
        v_init=_q16(rng.standard_normal((N, HKV, D)) * scale_v),
        logical_pos_init=logical_pos_init,
        init_page_ids=np.asarray(page_ids, dtype=np.int32),
        q=_q16(rng.standard_normal((max_steps, B, HQ, D)) * scale_qk),
        k_app=_q16(rng.standard_normal((max_steps, B, HKV, D)) * scale_qk),
        v_app=_q16(rng.standard_normal((max_steps, B, HKV, D)) * scale_v),
        q_logical_pos=qpos.astype(np.int32),
        app_logical_pos=app,
        events=events,
    )


def _ev(after_step: int, *seqs: Sequence[int]) -> Event:
    return Event(after_step, [np.asarray(s, dtype=np.int32) for s in seqs])


# ---------------------------------------------------------------------------
# the 9 cases
# ---------------------------------------------------------------------------

def case_manual_zero_qk(rng: np.random.Generator) -> Trace:
    """Spec 3.2: Q=K=0, scalar V=[1,9,4,9,9,10], survivors [0,2,5] -> O[...,0] = 5.0.

    One append_before_query step with K=0, V[0]=5.0 keeps the answer at (1+4+10+5)/4 = 5.0 and
    gives unambiguous final metadata: kv_len 7 (masked) vs 4 (compact) -> last_page_len 7 / 4.
    """
    tr = _skeleton("manual_zero_qk_0to5", [6], 1, "append_before_query", rng,
                   [_ev(0, [0, 2, 5])], page_ids=[0])
    tr.q[:] = 0.0
    tr.k_init[:] = 0.0
    tr.k_app[:] = 0.0
    tr.v_init[:] = 0.0
    tr.v_init[:, :, 0] = np.asarray([1, 9, 4, 9, 9, 10], np.float32)[:, None]
    tr.v_app[:] = 0.0
    tr.v_app[0, 0, :, 0] = 5.0
    return tr


def case_nonzero_qk(rng: np.random.Generator) -> Trace:
    """Spec 3.3: production-shape, binary16-safe, sensitive to second RoPE and strided GQA."""
    tr = _skeleton("nonzero_qk_rope_gqa_rescaled", [4], 1, "query_before_append", rng,
                   [_ev(0, [0, 2])], page_ids=[0])
    tr.q[:] = 0.0
    tr.q[0, 0, :, 0] = 4.0
    k = np.zeros((4, HKV, D), np.float32)
    v = np.zeros((4, HKV, D), np.float32)
    g = np.arange(1, HKV + 1, dtype=np.float32)
    k[1, :, 0], v[1, :, 0] = 16.0, 64.0
    k[2, :, 0] = 4.0
    k[3, :, 0], v[3, :, 0] = 16.0, -64.0
    v[0, :, 1] = 0.25 * g
    v[2, :, 0] = 0.5 * g
    v[2, :, 1] = 0.25 * g
    tr.k_init, tr.v_init = k, v
    tr.k_app[:] = 0.0
    tr.v_app[:] = 0.0
    tr.fault_cases = ("rope", "gqa_strided")
    return tr


def case_permuted_pages(rng: np.random.Generator) -> Trace:
    """Permuted physical pages; every (plane, phys_page, offset, head) carries a unique sentinel."""
    L = [40, 20]
    page_ids = [3, 1, 5, 0, 4]  # seq0: logical pages 0,1,2 -> 3,1,5; seq1: 0,1 -> 0,4
    tr = _skeleton("permuted_pages_sentinels", L, 4, "append_before_query", rng,
                   [_ev(0, [3, 14, 15, 16, 17, 30, 33, 39], [0, 7, 15, 16, 19])],
                   page_ids=page_ids, scale_qk=0.25, scale_v=0.25)
    sp = np.concatenate([[0], np.cumsum(L)])
    pp = np.concatenate([[0], np.cumsum([(l + P - 1) // P for l in L])])
    for b, l in enumerate(L):
        for tok in range(l):
            row = sp[b] + tok
            phys = page_ids[pp[b] + tok // P]
            off = tok % P
            for h in range(HKV):
                tr.v_init[row, h, :4] = [phys + 1, off + 1, h + 1, 1.0]
                tr.k_init[row, h, :4] = [(phys + 1) / 64, (off + 1) / 64, (h + 1) / 64, -1 / 64]
    return tr


def case_partial_last_page(rng: np.random.Generator) -> Trace:
    """L_orig mod 16 in {5,1,7,15}, L_kept mod 16 in {3,1,7,15} (spec's 37/19 plus 1/7/15 cover)."""
    L, kept = [37, 33, 39, 47], [19, 17, 7, 31]
    ev = _ev(0, *[_scattered(rng, l, k) for l, k in zip(L, kept)])
    return _skeleton("partial_last_page", L, 3, "append_before_query", rng, [ev])


def case_unequal_batch(rng: np.random.Generator) -> Trace:
    """B=4 ragged, non-multiple-of-8 lengths; destination pages must be per-request."""
    L, kept = [17, 33, 64, 19], [5, 16, 21, 1]
    ev = _ev(0, *[_scattered(rng, l, k) for l, k in zip(L, kept)])
    return _skeleton("unequal_batch_non_mult8_ragged_dst", L, 4, "append_before_query", rng, [ev])


def case_empty_transition(rng: np.random.Generator) -> Trace:
    """query_before_append: seq0 has 0 survivors (step1 -> zero row, step2 -> exactly V of the
    token appended at step 1); seq1 keeps 12 survivors throughout (mixed batch)."""
    ev = _ev(0, [], _scattered(rng, 20, 12))
    return _skeleton("empty_survivor_observation_transition", [5, 20], 3, "query_before_append", rng, [ev])


def case_append_crossing(rng: np.random.Generator) -> Trace:
    """H=8 appends: compact 12->20 and 10->18 cross 16; masked 28->36, 45->53 cross 32, 48."""
    L, kept = [28, 45], [12, 10]
    ev = _ev(0, *[_scattered(rng, l, k) for l, k in zip(L, kept)])
    return _skeleton("append_crossing_page_h8", L, 8, "append_before_query", rng, [ev])


def case_repeated_eviction(rng: np.random.Generator) -> Trace:
    """evict -> append x3 -> evict -> append x3.  Positions are token_id+100 so token_id,
    logical_pos, compact slot, masked slot and page all differ in round 2 (e.g. token 33:
    logical_pos 133, compact slot 1 / page 0, masked slot 33 / page 2)."""
    evs = [
        _ev(0, [0, 2, 5, 17, 20, 33, 34, 39], [1, 4, 16, 18]),
        _ev(3, [5, 33, 39, 41], [4, 18, 19, 20]),
    ]
    return _skeleton("repeated_eviction_2rounds_divergent_coords", [40, 19], 6, "append_before_query",
                     rng, evs, pos_offset=100)


def case_negative_faults(rng: np.random.Generator) -> Trace:
    """Random Q/K/V; a second RoPE or a strided GQA mapping MUST break tolerance."""
    L = [24, 37]
    ev = _ev(0, _scattered(rng, 24, 12), _scattered(rng, 37, 18))
    tr = _skeleton("negative_fault_injections", L, 4, "append_before_query", rng, [ev])
    tr.fault_cases = ("rope", "gqa_strided")
    return tr


CASES: List[CaseSpec] = [
    CaseSpec("manual_zero_qk_0to5", "spec 3.2 manual worked example", case_manual_zero_qk),
    CaseSpec("nonzero_qk_rope_gqa_rescaled", "spec 3.3 binary16-safe diagnostic", case_nonzero_qk),
    CaseSpec("permuted_pages_sentinels", "permuted pages + sentinels", case_permuted_pages),
    CaseSpec("partial_last_page", "partial last page", case_partial_last_page),
    CaseSpec("unequal_batch_non_mult8_ragged_dst", "ragged B=4 destination padding", case_unequal_batch),
    CaseSpec("empty_survivor_observation_transition", "0 -> 1 visible transition", case_empty_transition),
    CaseSpec("append_crossing_page_h8", "appends crossing page boundaries", case_append_crossing),
    CaseSpec("repeated_eviction_2rounds_divergent_coords", "two eviction rounds", case_repeated_eviction),
    CaseSpec("negative_fault_injections", "RoPE / GQA faults must fail", case_negative_faults),
]


def build_pilot_traces(seed: int = SEED, dtypes: Sequence[str] = ("bfloat16", "float16")) -> Dict[str, Trace]:
    """Return ``{prefix: Trace}`` with o_ref and expected metadata attached, validated."""
    out: Dict[str, Trace] = {}
    for idx, spec in enumerate(CASES):
        for dtype in dtypes:
            rng = np.random.default_rng([seed, idx])  # identical payload across dtypes
            tr = spec.build(rng)
            for key in PAYLOAD_KEYS:  # bf16-grid values are exact in float16 storage
                arr = getattr(tr, key)
                if not is_exact_in_half_dtypes(arr):
                    raise AssertionError(f"{spec.name}.{key} is not exact in fp16/bf16")
                setattr(tr, key, arr.astype(np.float16))
            tag = DTYPE_TAGS[dtype]
            tr.dtype = dtype
            tr.trace_id = f"{FIXTURE_VERSION}.{spec.name}.{tag}"
            tr.meta.update(
                case=spec.name, description=spec.description, fixture_version=FIXTURE_VERSION,
                family_id=f"{FIXTURE_VERSION}.{spec.name}", rng_seed=seed, trace_source="synthetic",
                eviction_pattern="fixture", horizon_grid_H=[tr.max_steps],
            )
            validate_trace(tr)
            attach_oracle(tr)
            if tr.fault_cases:
                sens = fault_sensitivity(tr, tr.o_ref)
                tr.meta["fault_tolerance_excess"] = {k: round(v, 3) for k, v in sens.items()}
            out[f"{spec.name}.{tag}/"] = tr
    return out
