"""Impl-A self-check builders for the 9 frozen pilot cases (spec Section 6.1).

These mirror ``fixtures/pilot_tiny_v1.npz`` (owned by Impl-B) so Impl-A can
validate the GPU arms before Impl-B's goldens are signed off.  They are also
exported (``scripts/export_impl_a_fixtures.py``) as a concrete example of the
proposed npz layout.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from replay_trace import EvictionEvent, ReplayTrace, torch_dtype

P = 16
HQ, HK, D = 32, 8, 128


def make_trace(name: str, L_orig: Sequence[int], events: List[EvictionEvent], max_steps: int, *,
               dtype: str = "float16", observation_order: str = "append_before_query",
               k_init=None, v_init=None, q=None, k_app=None, v_app=None,
               logical_pos_init=None, init_page_ids=None, q_logical_pos=None, app_logical_pos=None,
               seed: int = 0, scale: float = 0.5, device: str = "cpu", Hq: int = HQ, Hk: int = HK,
               d: int = D, meta: Optional[Dict] = None) -> ReplayTrace:
    rng = np.random.default_rng(seed)
    B, N = len(L_orig), int(sum(L_orig))
    dt = torch_dtype(dtype)

    def rnd(*shape):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def T(x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32)).to(dt).to(device)

    k_init = rnd(N, Hk, d) if k_init is None else k_init
    v_init = rnd(N, Hk, d) if v_init is None else v_init
    q = rnd(max_steps, B, Hq, d) if q is None else q
    k_app = rnd(max_steps, B, Hk, d) if k_app is None else k_app
    v_app = rnd(max_steps, B, Hk, d) if v_app is None else v_app
    if logical_pos_init is None:
        logical_pos_init = np.concatenate([np.arange(L) for L in L_orig]) if N else np.zeros(0)
    n_pages = sum((L + P - 1) // P for L in L_orig)
    if init_page_ids is None:
        init_page_ids = np.arange(n_pages)
    ip = np.concatenate([[0], np.cumsum(L_orig)])
    if app_logical_pos is None:
        last = [int(logical_pos_init[ip[b + 1] - 1]) + 1 if L_orig[b] else 0 for b in range(B)]
        app_logical_pos = np.stack([np.asarray(last) + s for s in range(max_steps)])
    if q_logical_pos is None:
        q_logical_pos = np.asarray(app_logical_pos).copy()
    return ReplayTrace(
        trace_id=f"impl_a_selfcheck_{name}_{dtype}", trace_sha256="0" * 64, split="dev", dtype=dtype,
        page_size=P, num_qo_heads=Hq, num_kv_heads=Hk, head_dim=d, observation_order=observation_order,
        L_orig=list(L_orig), k_init=T(k_init), v_init=T(v_init),
        logical_pos_init=np.asarray(logical_pos_init, dtype=np.int32),
        init_page_ids=np.asarray(init_page_ids, dtype=np.int32), q=T(q), k_app=T(k_app), v_app=T(v_app),
        q_logical_pos=np.asarray(q_logical_pos, dtype=np.int32),
        app_logical_pos=np.asarray(app_logical_pos, dtype=np.int32), events=events, meta=dict(meta or {}),
    )


def ev(after_step: int, *ids) -> EvictionEvent:
    return EvictionEvent(after_step, [np.asarray(x, dtype=np.int32) for x in ids])


# --------------------------------------------------------------------- cases
def manual_zero_qk_0to5(dtype="float16", **kw) -> ReplayTrace:
    """Spec 3.2: Q=K=0, V ch0 = [1,9,4,9,9,10], survivors [0,2,5], q_pos=5 -> O = 5.0."""
    v = np.zeros((6, HK, D), np.float32)
    v[:, :, 0] = np.array([1, 9, 4, 9, 9, 10], np.float32)[:, None]
    z = np.zeros
    return make_trace("manual_zero_qk_0to5", [6], [ev(0, [0, 2, 5])], 1, dtype=dtype,
                      observation_order="query_before_append", k_init=z((6, HK, D)), v_init=v,
                      q=z((1, 1, HQ, D)), k_app=z((1, 1, HK, D)), v_app=z((1, 1, HK, D)),
                      q_logical_pos=[[5]], app_logical_pos=[[6]], **kw)


def nonzero_qk_rope_gqa_rescaled(dtype="float16", **kw) -> ReplayTrace:
    """Spec 3.3: binary16-safe non-zero Q/K fixture with poisoned evicted slots."""
    k = np.zeros((4, HK, D), np.float32)
    v = np.zeros((4, HK, D), np.float32)
    g = np.arange(1, HK + 1, dtype=np.float32)
    k[1, :, 0], v[1, :, 0] = 16.0, 64.0  # evicted poison
    k[2, :, 0] = 4.0
    k[3, :, 0], v[3, :, 0] = 16.0, -64.0  # evicted poison
    v[0, :, 1] = 0.25 * g
    v[2, :, 0], v[2, :, 1] = 0.5 * g, 0.25 * g
    q = np.zeros((1, 1, HQ, D), np.float32)
    q[0, 0, :, 0] = 4.0
    z = np.zeros
    return make_trace("nonzero_qk_rope_gqa_rescaled", [4], [ev(0, [0, 2])], 1, dtype=dtype,
                      observation_order="query_before_append", k_init=k, v_init=v, q=q,
                      k_app=z((1, 1, HK, D)), v_app=z((1, 1, HK, D)), q_logical_pos=[[3]],
                      app_logical_pos=[[4]], **kw)


def nonzero_qk_expected() -> np.ndarray:
    """Closed-form O_ref [H_q, d] for `nonzero_qk_rope_gqa_rescaled` (spec 3.3)."""
    p2 = 1.0 / (1.0 + np.exp(-np.sqrt(2.0)))
    o = np.zeros((HQ, D))
    for h in range(HQ):
        gg = h // 4 + 1
        o[h, 0] = 0.5 * gg * p2
        o[h, 1] = 0.25 * gg
    return o


def sentinel_kv(L: int, page_ids: np.ndarray) -> tuple:
    """Unique fp16/bf16-exact integer sentinels per (plane, phys_page, slot_offset, head)."""
    k = np.zeros((L, HK, D), np.float32)
    v = np.zeros((L, HK, D), np.float32)
    for t in range(L):
        page, off = int(page_ids[t // P]), t % P
        for h in range(HK):
            code = (page * P + off) * HK + h  # exact in fp16 (< 2048); bf16 rounds, but deterministically
            k[t, h, :] = code
            v[t, h, :] = -code
            k[t, h, 1] = 1.0 + h  # keep non-constant rows
    return k, v


def permuted_pages_sentinels(dtype="float16", **kw) -> ReplayTrace:
    """>= 2 permuted pages (logical 0->phys 2, 1->phys 1, 2->phys 0) with sentinels; survivors span pages."""
    L = 40
    pages = np.array([2, 1, 0])
    k, v = sentinel_kv(L, pages)
    q = np.random.default_rng(3).standard_normal((4, 1, HQ, D)).astype(np.float32) * 1e-3
    surv = [0, 3, 15, 16, 17, 31, 32, 39]
    return make_trace("permuted_pages_sentinels", [L], [ev(0, surv)], 4, dtype=dtype, k_init=k, v_init=v,
                      q=q, init_page_ids=pages, **kw)


def partial_last_page(dtype="float16", L_orig: int = 37, L_kept: int = 19, **kw) -> ReplayTrace:
    """Partial last page.  Default (37, 19) is spec Section 6.1 item 4; spec Section 3.4 additionally
    asks for residues {1, 7, 15} -- covered by `PARTIAL_PAGE_VARIANTS` in the tests."""
    rng = np.random.default_rng(4 + L_orig)
    surv = np.sort(rng.choice(L_orig, L_kept, replace=False))
    n_pages = (L_orig + P - 1) // P
    return make_trace(f"partial_last_page_{L_orig}_{L_kept}", [L_orig], [ev(0, surv)], 4, dtype=dtype,
                      seed=4, init_page_ids=rng.permutation(n_pages), **kw)


# (L_orig, L_kept) with L % 16 in {1, 7, 15} for both lengths (spec Section 3.4).
PARTIAL_PAGE_VARIANTS = [(33, 17), (39, 23), (47, 31), (49, 15), (55, 1)]


def unequal_batch_non_mult8_ragged_dst(dtype="float16", **kw) -> ReplayTrace:
    """B=4, L_orig=[17,33,64,19], L_kept=[5,16,21,1]; ragged destination pages + append reserve."""
    rng = np.random.default_rng(5)
    L, K = [17, 33, 64, 19], [5, 16, 21, 1]
    surv = [np.sort(rng.choice(l, k, replace=False)) for l, k in zip(L, K)]
    n_pages = sum((l + P - 1) // P for l in L)
    return make_trace("unequal_batch_non_mult8_ragged_dst", L, [ev(0, *surv)], 8, dtype=dtype, seed=5,
                      init_page_ids=rng.permutation(n_pages), **kw)


def empty_survivor_observation_transition(dtype="float16", observation_order="query_before_append",
                                          **kw) -> ReplayTrace:
    """seq 0: 0 survivors -> (query_before_append) step0 empty row, step1 exactly V of its first append;
    seq 1: 12 survivors throughout."""
    rng = np.random.default_rng(6)
    surv1 = np.sort(rng.choice(20, 12, replace=False))
    return make_trace("empty_survivor_observation_transition", [8, 20], [ev(0, [], surv1)], 3, dtype=dtype,
                      seed=6, observation_order=observation_order, **kw)


def append_crossing_page_h8(dtype="float16", **kw) -> ReplayTrace:
    """H=8 appends crossing a 16-token page boundary in both arms (compact 10->18, masked 13->21)."""
    surv = [0, 1, 2, 4, 6, 7, 8, 10, 11, 12]
    return make_trace("append_crossing_page_h8", [13], [ev(0, surv)], 8, dtype=dtype, seed=7, **kw)


def repeated_eviction_2rounds_divergent_coords(dtype="float16", **kw) -> ReplayTrace:
    """evict_1 -> 3 appends -> evict_2 -> 4 appends; token_id, logical_pos, slot and page all differ.

    logical_pos = token_id + 100 (as if a 100-token prefix had been dropped upstream).
    After round 1 token 33 lives at compact slot 5 (page 0) vs masked slot 33 (logical page 2);
    appended token 41 at compact slot 8 vs masked slot 41.
    """
    L = 40
    pages = np.array([2, 0, 1])
    r1 = [0, 2, 5, 17, 20, 33, 39]
    r2 = [5, 33, 41]
    lp = np.arange(L) + 100
    return make_trace("repeated_eviction_2rounds_divergent_coords", [L], [ev(0, r1), ev(3, r2)], 7,
                      dtype=dtype, seed=8, logical_pos_init=lp, init_page_ids=pages, **kw)


POSITIVE_CASES = {
    "manual_zero_qk_0to5": manual_zero_qk_0to5,
    "nonzero_qk_rope_gqa_rescaled": nonzero_qk_rope_gqa_rescaled,
    "permuted_pages_sentinels": permuted_pages_sentinels,
    "partial_last_page": partial_last_page,
    "unequal_batch_non_mult8_ragged_dst": unequal_batch_non_mult8_ragged_dst,
    "empty_survivor_observation_transition": empty_survivor_observation_transition,
    "append_crossing_page_h8": append_crossing_page_h8,
    "repeated_eviction_2rounds_divergent_coords": repeated_eviction_2rounds_divergent_coords,
}


# ------------------------------------------------------------------- export
def _expected_last_page_len(tr: ReplayTrace, arm: str) -> np.ndarray:
    """Per-arm expected last_page_len after max_steps, from trace semantics only (no arm code)."""
    H = tr.max_steps
    last = tr.events[-1]
    kv = []
    for b in range(tr.B):
        if arm == "masked":
            kv.append(tr.L_orig[b] + H)
        else:
            kv.append(len(last.survivor_token_ids[b]) + (H - last.after_step))
    kv = np.asarray(kv, dtype=np.int64)
    npg = (kv + P - 1) // P
    return np.where(kv > 0, kv - (npg - 1) * P, 0).astype(np.int64)


def export_selfcheck_npz(path, dtypes=("float16", "bfloat16")) -> List[str]:
    """Write all positive cases in the proposed pilot npz layout (with fp64 o_ref goldens).

    These goldens come from Impl-A's semantic reference (tests/reference_fp64.py), NOT the
    independent Impl-B oracle -- the file is a format example and a loader round-trip check.
    """
    from reference_fp64 import reference_outputs
    from replay_trace import save_npz_trace

    keyed: Dict[str, np.ndarray] = {}
    cases = []
    for name, fn in POSITIVE_CASES.items():
        for dt in dtypes:
            prefix = f"{name}__{dt}/"
            tr = fn(dtype=dt)
            tr.o_ref = reference_outputs(tr, tr.max_steps)
            extra = {f"expected_last_page_len_{arm}": _expected_last_page_len(tr, arm) for arm in ("compact", "masked")}
            if name == "nonzero_qk_rope_gqa_rescaled":
                extra["fault_cases"] = np.array(["rope", "gqa_strided"])
            keyed.update(save_npz_trace(tr, None, prefix=prefix, extra=extra))
            cases.append(prefix)
    keyed["cases"] = np.array(cases)
    np.savez(path, **keyed)
    return cases
