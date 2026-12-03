"""Impl-A self-check reference: float64 attention computed from trace *semantics* only.

This is NOT the project's independent oracle (that is Impl-B's ``cpu_oracle``).
It deliberately shares no code with the GPU arms: it never looks at pages,
slots, masks or FlashInfer.  It tracks the visible *token set* per sequence:

* start: tokens ``0 .. L_orig[b]-1``;
* at an event with ``after_step == s``: the cache becomes exactly the survivor ids;
* step ``s``: query (``query_before_append``) then append, or append then query;
* visibility at query time: cached AND ``logical_pos <= q_logical_pos[s, b]``;
* zero visible tokens -> output row is exactly 0.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np


def _payload(tr):
    k0 = tr.k_init.double().cpu().numpy()
    v0 = tr.v_init.double().cpu().numpy()
    ka = tr.k_app.double().cpu().numpy()
    va = tr.v_app.double().cpu().numpy()
    return k0, v0, ka, va


def reference_outputs(tr, H: int, gqa: str = "contiguous") -> np.ndarray:
    """Return O_ref [H, B, H_q, d] float64."""
    B, Hq, Hk, d = tr.B, tr.num_qo_heads, tr.num_kv_heads, tr.head_dim
    G = Hq // Hk
    k0, v0, ka, va = _payload(tr)
    q = tr.q.double().cpu().numpy()
    ip = tr.seq_indptr()
    events = {ev.after_step: ev for ev in tr.events}
    cache: List[List[int]] = [list(range(L)) for L in tr.L_orig]

    def kv(b: int, tok: int):
        L = tr.L_orig[b]
        if tok < L:
            return k0[ip[b] + tok], v0[ip[b] + tok], int(tr.logical_pos_init[ip[b] + tok])
        s = tok - L
        return ka[s, b], va[s, b], int(tr.app_logical_pos[s, b])

    out = np.zeros((H, B, Hq, d), dtype=np.float64)
    qba = tr.observation_order == "query_before_append"
    for s in range(H):
        if s in events:
            ev = events[s]
            for b in range(B):
                ids = [int(x) for x in ev.survivor_token_ids[b]]
                missing = set(ids) - set(cache[b])
                assert not missing, f"survivors {missing} not cached in seq {b} at step {s}"
                cache[b] = ids
        if not qba:
            for b in range(B):
                cache[b].append(tr.L_orig[b] + s)
        for b in range(B):
            qpos = int(tr.q_logical_pos[s, b])
            rows = [kv(b, t) for t in cache[b]]
            rows = [(k, v) for k, v, p in rows if p <= qpos]
            if not rows:
                continue
            K = np.stack([r[0] for r in rows])  # [n, Hk, d]
            V = np.stack([r[1] for r in rows])
            for h in range(Hq):
                hk = h // G if gqa == "contiguous" else h % Hk
                logits = K[:, hk, :] @ q[s, b, h] / math.sqrt(d)
                logits -= logits.max()
                p = np.exp(logits)
                p /= p.sum()
                out[s, b, h] = p @ V[:, hk, :]
        if qba:
            for b in range(B):
                cache[b].append(tr.L_orig[b] + s)
    return out


def expected_visible_tokens(tr, H: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    """(token_ids, logical_pos) cached per sequence after H steps (for semantic checks)."""
    events = {ev.after_step: ev for ev in tr.events}
    cache: List[List[int]] = [list(range(L)) for L in tr.L_orig]
    ip = tr.seq_indptr()
    for s in range(H):
        if s in events:
            cache = [[int(x) for x in ids] for ids in events[s].survivor_token_ids]
        for b in range(tr.B):
            cache[b].append(tr.L_orig[b] + s)
    out = []
    for b in range(tr.B):
        L = tr.L_orig[b]
        pos = [int(tr.logical_pos_init[ip[b] + t]) if t < L else int(tr.app_logical_pos[t - L, b]) for t in cache[b]]
        out.append((np.asarray(cache[b], dtype=np.int64), np.asarray(pos, dtype=np.int64)))
    return out
