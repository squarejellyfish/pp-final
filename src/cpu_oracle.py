"""Independent float64 CPU attention oracle (Impl-B).

Pure NumPy. Shares no code with Impl-A's GPU adapters: it replays the *semantic* token sets
(immutable token ids + original logical positions) and never builds page tables, masks, or slots
for the attention itself.  Physical slot models are used only to

  * emit per-arm expected metadata (kv_len / last_page_len) for the integration test, and
  * emulate the two mandatory fault injections (forced second RoPE, strided GQA mapping) so a
    fixture can be checked to be *sensitive* to them before it is handed to Impl-A.

Semantics (frozen in ``trace_io``): visibility is evaluated at query time; a sequence with zero
visible tokens yields an all-zero output row (and increments ``empty_query_steps``); one visible
token yields exactly its V vector.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

import contracts as C
from trace_io import Trace, iter_schedule

ARMS = ("compact", "masked")


@dataclass
class SurvivorSnapshot:
    """Exact survivor payload right after an eviction event (``surv_K_ref`` / ``surv_V_ref``)."""

    token_ids: List[np.ndarray]
    logical_pos: List[np.ndarray]
    k: List[np.ndarray]  # per seq [n_b, H_kv, d], original storage dtype (bit-exact reference)
    v: List[np.ndarray]


@dataclass
class OracleResult:
    o_ref: np.ndarray  # [S, B, H_q, d] float64
    visible_counts: np.ndarray  # [S, B] int
    empty_query_steps: np.ndarray  # [B] int
    kv_len_at_query: Dict[str, np.ndarray]  # arm -> [S, B]
    final_kv_len: Dict[str, np.ndarray]  # arm -> [B], after the last step
    survivors: List[SurvivorSnapshot] = field(default_factory=list)


class _SeqState:
    """Alive tokens of one sequence, kept in token order (= relative order of both layouts)."""

    def __init__(self, tr: Trace, b: int):
        sp = tr.seq_indptr()
        L, S = int(tr.L_orig[b]), tr.max_steps
        self.L = L
        lo, hi = int(sp[b]), int(sp[b + 1])
        # Row r of the *_all arrays holds token id r (initial 0..L-1, appended L+t-1).
        self.k_src = np.concatenate([tr.k_init[lo:hi], tr.k_app[:, b]], axis=0)
        self.v_src = np.concatenate([tr.v_init[lo:hi], tr.v_app[:, b]], axis=0)
        self.pos_all = np.concatenate([tr.logical_pos_init[lo:hi], tr.app_logical_pos[:, b]]).astype(np.int64)
        self.S = S
        self.shape = (tr.num_kv_heads, tr.head_dim)
        self.ids = np.empty(L + S, dtype=np.int64)
        self.ids[:L] = np.arange(L)
        self.n = L
        # float64 copies of the alive rows, allocated lazily: before the first eviction the alive
        # set is just token-id rows of k_src, so large traces only ever materialise survivors.
        self.kbuf: Optional[np.ndarray] = None
        self.vbuf: Optional[np.ndarray] = None
        self.n_masked_slots = L  # masked arm never frees slots

    def _materialize(self, cap: int) -> None:
        rows = self.ids[: self.n]
        self.kbuf = np.empty((cap,) + self.shape, dtype=np.float64)
        self.vbuf = np.empty((cap,) + self.shape, dtype=np.float64)
        self.kbuf[: self.n] = self.k_src[rows]
        self.vbuf[: self.n] = self.v_src[rows]

    def append(self, t: int) -> None:
        tid = self.L + t - 1
        self.ids[self.n] = tid
        if self.kbuf is not None:
            self.kbuf[self.n] = self.k_src[tid]
            self.vbuf[self.n] = self.v_src[tid]
        self.n += 1
        self.n_masked_slots += 1

    def evict(self, survivors: np.ndarray) -> None:
        cur = self.ids[: self.n]
        pos = np.searchsorted(cur, survivors)
        if survivors.size and (np.any(pos >= self.n) or np.any(cur[np.minimum(pos, self.n - 1)] != survivors)):
            raise C.ContractError("survivor is not an alive token")
        if self.kbuf is None:
            # remaining appends after this event fit: n_surv + S bounds every later alive count
            self.ids[: survivors.size] = survivors
            self.n = int(survivors.size)
            self._materialize(self.n + self.S)
            return
        sel = pos.astype(np.int64)
        self.kbuf[: sel.size] = self.kbuf[sel]
        self.vbuf[: sel.size] = self.vbuf[sel]
        self.ids[: sel.size] = survivors
        self.n = int(sel.size)

    def visible(self, q_pos: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.kbuf is None:
            self._materialize(self.L + self.S)
        ids = self.ids[: self.n]
        keep = self.pos_all[ids] <= q_pos
        if keep.all():
            return ids, self.kbuf[: self.n], self.vbuf[: self.n]
        return ids[keep], self.kbuf[: self.n][keep], self.vbuf[: self.n][keep]

    def compact_slots(self, ids: np.ndarray) -> np.ndarray:
        """Compact arm: alive tokens occupy slots 0..n-1 in token order."""
        return np.searchsorted(self.ids[: self.n], ids)

    @staticmethod
    def masked_slots(ids: np.ndarray) -> np.ndarray:
        """Masked arm: a token never moves; its slot equals its token id."""
        return ids


def _rope(x: np.ndarray, pos: np.ndarray, theta: float) -> np.ndarray:
    """LLaMA-style rotate-half RoPE on the last axis. x: [n, h, d], pos: [n]."""
    d = x.shape[-1]
    half = d // 2
    inv = theta ** (-np.arange(half, dtype=np.float64) * 2.0 / d)
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


def attend(q: np.ndarray, k: np.ndarray, v: np.ndarray, num_kv_heads: int,
           gqa: str = "contiguous") -> np.ndarray:
    """Exact float64 softmax attention for one query. q: [H_q, d]; k, v: [n, H_kv, d]."""
    hq, d = q.shape
    if k.shape[0] == 0:
        return np.zeros((hq, d), dtype=np.float64)
    q = q.astype(np.float64, copy=False)
    scale = 1.0 / np.sqrt(d)
    if gqa == "contiguous":
        g = hq // num_kv_heads
        qg = q.reshape(num_kv_heads, g, d)
        s = np.einsum("hgd,nhd->hgn", qg, k) * scale
        s -= s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=-1, keepdims=True)
        return np.einsum("hgn,nhd->hgd", p, v).reshape(hq, d)
    if gqa == "strided":  # deliberate fault: kv_head = h_q % H_kv
        kvmap = np.arange(hq) % num_kv_heads
        kq, vq = k[:, kvmap, :], v[:, kvmap, :]
        s = np.einsum("qd,nqd->qn", q, kq) * scale
        s -= s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=-1, keepdims=True)
        return np.einsum("qn,nqd->qd", p, vq)
    raise ValueError(f"unknown gqa mode {gqa!r}")


def run_oracle(tr: Trace, gqa: str = "contiguous", rope_arm: Optional[str] = None,
               rope_theta: float = 1e4, keep_survivors: bool = True) -> OracleResult:
    """Replay ``tr`` on CPU in float64.

    ``gqa="strided"`` and ``rope_arm in ARMS`` are *fault emulations* used only by
    :func:`fault_sensitivity`; the reference output uses the defaults.
    """
    S, B, hq, d = tr.max_steps, tr.B, tr.num_qo_heads, tr.head_dim
    o = np.zeros((S, B, hq, d), dtype=np.float64)
    vis = np.zeros((S, B), dtype=np.int64)
    empty = np.zeros(B, dtype=np.int64)
    kvl = {a: np.zeros((S, B), dtype=np.int64) for a in ARMS}
    final = {a: np.zeros(B, dtype=np.int64) for a in ARMS}
    snap_parts: Dict[int, List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]] = {}
    for b in range(B):  # sequences are independent: replay one at a time to bound memory
        s = _SeqState(tr, b)
        for op, i in iter_schedule(tr):
            if op == "append":
                s.append(i)
            elif op == "evict":
                s.evict(np.asarray(tr.events[i].survivor_token_ids[b], dtype=np.int64))
                if keep_survivors:
                    ids = s.ids[: s.n].copy()
                    snap_parts.setdefault(i, []).append((ids, s.pos_all[ids], s.k_src[ids], s.v_src[ids]))
            else:
                t = i
                kvl["compact"][t - 1, b] = s.n
                kvl["masked"][t - 1, b] = s.n_masked_slots
                ids, k, v = s.visible(int(tr.q_logical_pos[t - 1, b]))
                vis[t - 1, b] = ids.size
                if ids.size == 0:
                    empty[b] += 1
                    continue
                q = tr.q[t - 1, b].astype(np.float64)
                if rope_arm is not None:
                    if rope_arm == "compact":
                        slots, n_slots = s.compact_slots(ids), s.n
                    else:
                        slots, n_slots = s.masked_slots(ids), s.n_masked_slots
                    k = _rope(k, slots, rope_theta)
                    q = _rope(q[None], np.asarray([n_slots - 1]), rope_theta)[0]
                o[t - 1, b] = attend(q, k, v, tr.num_kv_heads, gqa=gqa)
        final["compact"][b] = s.n
        final["masked"][b] = s.n_masked_slots
    snaps = [SurvivorSnapshot(*(list(x) for x in zip(*snap_parts[e]))) for e in sorted(snap_parts)]
    return OracleResult(o, vis, empty, kvl, final, snaps)


def last_page_len(kv_len: np.ndarray, page_size: int) -> np.ndarray:
    kv_len = np.asarray(kv_len, dtype=np.int64)
    return np.where(kv_len > 0, (kv_len - 1) % page_size + 1, 0).astype(np.int32)


def expected_metadata(tr: Trace, res: OracleResult) -> Dict[str, np.ndarray]:
    """Per-arm expected physical metadata (spec 3.4 item 1).

    ``expected_kv_len_<arm>`` is the KV length seen by each query.  ``expected_last_page_len_<arm>``
    describes the state after the last step and is emitted only when it equals the state at the
    final query (``append_before_query``) and every sequence is non-empty, so it is unambiguous.
    """
    out: Dict[str, np.ndarray] = {}
    for a in ARMS:
        out[f"expected_kv_len_{a}"] = res.kv_len_at_query[a].astype(np.int32)
        out[f"expected_num_pages_{a}"] = ((res.kv_len_at_query[a] + tr.page_size - 1) // tr.page_size).astype(np.int32)
    if tr.observation_order == "append_before_query" and all((res.final_kv_len[a] > 0).all() for a in ARMS):
        for a in ARMS:
            out[f"expected_last_page_len_{a}"] = last_page_len(res.final_kv_len[a], tr.page_size)
    return out


def tolerance_excess(o: np.ndarray, ref: np.ndarray, dtype: str) -> float:
    """max(|o-ref| / (atol + rtol*|ref|)); > 1 means np.allclose(o, ref) fails."""
    rtol, atol = C.tolerances_for_dtype(dtype)
    return float(np.max(np.abs(o - ref) / (atol + rtol * np.abs(ref))))


def fault_sensitivity(tr: Trace, ref: Optional[np.ndarray] = None) -> Dict[str, float]:
    """For each fault in ``tr.fault_cases``, the largest tolerance excess over both arms.

    A value > 1 means at least one arm's output under that fault falls outside the dtype
    tolerance of the reference, i.e. the negative test is able to fail as designed.
    """
    if ref is None:
        ref = run_oracle(tr, keep_survivors=False).o_ref
    out: Dict[str, float] = {}
    for f in tr.fault_cases:
        if f == "gqa_strided":
            outs = [run_oracle(tr, gqa="strided", keep_survivors=False).o_ref]
        elif f == "rope":
            outs = [run_oracle(tr, rope_arm=a, keep_survivors=False).o_ref for a in ARMS]
        else:
            raise C.ContractError(f"unknown fault {f!r}")
        out[f] = max(tolerance_excess(x, ref, tr.dtype) for x in outs)
    return out


def attach_oracle(tr: Trace, with_metadata: bool = True) -> OracleResult:
    """Run the oracle and store ``o_ref`` (+ expected metadata) on the trace in place."""
    res = run_oracle(tr)
    tr.o_ref = res.o_ref
    if with_metadata:
        tr.expected.update(expected_metadata(tr, res))
    return res
