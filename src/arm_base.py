"""Shared machinery for the Compact and Masked replay arms + the segment driver.

Design summary (details in docs/impl-a-runtime.md)
-------------------------------------------------
* **Tuple NHD pools.**  Each arm owns ``(k_pool, v_pool)`` of shape
  ``[n_pages, P, H_kv, d]``; ``pool.view(-1, H_kv, d)`` is a zero-copy flat view
  indexed by ``phys = page_id * P + slot_in_page`` (spec Section 2.6).
* **Deterministic layout plan.**  The horizon ``H`` is known (spec Section 1.1),
  so every page assignment (initial permuted pages, append pages, per-epoch
  compacted destination pages) is planned host-side in ``__init__`` and its
  small index tensors are uploaded once, *outside* the timed segment.  Only
  the data-dependent work is timed (token-id resolution, payload copy, mask
  build, plan, attention).
* **Epochs.**  An eviction event starts a new epoch.  Compact allocates a
  fresh destination pool per epoch (out-of-place; the source pool is released
  after the copy, reproducing the ``M_old + M_new`` peak).  Masked keeps one
  pool sized for ``L_orig + H`` (append capacity reserved up front).
* **Per-arm token maps (Rule 1).**  Each arm keeps GPU ``token_to_slot``,
  ``slot_token`` and ``slot_logpos`` maps of shape ``[B, cap]``.  Survivors are
  always resolved ``(b, token_id) -> current_slot`` through the arm's own map.
  Map entries for appended tokens are written lazily at the next eviction
  (they are deterministic), so the per-step append is exactly two
  ``index_copy_`` kernels (K and V) in both arms.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import contracts as C
from attn_common import PagedAttention, PagedMeta, SegmentTimer, build_paged_meta
from replay_trace import ReplayTrace

ALLOWED_POISON = ("zero", "nan", "none")


@dataclass
class _EventTensors:
    surv_ids: torch.Tensor  # [N_kept] int64 token ids (flattened over b)
    surv_seq: torch.Tensor  # [N_kept] int64 sequence index
    surv_rank: torch.Tensor  # [N_kept] int64 destination slot (rank within its sequence)
    counts: np.ndarray  # [B] host survivor counts
    offsets: np.ndarray  # [B+1] host offsets into the flattened arrays
    # Lazily materialised map entries for tokens appended in the previous epoch.
    app_seq: Optional[torch.Tensor] = None
    app_tok: Optional[torch.Tensor] = None
    app_slot: Optional[torch.Tensor] = None
    app_logpos: Optional[torch.Tensor] = None


@dataclass
class Epoch:
    start_step: int
    end_step: int  # exclusive
    start_len: np.ndarray  # [B] kv slots at epoch start
    page_tables: List[np.ndarray]  # per sequence, physical page ids (capacity for the epoch)
    n_pool_pages: int


class ReplayArm:
    """Base class; subclasses implement `apply_event`, `refresh`, and pool epochs."""

    name = "base"

    def __init__(self, trace: ReplayTrace, attn: PagedAttention, H: int, *, poison: str = "zero",
                 validate: bool = False, timer: Optional[SegmentTimer] = None,
                 layers_per_plan: int = 1, l2_flush_mib: float = 0.0):
        if H < 1 or H > trace.max_steps:
            raise ValueError(f"H={H} outside [1, max_steps={trace.max_steps}]")
        if poison not in ALLOWED_POISON:
            raise ValueError(f"poison must be one of {ALLOWED_POISON}")
        if int(layers_per_plan) < 1:
            raise ValueError(f"layers_per_plan must be >= 1, got {layers_per_plan}")
        if float(l2_flush_mib) < 0.0:
            raise ValueError(f"l2_flush_mib must be >= 0, got {l2_flush_mib}")
        self.trace, self.attn, self.H = trace, attn, int(H)
        self.device = attn.device
        self.P = trace.page_size
        self.B = trace.B
        self.Hk, self.d = trace.num_kv_heads, trace.head_dim
        self.dt = trace.torch_dtype
        self.poison = poison
        self.validate = validate
        self.timer = timer if timer is not None else SegmentTimer(enabled=False)
        self.layers_per_plan = int(layers_per_plan)
        self.l2_flush_mib = float(l2_flush_mib)
        self.pool_ring_size = 1
        self._pools: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self.events = [i for i, ev in enumerate(trace.events) if ev.after_step < self.H]
        if not self.events:
            raise ValueError("no eviction event inside the horizon")
        # Max token ids / slots per sequence, rounded up to a multiple of 8 (row bit-packing).
        self.cap = int(-(-max(L + self.H for L in trace.L_orig) // 8) * 8)
        self.out = torch.zeros(self.H, self.B, trace.num_qo_heads, self.d, dtype=self.dt, device=self.device)
        self.empty_query_steps = 0  # count of (step, seq) queries short-circuited to 0

        # Host state
        self.kv_len = np.asarray(trace.L_orig, dtype=np.int64).copy()
        self.visible = self.kv_len.copy()
        self.page_tables: List[np.ndarray] = []
        self._just_evented = False
        self._meta_cache: Dict[tuple, tuple] = {}
        self._meta_cache_tables: Optional[List[np.ndarray]] = None

        self._ev = {e: self._event_tensors(e) for e in self.events}
        self._init_maps()

    # ----------------------------------------------------------- layout planning
    def _initial_layout(self, extra_steps: int) -> Tuple[List[np.ndarray], int]:
        """Trace's (possibly permuted) initial pages + consecutive append pages after them."""
        tr, P = self.trace, self.P
        nxt = int(tr.init_page_ids.max()) + 1 if tr.init_page_ids.size else 0
        tables = []
        for b, L in enumerate(tr.L_orig):
            base = tr.init_pages_of(b).astype(np.int64)
            need = (L + extra_steps + P - 1) // P - len(base)
            extra = np.arange(nxt, nxt + need, dtype=np.int64)
            nxt += need
            tables.append(np.concatenate([base, extra]))
        return tables, nxt

    @staticmethod
    def _consecutive_layout(caps: Sequence[int], P: int, order: str = "consecutive",
                            seed: int = 0) -> Tuple[List[np.ndarray], int]:
        """Per-request consecutive whole-page allocation (ragged; spec Section 2.6 Rule 2)."""
        n = [(int(c) + P - 1) // P for c in caps]
        total = int(sum(n))
        ids = np.arange(total, dtype=np.int64)
        if order == "permuted":
            ids = np.random.default_rng(seed).permutation(total).astype(np.int64)
        elif order != "consecutive":
            raise ValueError(f"unknown dst page order {order!r}")
        off = np.concatenate([[0], np.cumsum(n)]).astype(np.int64)
        return [ids[off[b] : off[b + 1]] for b in range(len(caps))], total

    def _epoch_bounds(self) -> List[Tuple[int, int, Optional[int]]]:
        """(start, end, event_idx) for each epoch inside [0, H); event_idx None = pre-eviction."""
        starts = [self.trace.events[e].after_step for e in self.events]
        bounds = [(0, starts[0], None)]  # pre-eviction epoch (zero-length when the first event is at step 0)
        for i, e in enumerate(self.events):
            end = starts[i + 1] if i + 1 < len(starts) else self.H
            bounds.append((starts[i], end, e))
        return bounds

    @staticmethod
    def _phys(table: np.ndarray, slot: np.ndarray, P: int) -> np.ndarray:
        return table[slot // P] * P + slot % P

    def _append_phys(self, epochs: List[Epoch]) -> torch.Tensor:
        """[H, B] physical slot of the token appended at each step, per the epoch plan."""
        out = np.zeros((self.H, self.B), dtype=np.int64)
        for ep in epochs:
            for s in range(ep.start_step, ep.end_step):
                for b in range(self.B):
                    slot = np.array([ep.start_len[b] + (s - ep.start_step)])
                    out[s, b] = self._phys(ep.page_tables[b], slot, self.P)[0]
        return torch.from_numpy(out).to(self.device)

    def _new_pool(self, n_pages: int) -> Tuple[torch.Tensor, torch.Tensor]:
        shape = (max(n_pages, 1), self.P, self.Hk, self.d)
        if self.poison == "zero":
            k, v = torch.zeros(shape, dtype=self.dt, device=self.device), torch.zeros(shape, dtype=self.dt, device=self.device)
        elif self.poison == "nan":
            k = torch.full(shape, float("nan"), dtype=self.dt, device=self.device)
            v = torch.full(shape, float("nan"), dtype=self.dt, device=self.device)
        else:
            k, v = torch.empty(shape, dtype=self.dt, device=self.device), torch.empty(shape, dtype=self.dt, device=self.device)
        return k, v

    def _pool_bytes(self, n_pages: int) -> int:
        elem_bytes = torch.finfo(self.dt).bits // 8
        return max(int(n_pages), 1) * self.P * self.Hk * self.d * 2 * elem_bytes

    def _init_pool_ring(self, n_pages: int, tables: List[np.ndarray], ring_size: int) -> None:
        """Allocate ``ring_size`` identical initial pools (untimed setup) and load payload."""
        self.pool_ring_size = int(ring_size)
        k0, v0 = self._new_pool(n_pages)
        self._load_initial_payload(k0, v0, tables)
        pools = [(k0, v0)]
        for _ in range(1, self.pool_ring_size):
            kc, vc = self._new_pool(n_pages)
            kc.copy_(k0)
            vc.copy_(v0)
            pools.append((kc, vc))
        self._pools = pools
        self.k_pool, self.v_pool = pools[0]

    def _load_initial_payload(self, k_pool: torch.Tensor, v_pool: torch.Tensor, tables: List[np.ndarray]) -> None:
        """Copy token-ordered initial K/V into the (permuted) initial pages (untimed setup)."""
        tr = self.trace
        phys = np.concatenate([
            self._phys(tables[b], np.arange(L, dtype=np.int64), self.P) for b, L in enumerate(tr.L_orig)
        ]) if sum(tr.L_orig) else np.zeros(0, np.int64)
        idx = torch.from_numpy(phys).to(self.device)
        kf, vf = k_pool.view(-1, self.Hk, self.d), v_pool.view(-1, self.Hk, self.d)
        kf.index_copy_(0, idx, tr.k_init.to(self.device, non_blocking=True))
        vf.index_copy_(0, idx, tr.v_init.to(self.device, non_blocking=True))

    # -------------------------------------------------------------- token maps
    def _event_tensors(self, e: int) -> _EventTensors:
        ev = self.trace.events[e]
        counts = np.array(ev.counts(), dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
        ids = np.concatenate([np.asarray(s, np.int64) for s in ev.survivor_token_ids]) if counts.sum() else np.zeros(0, np.int64)
        seq = np.repeat(np.arange(self.B, dtype=np.int64), counts)
        rank = np.concatenate([np.arange(c, dtype=np.int64) for c in counts]) if counts.sum() else np.zeros(0, np.int64)
        to = lambda a: torch.from_numpy(a).to(self.device)  # noqa: E731
        return _EventTensors(surv_ids=to(ids), surv_seq=to(seq), surv_rank=to(rank), counts=counts, offsets=offsets)

    def _attach_append_map_updates(self, epochs: List[Epoch]) -> None:
        """For events >= 1: map entries (seq, token, slot, logpos) of tokens appended in the prior epoch."""
        tr = self.trace
        by_end = {ep.end_step: ep for ep in epochs}
        for e in self.events:
            step = tr.events[e].after_step
            prev = by_end.get(step)
            if prev is None or prev.end_step == prev.start_step:
                continue
            seq, tok, slot, lp = [], [], [], []
            for s in range(prev.start_step, prev.end_step):
                for b in range(self.B):
                    seq.append(b)
                    tok.append(tr.L_orig[b] + s)
                    slot.append(prev.start_len[b] + (s - prev.start_step))
                    lp.append(int(tr.app_logical_pos[s, b]))
            to = lambda a: torch.tensor(a, dtype=torch.int64, device=self.device)  # noqa: E731
            et = self._ev[e]
            et.app_seq, et.app_tok, et.app_slot, et.app_logpos = to(seq), to(tok), to(slot), to(lp)

    def _init_maps(self) -> None:
        tr, B, cap = self.trace, self.B, self.cap
        t2s = np.full((B, cap), -1, dtype=np.int64)
        s2t = np.full((B, cap), -1, dtype=np.int64)
        lpos = np.full((B, cap), np.iinfo(np.int32).max, dtype=np.int64)
        ip = tr.seq_indptr()
        for b, L in enumerate(tr.L_orig):
            t2s[b, :L] = np.arange(L)
            s2t[b, :L] = np.arange(L)
            lpos[b, :L] = tr.logical_pos_init[ip[b] : ip[b + 1]]
        self.token_to_slot = torch.from_numpy(t2s).to(self.device)
        self.slot_token = torch.from_numpy(s2t).to(self.device)
        self.slot_logpos = torch.from_numpy(lpos).to(self.device)
        self.q_logpos = torch.from_numpy(tr.q_logical_pos[: self.H].astype(np.int64)).to(self.device)

    def _materialize_append_maps(self, et: _EventTensors) -> None:
        if et.app_seq is None:
            return
        self.token_to_slot[et.app_seq, et.app_tok] = et.app_slot
        self.slot_token[et.app_seq, et.app_slot] = et.app_tok
        self.slot_logpos[et.app_seq, et.app_slot] = et.app_logpos

    def _resolve_slots(self, et: _EventTensors) -> torch.Tensor:
        """Rule 1: (b, token_id) -> current_slot through this arm's own live map."""
        return self.token_to_slot[et.surv_seq, et.surv_ids]

    # ---------------------------------------------------------------- per step
    def append(self, s: int) -> None:
        """Write the step-s token of every sequence at its planned physical slot (2 kernels/layer)."""
        with self.timer.gpu("append", s):
            idx = self._app_phys[s]
            k_row, v_row = self.trace.k_app[s], self.trace.v_app[s]
            pools = self._pools
            k_ring = len(pools)
            for layer in range(self.layers_per_plan):
                kp, vp = pools[layer % k_ring]
                kp.view(-1, self.Hk, self.d).index_copy_(0, idx, k_row)
                vp.view(-1, self.Hk, self.d).index_copy_(0, idx, v_row)
        self.kv_len += 1
        self.visible += 1

    def attend(self, s: int) -> None:
        n_empty = int(self.B - np.count_nonzero(self.visible))
        self.empty_query_steps += n_empty
        with self.timer.gpu("attn", s):
            q_s, out_s = self.trace.q[s], self.out[s]
            pools = self._pools
            k_ring = len(pools)
            for layer in range(self.layers_per_plan):
                self.attn.run(q_s, pools[layer % k_ring], out_s)

    def _plan(self, s: int, init: bool, custom_mask=None, packed_custom_mask=None) -> PagedMeta:
        with self.timer.host("init_plan" if init else "replan", s):
            if self._meta_cache_tables is not self.page_tables:  # new epoch -> new page tables
                self._meta_cache, self._meta_cache_tables = {}, self.page_tables
            meta = build_paged_meta(self.page_tables, self.kv_len, self.visible, self.P, self._meta_cache)
            self.attn.plan(meta, custom_mask=custom_mask, packed_custom_mask=packed_custom_mask)
        self.last_meta = meta
        return meta

    @property
    def k_flat(self) -> torch.Tensor:
        return self.k_pool.view(-1, self.Hk, self.d)

    @property
    def v_flat(self) -> torch.Tensor:
        return self.v_pool.view(-1, self.Hk, self.d)

    # ------------------------------------------------------- inspection (tests)
    def semantic_view(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Per sequence: (token_ids, logical_pos) of visible slots in slot order (host copies).

        Slots written before the current epoch come from the arm's GPU maps; tokens
        appended during the current epoch (whose map entries are written lazily)
        are reconstructed from the trace.  Synchronizes; inspection only.
        """
        tr, ep = self.trace, self.epochs[self.cur_epoch]
        s2t = self.slot_token.cpu().numpy()
        lpos = self.slot_logpos.cpu().numpy()
        view = []
        for b in range(self.B):
            slots = self.visible_slots(b)
            toks = np.empty(len(slots), dtype=np.int64)
            pos = np.empty(len(slots), dtype=np.int64)
            for i, sl in enumerate(slots):
                if sl < ep.start_len[b]:
                    toks[i], pos[i] = s2t[b, sl], lpos[b, sl]
                else:
                    step = ep.start_step + int(sl - ep.start_len[b])
                    toks[i], pos[i] = tr.L_orig[b] + step, tr.app_logical_pos[step, b]
            view.append((toks, pos))
        return view

    def visible_slots(self, b: int) -> np.ndarray:
        raise NotImplementedError

    def visible_kv(self, b: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """K/V rows of the visible slots of sequence b in slot order (for bit-exact checks)."""
        slots = self.visible_slots(b)
        phys = torch.from_numpy(self._phys(self.page_tables[b], slots.astype(np.int64), self.P)).to(self.device)
        return self.k_flat.index_select(0, phys), self.v_flat.index_select(0, phys)

    def expected_meta_full(self) -> Dict[str, np.ndarray]:
        """Full-batch physical metadata (no empty guard) for per-arm expected-table tests."""
        P = self.P
        npages = (self.kv_len + P - 1) // P
        last = np.where(self.kv_len > 0, self.kv_len - (npages - 1) * P, 0)
        return {"kv_len": self.kv_len.copy(), "num_pages": npages, "last_page_len": last,
                "indptr": np.concatenate([[0], np.cumsum(npages)])}

    # -------------------------------------------------------- subclass hooks
    def apply_event(self, e: int, s: int) -> None:
        raise NotImplementedError

    def refresh(self, s: int, init: bool) -> None:
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Segment driver
# ---------------------------------------------------------------------------

@dataclass
class Checkpoint:
    H: int
    host_wall_ms: float
    cuda_ms: float
    comps: Dict[str, float]


@dataclass
class SegmentResult:
    arm: str
    checkpoints: Dict[int, Checkpoint] = field(default_factory=dict)
    empty_query_steps: int = 0


def run_segment(arm: ReplayArm, checkpoints: Sequence[int] = ()) -> SegmentResult:
    """Execute one replay segment of ``arm.H`` steps.

    Synchronized host wall-clock (spec Section 5.2): ``synchronize -> perf_counter ->
    segment -> synchronize -> perf_counter``.  For nested horizon prefixes the
    driver synchronizes after every step ``s`` with ``s+1`` in ``checkpoints`` and
    records host wall / CUDA-event time since segment start plus the component
    sums of all steps ``< s+1``.  ``arm.H`` is always a checkpoint.
    """
    tr = arm.trace
    qba = tr.observation_order == "query_before_append"
    ck = sorted(set(int(h) for h in checkpoints if 1 <= h <= arm.H) | {arm.H})
    ck_set = set(ck)
    dev = arm.device
    seg_start = torch.cuda.Event(enable_timing=True)
    marks: Dict[int, Tuple[float, torch.cuda.Event]] = {}

    torch.cuda.synchronize(dev)
    t0 = time.perf_counter()
    seg_start.record()
    for s in range(arm.H):
        e = tr.event_at(s)
        evented = e is not None and e in arm._ev
        if evented:
            arm.apply_event(e, s)
        if qba:
            arm.refresh(s, init=evented)
            arm.attend(s)
            arm.append(s)
        else:
            arm.append(s)
            arm.refresh(s, init=evented)
            arm.attend(s)
        if (s + 1) in ck_set:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            torch.cuda.synchronize(dev)
            marks[s + 1] = ((time.perf_counter() - t0) * 1e3, ev)
    res = SegmentResult(arm=arm.name, empty_query_steps=arm.empty_query_steps)
    for h in ck:
        wall, ev = marks[h]
        res.checkpoints[h] = Checkpoint(H=h, host_wall_ms=wall, cuda_ms=seg_start.elapsed_time(ev),
                                        comps=arm.timer.sums(h))
    return res


COMPONENT_COLUMNS = {
    "index": "t_index_ms",
    "copy": "t_copy_ms",
    "mask_build": "t_mask_build_ms",
    "mask_pack": "t_mask_pack_ms",
    "init_plan": "t_init_plan_ms",
    "append": "t_append_sum_ms",
    "mask_upd": "t_step_mask_upd_sum_ms",
    "replan": "t_replan_sum_ms",
    "attn": "t_attn_cuda_sum_ms",
}
INIT_COMPONENTS = ("index", "copy", "mask_build", "mask_pack", "init_plan")


def components_to_columns(comps: Dict[str, float]) -> Dict[str, float]:
    cols = {c: float(comps.get(k, 0.0)) for k, c in COMPONENT_COLUMNS.items()}
    cols["t_init_maint_total_ms"] = float(sum(comps.get(k, 0.0) for k in INIT_COMPONENTS))
    return cols
