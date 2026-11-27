"""Copy (Compact) arm: out-of-place gather of survivors into fresh contiguous pages.

Per eviction event (spec Section 2.6), timed components:

``t_index_ms`` (CUDA events)
    Rule 1 -- resolve ``(b, token_id) -> current_slot`` through this arm's own
    ``token_to_slot`` map; Rule 2 -- translate BOTH source and destination slots
    through their page tables::

        src_phys = src_pages[b, src_slot // P] * P + src_slot % P
        dst_phys = dst_pages[b, dst_slot // P] * P + dst_slot % P   (dst_slot = 0..L_kept[b]-1)

    and rebuild the token/slot/logical-position maps for the compacted layout.
``t_copy_ms`` (CUDA events)
    Payload gather, K then V, using one of:

    * ``index_select`` -- per-request ``torch.index_select(k_src, 0, src_phys_b,
      out=k_dst[p0*P : p0*P + L_kept[b]])``.  Requires each request's destination
      pages to be physically consecutive (asserted at construction).  Zero scratch.
    * ``scatter`` -- ``k_dst[dst_phys] = k_src[src_phys]`` then the same for V.
      Advanced indexing materializes a ``N_kept * H_kv * d`` temporary per plane;
      the K temporary is released before the V gather (sequential scratch).
    * ``scatter_coexist`` -- both temporaries are materialized before either
      write (K and V scratch coexist; memory-model ablation).
    * ``auto`` (default) -- ``index_select`` when every request is consecutive,
      else ``scatter``.

    The destination pool of the first event is preallocated at construction
    (spec: "preallocated tuple layout"); pools for later events (repeated
    eviction) are allocated inside ``t_copy_ms``.  After the copy the source
    pool is released, so steady state holds only ``M_KV_new``.
``t_init_plan_ms`` (host)
    Metadata (indptr / indices / last_page_len) + first ``plan()`` after the
    eviction (``custom_mask=None``, MaskMode.NONE).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

import contracts as C
from arm_base import Epoch, ReplayArm

GATHER_MODES = ("auto", "index_select", "scatter", "scatter_coexist")
INT_MAX = int(np.iinfo(np.int32).max)


class CompactArm(ReplayArm):
    name = "compact"

    def __init__(self, trace, attn, H, *, gather_mode: str = "auto", dst_page_order: str = "consecutive",
                 **kw):
        if gather_mode not in GATHER_MODES:
            raise ValueError(f"gather_mode must be one of {GATHER_MODES}")
        super().__init__(trace, attn, H, **kw)
        P = self.P
        self.epochs: List[Epoch] = []
        self._epoch_of_event: Dict[int, int] = {}
        for start, end, e in self._epoch_bounds():
            if e is None:
                tables, n = self._initial_layout(extra_steps=end - start)
                start_len = np.asarray(trace.L_orig, dtype=np.int64)
            else:
                counts = self._ev[e].counts
                tables, n = self._consecutive_layout(counts + (end - start), P, dst_page_order, seed=1000 + e)
                start_len = counts.copy()
                self._epoch_of_event[e] = len(self.epochs)
            self.epochs.append(Epoch(start, end, start_len, tables, n))

        # Device page tables [B, max_pages] per epoch (padded with 0; padding is never addressed).
        self._pt_dev = []
        for ep in self.epochs:
            w = max([len(t) for t in ep.page_tables] + [1])
            pt = np.zeros((self.B, w), dtype=np.int64)
            for b, t in enumerate(ep.page_tables):
                pt[b, : len(t)] = t
            self._pt_dev.append(torch.from_numpy(pt).to(self.device))

        # Gather strategy per event epoch (consecutive destination pages per request?).
        self._gather: Dict[int, Tuple[str, Optional[np.ndarray]]] = {}
        for e, ei in self._epoch_of_event.items():
            tables = self.epochs[ei].page_tables
            consec = all(len(t) == 0 or np.array_equal(t, np.arange(t[0], t[0] + len(t))) for t in tables)
            mode = gather_mode
            if mode == "auto":
                mode = "index_select" if consec else "scatter"
            if mode == "index_select" and not consec:
                raise ValueError("index_select gather requires per-request consecutive destination pages")
            p0 = np.array([t[0] if len(t) else 0 for t in tables], dtype=np.int64)
            self._gather[e] = (mode, p0)

        # Initial (pre-eviction) pool ring with the trace's permuted pages.
        ep0 = self.epochs[0]
        e_first = self.events[0]
        dst_n = self.epochs[self._epoch_of_event[e_first]].n_pool_pages
        ring_size = C.compute_pool_ring_size(
            self.layers_per_plan,
            self._pool_bytes(dst_n),
            int(self.l2_flush_mib * (1 << 20)),
            peak_per_slot_bytes=self._pool_bytes(ep0.n_pool_pages) + self._pool_bytes(dst_n),
        )
        self._init_pool_ring(ep0.n_pool_pages, ep0.page_tables, ring_size)
        self.page_tables = ep0.page_tables
        self.cur_epoch = 0
        # Preallocate the destination pool ring of the first in-horizon event.
        self._dst_pools: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {
            e_first: [self._new_pool(dst_n) for _ in range(ring_size)]
        }
        self._app_phys = self._append_phys(self.epochs)
        self._attach_append_map_updates(self.epochs)
        self.last_gather_mode: Optional[str] = None

    # ------------------------------------------------------------------ event
    def apply_event(self, e: int, s: int) -> None:
        et = self._ev[e]
        ei = self._epoch_of_event[e]
        src_pt, dst_pt = self._pt_dev[ei - 1], self._pt_dev[ei]
        P = self.P
        with self.timer.gpu("index", s):
            self._materialize_append_maps(et)
            src_slot = self._resolve_slots(et)
            src_phys = src_pt[et.surv_seq, src_slot // P] * P + src_slot % P
            dst_phys = dst_pt[et.surv_seq, et.surv_rank // P] * P + et.surv_rank % P
            logpos_new = self.slot_logpos[et.surv_seq, src_slot]
            self.token_to_slot.fill_(-1)
            self.token_to_slot[et.surv_seq, et.surv_ids] = et.surv_rank
            self.slot_token.fill_(-1)
            self.slot_token[et.surv_seq, et.surv_rank] = et.surv_ids
            self.slot_logpos.fill_(INT_MAX)
            self.slot_logpos[et.surv_seq, et.surv_rank] = logpos_new
        if self.validate:
            if bool((src_slot < 0).any()):
                raise AssertionError(f"compact: survivor token id not present in current layout (event {e})")

        mode, p0 = self._gather[e]
        self.last_gather_mode = mode
        src_pools = self._pools
        k_ring = len(src_pools)
        with self.timer.gpu("copy", s):
            dst_pools = self._dst_pools.pop(e, None)
            if dst_pools is None:  # repeated eviction: allocate this epoch's destination ring now
                dst_pools = [self._new_pool(self.epochs[ei].n_pool_pages) for _ in range(k_ring)]
            for layer in range(self.layers_per_plan):
                c = layer % k_ring
                k_src = src_pools[c][0].view(-1, self.Hk, self.d)
                v_src = src_pools[c][1].view(-1, self.Hk, self.d)
                k_dst = dst_pools[c][0].view(-1, self.Hk, self.d)
                v_dst = dst_pools[c][1].view(-1, self.Hk, self.d)
                if mode == "index_select":
                    for b in range(self.B):
                        o0, o1 = int(et.offsets[b]), int(et.offsets[b + 1])
                        if o1 == o0:
                            continue
                        base = int(p0[b]) * P
                        sp = src_phys[o0:o1]
                        torch.index_select(k_src, 0, sp, out=k_dst[base : base + (o1 - o0)])
                        torch.index_select(v_src, 0, sp, out=v_dst[base : base + (o1 - o0)])
                elif mode == "scatter":
                    k_dst[dst_phys] = k_src[src_phys]
                    v_dst[dst_phys] = v_src[src_phys]
                else:  # scatter_coexist
                    kt, vt = k_src[src_phys], v_src[src_phys]
                    k_dst[dst_phys] = kt
                    v_dst[dst_phys] = vt
                    del kt, vt
        if self.validate and mode == "index_select":
            exp = torch.cat([torch.arange(int(p0[b]) * P, int(p0[b]) * P + int(et.counts[b]), device=self.device)
                             for b in range(self.B)])
            if not torch.equal(exp, dst_phys):
                raise AssertionError("compact: index_select slices disagree with translated dst_phys")
        # Release the source pool ring (drops to M_KV_new in memory_allocated()).
        del src_pools, k_src, v_src, k_dst, v_dst
        self._pools = dst_pools
        self.k_pool, self.v_pool = dst_pools[0]
        del dst_pools
        ep = self.epochs[ei]
        self.cur_epoch = ei
        self.page_tables = ep.page_tables
        self.kv_len = et.counts.copy()
        self.visible = et.counts.copy()
        self._just_evented = True

    # ----------------------------------------------------------------- refresh
    def refresh(self, s: int, init: bool) -> None:
        if self.validate:
            n = int(self.kv_len.max()) if self.B else 0
            if n:
                lp = self.slot_logpos[:, :n].cpu().numpy()
                ep = self.epochs[self.cur_epoch]
                for b in range(self.B):
                    upto = min(int(ep.start_len[b]), int(self.kv_len[b]))
                    if upto and lp[b, :upto].max() > int(self.trace.q_logical_pos[s, b]):
                        raise AssertionError("compact: cached token with logical_pos > q_pos")
        self._plan(s, init)

    # -------------------------------------------------------------- inspection
    def visible_slots(self, b: int) -> np.ndarray:
        return np.arange(int(self.kv_len[b]), dtype=np.int64)
