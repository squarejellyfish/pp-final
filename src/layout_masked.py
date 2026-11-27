"""Keep (Masked) arm: survivors stay in their original slots; evicted slots are masked.

State
-----
* One pool sized for ``R(L_orig + H)`` per request (append capacity reserved up
  front); eviction frees **zero** pages (spec Section 4.1, lifecycle item 3).
* ``alive [B, cap]`` (bool, GPU): slot is a survivor or a (future) appended slot.
* ``slot_logpos [B, cap]``: original logical positions, pre-filled for future
  append slots so causality can be evaluated on GPU.

Timed components
----------------
``t_index_ms``      Rule 1 resolution ``(b, token_id) -> current_slot`` (slots never move here,
                    but the lookup still goes through the arm's own map).
``t_mask_build_ms`` Eviction: reset ``alive`` and set survivor bits (+ future append slots);
                    then the flat ragged boolean ``custom_mask`` for the first query after the
                    eviction.
``t_step_mask_upd_sum_ms``
                    Every later query step: rebuild the flat ragged mask
                    ``mask[b, j] = alive[b, j] & (logical_pos[b, j] <= q_pos[b])`` over
                    ``j < kv_len_b`` for visible sequences (FlashInfer's flat 1-D ragged
                    layout shifts every segment when ``kv_len`` grows, so the flat mask is
                    rebuilt each step: O(N_orig) bytes).
``t_mask_pack_ms``  Only for the optional pre-packed formats (initial build; per-step packing
                    is charged to the step mask update).
``t_init_plan_ms`` / ``t_replan_sum_ms``
                    Metadata + ``plan(custom_mask=...)``.  With the boolean format FlashInfer
                    packs internally inside ``plan()`` (``segment_packbits``, little bit order),
                    so that cost is charged here (spec Section 3.1 rule 2).

Mask formats
------------
``bool`` (default, boolean-first contract)
    Pass the flat boolean mask as ``custom_mask``.
``packed_native``
    ``segment_packbits(mask, bit_indptr, bitorder="little")`` passed as
    ``packed_custom_mask``.  **Known broken on flashinfer 0.7.5.post1**: that
    wheel's ``plan()`` keeps ``mask_indptr`` in *bit* units on this branch while the
    kernel reads *byte* offsets, so results are wrong for B > 1 (see
    docs/impl-a-runtime.md, Finding F1).  Kept so the E0 gate can detect a fix.
``packed_compat``
    Packed bytes of each request relocated to byte offset ``bit_indptr[b]``,
    matching what the 0.7.5.post1 kernel actually reads.  Numerically equivalent
    to ``bool`` but needs ~1 byte per slot (no memory saving); ablation only.
``packed_nosync``
    Same compat layout, but packed directly from the ``[B, cap]`` visibility rows
    with plain torch bit ops whose sizes are host-known.  This avoids the
    host-device synchronization that ``segment_packbits`` (and therefore
    ``plan(custom_mask=bool)``) performs on every step (Finding F3), so host
    planning overlaps GPU attention exactly as in the Compact arm.
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np
import torch

import contracts as C
from arm_base import Epoch, ReplayArm

MASK_FORMATS = ("bool", "packed_native", "packed_compat", "packed_nosync")

try:
    from flashinfer import segment_packbits
except Exception:  # pragma: no cover
    segment_packbits = None


class MaskedArm(ReplayArm):
    name = "masked"

    def __init__(self, trace, attn, H, *, mask_format: str = "bool", **kw):
        if mask_format not in MASK_FORMATS:
            raise ValueError(f"mask_format must be one of {MASK_FORMATS}")
        super().__init__(trace, attn, H, **kw)
        self.mask_format = mask_format
        tables, n = self._initial_layout(extra_steps=self.H)
        L = np.asarray(trace.L_orig, dtype=np.int64)
        self.epochs: List[Epoch] = [Epoch(st, en, L + st, tables, n) for st, en, _ in self._epoch_bounds()]
        self._epoch_of_event = {e: i + 1 for i, e in enumerate(self.events)}
        pool_bytes = self._pool_bytes(n)
        ring_size = C.compute_pool_ring_size(
            self.layers_per_plan,
            pool_bytes,
            int(self.l2_flush_mib * (1 << 20)),
            peak_per_slot_bytes=pool_bytes,
        )
        self._init_pool_ring(n, tables, ring_size)
        self.page_tables = tables
        self.cur_epoch = 0
        self._app_phys = self._append_phys(self.epochs)
        self._attach_append_map_updates(self.epochs)

        # Pre-fill logical positions of future append slots (causality evaluated on GPU).
        lp = self.slot_logpos.cpu().numpy()
        for b, Lb in enumerate(trace.L_orig):
            lp[b, Lb : Lb + self.H] = trace.app_logical_pos[: self.H, b]
        self.slot_logpos.copy_(torch.from_numpy(lp))
        self.alive = torch.ones(self.B, self.cap, dtype=torch.bool, device=self.device)
        self._arange = torch.arange(self.cap, device=self.device)
        self._kvlen_at_event = {
            e: torch.from_numpy(L + trace.events[e].after_step).to(self.device) for e in self.events
        }
        self.last_mask: Optional[torch.Tensor] = None
        self._bit_shifts = torch.arange(8, dtype=torch.uint8, device=self.device)
        self._vis: Optional[torch.Tensor] = None
        # Host-side sorted logical positions of the current survivors (exact query-time visibility
        # for the empty guard: visible = #alive with logical_pos <= q_pos, spec Section 3.4).
        ip = trace.seq_indptr()
        self._surv_pos = [np.sort(trace.logical_pos_init[ip[b] : ip[b + 1]].astype(np.int64)) for b in range(self.B)]
        self._surv_pos_at_event = {e: self._survivor_positions(e) for e in self.events}

    def _survivor_positions(self, e: int) -> List[np.ndarray]:
        tr, ip = self.trace, self.trace.seq_indptr()
        out = []
        for b, ids in enumerate(tr.events[e].survivor_token_ids):
            L = tr.L_orig[b]
            ids = np.asarray(ids, dtype=np.int64)
            pos = np.where(ids < L, tr.logical_pos_init[ip[b] + np.minimum(ids, max(L - 1, 0))] if L else 0,
                           tr.app_logical_pos[np.maximum(ids - L, 0), b])
            out.append(np.sort(pos.astype(np.int64)))
        return out

    def _query_time_visible(self, s: int) -> np.ndarray:
        ep = self.epochs[self.cur_epoch]
        vis = np.zeros(self.B, dtype=np.int64)
        for b in range(self.B):
            q = int(self.trace.q_logical_pos[s, b])
            n_app = int(self.kv_len[b] - ep.start_len[b])
            apps = self.trace.app_logical_pos[ep.start_step : ep.start_step + n_app, b]
            vis[b] = np.searchsorted(self._surv_pos[b], q, side="right") + int(np.count_nonzero(apps <= q))
        return vis

    # ------------------------------------------------------------------ event
    def apply_event(self, e: int, s: int) -> None:
        et = self._ev[e]
        with self.timer.gpu("index", s):
            self._materialize_append_maps(et)
            slot = self._resolve_slots(et)
        if self.validate:
            if bool((slot < 0).any()):
                raise AssertionError(f"masked: survivor token id not present (event {e})")
            if not bool(self.alive[et.surv_seq, slot].all()):
                raise AssertionError(f"masked: survivor of event {e} was already evicted")
        with self.timer.gpu("mask_build", s):
            self.alive.zero_()
            self.alive[et.surv_seq, slot] = True
            self.alive |= self._arange[None, :] >= self._kvlen_at_event[e][:, None]
        self.cur_epoch = self._epoch_of_event[e]
        self.visible = et.counts.copy()
        self._surv_pos = self._surv_pos_at_event[e]

    # ----------------------------------------------------------------- refresh
    def _flat_mask(self, s: int, active: np.ndarray) -> torch.Tensor:
        vis = self.alive & (self.slot_logpos <= self.q_logpos[s][:, None])
        if len(active) == 1:
            b = int(active[0])
            return vis[b, : int(self.kv_len[b])]
        return torch.cat([vis[int(b), : int(self.kv_len[b])] for b in active])

    def refresh(self, s: int, init: bool) -> None:
        with self.timer.host("init_plan" if init else "replan", s):
            self.visible = self._query_time_visible(s)
        active = np.flatnonzero(self.visible > 0)
        if len(active) == 0:
            self._plan(s, init)
            self.last_mask = None
            return
        with self.timer.gpu("mask_build" if init else "mask_upd", s):
            if self.mask_format == "packed_nosync":
                # No flat boolean mask needed: rows of `vis` are packed directly (below).
                self._vis = self.alive & (self.slot_logpos <= self.q_logpos[s][:, None])
                mask = self._flat_mask(s, active) if self.validate else None
            else:
                mask = self._flat_mask(s, active)
        if self.validate:
            lens = self.kv_len[active]
            seg = np.concatenate([[0], np.cumsum(lens)])
            got = [int(mask[seg[i] : seg[i + 1]].sum()) for i in range(len(active))]
            if got != [int(self.visible[b]) for b in active]:
                raise AssertionError(f"masked: visible counts {got} != host {self.visible[active].tolist()}")
        self.last_mask = mask
        if self.mask_format == "bool":
            self._plan(s, init, custom_mask=mask)
            return
        if self.mask_format == "packed_nosync":
            with self.timer.gpu("mask_pack" if init else "mask_upd", s):
                packed = self._pack_rows_nosync(self._vis, active)
            self._plan(s, init, packed_custom_mask=packed)
            return
        with self.timer.gpu("mask_pack" if init else "mask_upd", s):
            packed = self._pack(mask, self.kv_len[active])
        self._plan(s, init, packed_custom_mask=packed)

    def _pack(self, mask: torch.Tensor, lens: np.ndarray) -> torch.Tensor:
        if segment_packbits is None:
            raise RuntimeError("flashinfer.segment_packbits unavailable")
        bit_ip = np.concatenate([[0], np.cumsum(lens)]).astype(np.int32)
        packed, byte_ip = segment_packbits(mask, torch.from_numpy(bit_ip).to(self.device), bitorder="little")
        if self.mask_format == "packed_native":
            return packed
        # packed_compat: place request b's bytes at byte offset bit_ip[b] (what 0.7.5.post1 reads).
        nbytes = (lens + 7) // 8
        byte_off = np.concatenate([[0], np.cumsum(nbytes)])
        buf = torch.zeros(int(bit_ip[-1]) + 8, dtype=torch.uint8, device=self.device)
        for i in range(len(lens)):
            buf[int(bit_ip[i]) : int(bit_ip[i]) + int(nbytes[i])] = packed[int(byte_off[i]) : int(byte_off[i + 1])]
        return buf

    def _pack_rows_nosync(self, vis: torch.Tensor, active: np.ndarray) -> torch.Tensor:
        """Sync-free little-endian packing of `vis [B, cap]` rows into the layout 0.7.5.post1 reads.

        Request b's ``ceil(kv_len_b / 8)`` bytes are placed at byte offset ``bit_indptr[b]``
        (Finding F1).  All sizes are host-known, so unlike ``segment_packbits`` (which calls
        ``.item()``) nothing here waits for the device (Finding F3).  Bits beyond ``kv_len_b``
        are never read by the kernel.
        """
        B, cap = vis.shape
        rows = (vis.view(B, cap // 8, 8).to(torch.uint8) << self._bit_shifts).sum(-1, dtype=torch.int32).to(torch.uint8)
        lens = self.kv_len[active]
        bit_ip = np.concatenate([[0], np.cumsum(lens)])
        nbytes = (lens + 7) // 8
        buf = torch.zeros(int(bit_ip[-1]) + 8, dtype=torch.uint8, device=self.device)
        for i, b in enumerate(active):
            buf[int(bit_ip[i]) : int(bit_ip[i]) + int(nbytes[i])] = rows[int(b), : int(nbytes[i])]
        return buf

    # -------------------------------------------------------------- inspection
    def visible_slots(self, b: int) -> np.ndarray:
        n = int(self.kv_len[b])
        return torch.nonzero(self.alive[b, :n]).flatten().cpu().numpy().astype(np.int64)
