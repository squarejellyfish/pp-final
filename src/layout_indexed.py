"""Keep-Indexed arm (rebuttal ablation): survivors stay in place, no mask, no copy.

The pools are the Masked arm's (one pool sized ``R(L_orig + H)``, no page freed), but
attention runs with page size 1 over the zero-copy flat view ``[pages*P, 1, H_kv, d]``:
``kv_indices`` lists only the physical slots of the survivors plus the appended tokens,
so the kernel reads ``(N_kept + B t) S_tok`` bytes like Compact and needs no mask.

Timed components: ``index`` (event: resolve survivor slots, translate to physical slots,
write the per-request index rows incl. the reserved append slots), ``init_plan``/``replan``
(host: indptr + device-side slice/cat of the index rows + ``plan``), append, attention.
"""

from __future__ import annotations

from typing import List

import numpy as np
import torch

import contracts as C
from arm_base import Epoch, ReplayArm
from attn_common import PagedMeta


class IndexedArm(ReplayArm):
    name = "indexed"

    def __init__(self, trace, attn, H, **kw):
        if attn.page_size != 1:
            raise ValueError("IndexedArm needs a page_size=1 PagedAttention")
        super().__init__(trace, attn, H, **kw)
        tables, n = self._initial_layout(extra_steps=self.H)
        L = np.asarray(trace.L_orig, dtype=np.int64)
        self.epochs: List[Epoch] = [Epoch(st, en, L + st, tables, n) for st, en, _ in self._epoch_bounds()]
        self._epoch_of_event = {e: i + 1 for i, e in enumerate(self.events)}
        pool_bytes = self._pool_bytes(n)
        ring = C.compute_pool_ring_size(self.layers_per_plan, pool_bytes, int(self.l2_flush_mib * (1 << 20)),
                                        peak_per_slot_bytes=pool_bytes)
        self._init_pool_ring(n, tables, ring)
        self.page_tables = tables
        self.cur_epoch = 0
        self._app_phys = self._append_phys(self.epochs)
        self._attach_append_map_updates(self.epochs)
        self._pt_dev = torch.from_numpy(self._pad(tables)).to(self.device)
        self._attn_pools = [(k.view(-1, 1, self.Hk, self.d), v.view(-1, 1, self.Hk, self.d)) for k, v in self._pools]
        # rows[b, j] = physical slot of the j-th visible token of request b (survivors, then appends).
        self.rows = torch.zeros(self.B, self.cap, dtype=torch.int32, device=self.device)
        rows = np.zeros((self.B, self.cap), dtype=np.int32)  # pre-event: every original token (untimed)
        app = self._app_phys.cpu().numpy()
        for b, Lb in enumerate(trace.L_orig):
            rows[b, :Lb] = self._phys(tables[b], np.arange(Lb), self.P)
            rows[b, Lb : Lb + self.H] = app[:, b]
        self.rows.copy_(torch.from_numpy(rows))
        self._ones = {}

    def _pad(self, tables) -> np.ndarray:
        w = max([len(t) for t in tables] + [1])
        pt = np.zeros((self.B, w), dtype=np.int64)
        for b, t in enumerate(tables):
            pt[b, : len(t)] = t
        return pt

    def apply_event(self, e: int, s: int) -> None:
        et = self._ev[e]
        with self.timer.gpu("index", s):
            self._materialize_append_maps(et)
            slot = self._resolve_slots(et)
            phys = self._pt_dev[et.surv_seq, slot // self.P] * self.P + slot % self.P
            self.rows[et.surv_seq, et.surv_rank] = phys.to(torch.int32)
            # Reserved append slots follow the survivors in each row.
            for b in range(self.B):
                k = int(et.counts[b])
                self.rows[b, k : k + self.H - s] = self._app_phys[s:, b].to(torch.int32)
        self.cur_epoch = self._epoch_of_event[e]
        self.kv_len = et.counts.copy()
        self.visible = et.counts.copy()

    def refresh(self, s: int, init: bool) -> None:
        with self.timer.host("init_plan" if init else "replan", s):
            active = np.flatnonzero(self.visible > 0)
            lens = self.kv_len[active]
            indptr = torch.from_numpy(np.concatenate([[0], np.cumsum(lens)]).astype(np.int32))
            if len(active) == 1:
                b = int(active[0])
                idx = self.rows[b, : int(self.kv_len[b])]
            else:
                idx = torch.cat([self.rows[int(b), : int(self.kv_len[b])] for b in active])
            n = len(active)
            if n not in self._ones:
                self._ones[n] = torch.ones(n, dtype=torch.int32)
            meta = PagedMeta(active=active, kv_indptr=indptr, kv_indices=idx, kv_last_page_len=self._ones[n],
                             kv_lens=lens, batch_size=self.B)
            self.attn.plan(meta)
        self.last_meta = meta

    def attend(self, s: int) -> None:
        self.empty_query_steps += int(self.B - np.count_nonzero(self.visible))
        with self.timer.gpu("attn", s):
            q_s, out_s = self.trace.q[s], self.out[s]
            k_ring = len(self._attn_pools)
            for layer in range(self.layers_per_plan):
                self.attn.run(q_s, self._attn_pools[layer % k_ring], out_s)
