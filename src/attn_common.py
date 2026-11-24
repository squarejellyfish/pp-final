"""Shared FlashInfer FA2 paged-attention wrapper, empty-visibility guard, and timers.

Frozen invocation contract (spec Section 3.1 / 6.4):

    wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")
    wrapper.plan(qo_indptr=[0..B], ..., custom_mask=<bool or None>, causal=False,
                 pos_encoding_mode="NONE", q_data_type=dt, kv_data_type=dt)
    out = wrapper.run(q_step, (k_pool, v_pool))

Both arms use *this* class so that the only difference between them is the
paged metadata and the presence of a custom mask (MaskMode.NONE vs CUSTOM;
FlashInfer dispatches different template instances, so we never claim
"identical kernel" -- see `capture_kernel_names`).

Query-time empty guard (spec Section 3.4, "Observation-Time & Zero-Survivor")
----------------------------------------------------------------------------
Sequences with **zero visible tokens at query time** are removed from the plan
and their output rows are written as exact zeros.  The arm computes visibility
from host-side counts at the moment of the query (never from a stale
post-eviction flag).  If every sequence is empty, plan/run are skipped.

Fault injection (spec Section 3.3, mandatory negative tests)
-----------------------------------------------------------
* ``fault="rope"``        -- plan with ``pos_encoding_mode="ROPE_LLAMA"`` (a forced second RoPE).
* ``fault="gqa_strided"`` -- query head ``h`` attends KV head ``h % H_kv``
  instead of ``h // G`` (implemented by permuting Q heads before the kernel and
  un-permuting the output).
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:  # FlashInfer is a GPU-only dependency; keep the module importable for CPU tooling.
    import flashinfer  # noqa: F401
    from flashinfer.prefill import BatchPrefillWithPagedKVCacheWrapper
except Exception:  # pragma: no cover - exercised only on hosts without flashinfer
    flashinfer = None
    BatchPrefillWithPagedKVCacheWrapper = None

DEFAULT_WORKSPACE_BYTES = 128 * 1024 * 1024
ALLOWED_FAULTS = (None, "rope", "gqa_strided")


@dataclass
class PagedMeta:
    """Host-side paged-KV metadata for the *active* (non-empty) sequences of one query step."""

    active: np.ndarray  # [B_active] int64, indices into the full batch
    kv_indptr: torch.Tensor  # [B_active+1] int32 (CPU)
    kv_indices: torch.Tensor  # [kv_indptr[-1]] int32 (CPU)
    kv_last_page_len: torch.Tensor  # [B_active] int32 (CPU), in [1, page_size]
    kv_lens: np.ndarray  # [B_active] int64, cached slots per active sequence
    batch_size: int  # full B

    @property
    def all_active(self) -> bool:
        return len(self.active) == self.batch_size

    @property
    def none_active(self) -> bool:
        return len(self.active) == 0


def build_paged_meta(page_tables: Sequence[np.ndarray], kv_lens: np.ndarray, visible: np.ndarray,
                     page_size: int, cache: Optional[Dict[tuple, Tuple[torch.Tensor, torch.Tensor]]] = None
                     ) -> PagedMeta:
    """Build FlashInfer paged metadata over sequences with visible > 0.

    ``page_tables[b]`` lists the physical page ids of sequence ``b`` in logical page
    order (it may be longer than needed: only ``ceil(kv_len/P)`` entries are used).

    ``cache`` (owned by the caller and cleared whenever ``page_tables`` changes) memoizes
    ``(indptr, indices)`` per ``(active, n_pages)``: they only change when a sequence crosses a
    page boundary or the active set changes, whereas ``last_page_len`` changes every step.
    """
    B = len(kv_lens)
    kv_lens = np.asarray(kv_lens, dtype=np.int64)
    active = np.flatnonzero(np.asarray(visible) > 0)
    lens = kv_lens[active]
    if np.any(lens <= 0):
        raise ValueError("a sequence with visible tokens must have kv_len > 0")
    n_pages = (lens + page_size - 1) // page_size
    key = (active.tobytes(), n_pages.tobytes())
    hit = cache.get(key) if cache is not None else None
    if hit is None:
        indptr = np.zeros(len(active) + 1, dtype=np.int32)
        indptr[1:] = np.cumsum(n_pages)
        if len(active):
            indices = np.concatenate([page_tables[b][:n] for b, n in zip(active, n_pages)]).astype(np.int32)
        else:
            indices = np.zeros(0, dtype=np.int32)
        hit = (torch.from_numpy(indptr), torch.from_numpy(indices))
        if cache is not None:
            cache[key] = hit
    last = (lens - (n_pages - 1) * page_size).astype(np.int32)
    return PagedMeta(
        active=active,
        kv_indptr=hit[0],
        kv_indices=hit[1],
        kv_last_page_len=torch.from_numpy(last),
        kv_lens=lens,
        batch_size=B,
    )


class PagedAttention:
    """One FA2 `BatchPrefillWithPagedKVCacheWrapper` (+ workspace) owned by one arm."""

    def __init__(self, device: torch.device | str, num_qo_heads: int, num_kv_heads: int, head_dim: int,
                 page_size: int, dtype: torch.dtype, workspace_bytes: int = DEFAULT_WORKSPACE_BYTES,
                 fault: Optional[str] = None):
        if BatchPrefillWithPagedKVCacheWrapper is None:
            raise RuntimeError("flashinfer is not importable on this host")
        if fault not in ALLOWED_FAULTS:
            raise ValueError(f"fault must be one of {ALLOWED_FAULTS}")
        self.device = torch.device(device)
        self.num_qo_heads, self.num_kv_heads, self.head_dim = num_qo_heads, num_kv_heads, head_dim
        self.page_size, self.dtype, self.fault = page_size, dtype, fault
        self.workspace = torch.empty(workspace_bytes, dtype=torch.uint8, device=self.device)
        # NEVER pass causal / pos_encoding_mode to the constructor (spec Section 3.1).
        self.wrapper = BatchPrefillWithPagedKVCacheWrapper(self.workspace, kv_layout="NHD", backend="fa2")
        self._meta: Optional[PagedMeta] = None
        self._qo_indptr_cache: Dict[int, torch.Tensor] = {}
        G = num_qo_heads // num_kv_heads
        # gqa_strided fault: kernel slot j = (h % H_kv) * G + h // H_kv receives query head h.
        perm = np.array([(h % num_kv_heads) * G + h // num_kv_heads for h in range(num_qo_heads)])
        self._fault_slot_of_head = torch.as_tensor(perm, device=self.device)
        self._fault_head_of_slot = torch.as_tensor(np.argsort(perm), device=self.device)

    def _qo_indptr(self, n: int) -> torch.Tensor:
        t = self._qo_indptr_cache.get(n)
        if t is None:
            t = torch.arange(n + 1, dtype=torch.int32)  # q_len = 1 per sequence (CPU, host-known)
            self._qo_indptr_cache[n] = t
        return t

    def plan(self, meta: PagedMeta, custom_mask: Optional[torch.Tensor] = None,
             packed_custom_mask: Optional[torch.Tensor] = None) -> None:
        """Plan one query step over ``meta.active``. Masks must cover active sequences only."""
        self._meta = meta
        if meta.none_active:
            return
        self.wrapper.plan(
            qo_indptr=self._qo_indptr(len(meta.active)),
            paged_kv_indptr=meta.kv_indptr,
            paged_kv_indices=meta.kv_indices,
            paged_kv_last_page_len=meta.kv_last_page_len,
            num_qo_heads=self.num_qo_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim_qk=self.head_dim,
            page_size=self.page_size,
            custom_mask=custom_mask,
            packed_custom_mask=packed_custom_mask,
            causal=False,
            pos_encoding_mode="ROPE_LLAMA" if self.fault == "rope" else "NONE",
            q_data_type=self.dtype,
            kv_data_type=self.dtype,
        )

    def run(self, q: torch.Tensor, kv: Tuple[torch.Tensor, torch.Tensor], out: torch.Tensor) -> torch.Tensor:
        """Attend ``q [B, H_q, d]`` against ``kv=(k_pool, v_pool)``; writes ``out [B, H_q, d]``."""
        meta = self._meta
        if meta is None:
            raise RuntimeError("plan() must be called before run()")
        if meta.none_active:
            out.zero_()
            return out
        if self.fault == "gqa_strided":
            q = q.index_select(1, self._fault_head_of_slot)
        if meta.all_active:
            if self.fault == "gqa_strided":
                o = self.wrapper.run(q, kv)
                out.copy_(o.index_select(1, self._fault_slot_of_head))
            else:
                self.wrapper.run(q, kv, out=out)
            return out
        idx = torch.as_tensor(meta.active, device=q.device)
        o = self.wrapper.run(q.index_select(0, idx), kv)
        if self.fault == "gqa_strided":
            o = o.index_select(1, self._fault_slot_of_head)
        out.zero_()
        out.index_copy_(0, idx, o)
        return out


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------

@dataclass
class _GpuSpan:
    name: str
    step: int
    start: torch.cuda.Event
    end: torch.cuda.Event


@dataclass
class SegmentTimer:
    """Collects per-component timings for one replay segment.

    * GPU components (index translation, copy, mask build/pack/update, append,
      attention) are bracketed with CUDA events -- stream-ordered, read once
      after the final synchronize.
    * Host components (metadata build + ``plan()``) use ``time.perf_counter``.
    Every component is tagged with the step index it belongs to so nested
    horizon prefixes can be summed from one H_max run.
    """

    enabled: bool = True
    nvtx: bool = False  # emit NVTX ranges per component (nsys timelines, E4)
    gpu_spans: List[_GpuSpan] = field(default_factory=list)
    host_spans: List[Tuple[str, int, float]] = field(default_factory=list)
    _pool: List[torch.cuda.Event] = field(default_factory=list)

    def _event(self) -> torch.cuda.Event:
        return self._pool.pop() if self._pool else torch.cuda.Event(enable_timing=True)

    @contextmanager
    def gpu(self, name: str, step: int):
        if self.nvtx:
            torch.cuda.nvtx.range_push(f"{name}[{step}]")
        try:
            if not self.enabled:
                yield
                return
            s, e = self._event(), self._event()
            s.record()
            yield
            e.record()
            self.gpu_spans.append(_GpuSpan(name, step, s, e))
        finally:
            if self.nvtx:
                torch.cuda.nvtx.range_pop()

    @contextmanager
    def host(self, name: str, step: int):
        if self.nvtx:
            torch.cuda.nvtx.range_push(f"{name}[{step}]")
        try:
            if not self.enabled:
                yield
                return
            t0 = time.perf_counter()
            yield
            self.host_spans.append((name, step, (time.perf_counter() - t0) * 1e3))
        finally:
            if self.nvtx:
                torch.cuda.nvtx.range_pop()

    def sums(self, max_step_exclusive: Optional[int] = None) -> Dict[str, float]:
        """Sum component ms over steps < max_step_exclusive (requires a prior synchronize)."""
        out: Dict[str, float] = {}
        for sp in self.gpu_spans:
            if max_step_exclusive is None or sp.step < max_step_exclusive:
                out[sp.name] = out.get(sp.name, 0.0) + sp.start.elapsed_time(sp.end)
        for name, step, ms in self.host_spans:
            if max_step_exclusive is None or step < max_step_exclusive:
                out[name] = out.get(name, 0.0) + ms
        return out


def capture_kernel_names(fn: Callable[[], None], device: torch.device | str) -> List[str]:
    """Run ``fn`` once under torch.profiler and return the distinct CUDA kernel names.

    Used to fill ``kernel_names_dispatched`` without nsys (one untimed run per arm).
    """
    from torch.profiler import ProfilerActivity, profile

    torch.cuda.synchronize(device)
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize(device)
    names = set()
    for evt in prof.events():
        dev_type = getattr(evt, "device_type", None)
        if dev_type is not None and "CUDA" in str(dev_type) and evt.name:
            names.add(evt.name)
    return sorted(names)


def attention_kernel_names(names: Sequence[str]) -> List[str]:
    """Filter profiler kernel names down to the attention kernels (for result rows)."""
    keys = ("Prefill", "prefill", "Attention", "attention", "Decode", "MergeStates", "merge_state")
    return [n for n in names if any(k in n for k in keys)]
