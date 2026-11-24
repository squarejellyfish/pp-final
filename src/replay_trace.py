"""Impl-A in-memory replay trace (the adapter-facing view of one frozen trace).

Ownership note
--------------
`Impl-B` owns the authoritative trace generator (`trace_gen`), immutable manifest
(`manifest_v1.json`) and validator (`trace_io`).  This module only defines the
*shape of the data the GPU arms consume* plus:

* `load_npz_trace` -- a loader for the npz layout proposed in
  `docs/impl-a-runtime.md` (Section "Trace interface").  If Impl-B's final npz
  keys differ, only this function needs to change.
* `make_synthetic_trace` -- a **dev-only** deterministic GPU generator so that
  Impl-A can benchmark large cells (8k..64k tokens) before Impl-B's traces exist.
  Its traces are labelled ``trace_source="synthetic"`` with a ``dev_`` id
  prefix and a SHA-256 over the canonical generator config; they are NOT a
  substitute for the frozen manifest in E1+.

Coordinates (spec Section 2.2)
------------------------------
* ``token_id``    -- immutable per-sequence id.  Initial tokens of sequence ``b``
  are ``0 .. L_orig[b]-1``; the token appended at step ``s`` (0-based) is
  ``L_orig[b] + s``.
* ``logical_pos`` -- original RoPE position (never re-rotated).
* ``physical_slot`` / ``(page_id, slot_in_page)`` -- owned by each arm.

Step semantics
--------------
For a horizon ``H`` the replay executes steps ``s = 0 .. H-1``.  Each step has one
query token per sequence (``q[s, b]`` at ``q_logical_pos[s, b]``) and one appended
token (``k_app[s, b]``, ``v_app[s, b]`` at ``app_logical_pos[s, b]``).  The
``observation_order`` decides whether the query at step ``s`` sees the token
appended at step ``s`` (``append_before_query``) or not (``query_before_append``).
An `EvictionEvent` with ``after_step = k`` is applied after ``k`` steps have
completed, i.e. right before step ``k``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

import contracts as C

SYNTHETIC_GENERATOR_VERSION = "impl_a_dev_synth_v1"
_TORCH_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16}


def torch_dtype(name: str) -> torch.dtype:
    if name not in _TORCH_DTYPES:
        raise C.ContractError(f"Unsupported dtype {name!r}; expected one of {tuple(_TORCH_DTYPES)}")
    return _TORCH_DTYPES[name]


@dataclass
class EvictionEvent:
    """Survivor set of one eviction round, addressed by immutable token ids."""

    after_step: int
    survivor_token_ids: List[np.ndarray]  # per sequence, sorted unique int32

    def counts(self) -> List[int]:
        return [int(len(s)) for s in self.survivor_token_ids]


@dataclass
class ReplayTrace:
    trace_id: str
    trace_sha256: str
    split: str
    dtype: str
    page_size: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    observation_order: str
    L_orig: List[int]
    # Initial cache payload in token order, flattened over sequences by `seq_indptr`.
    k_init: torch.Tensor  # [N_orig, H_kv, d]
    v_init: torch.Tensor  # [N_orig, H_kv, d]
    logical_pos_init: np.ndarray  # [N_orig] int32 (token order)
    # Physical page ids backing logical pages of each sequence (flattened, see init_page_indptr).
    init_page_ids: np.ndarray  # [sum_b ceil(L_orig[b]/P)] int32, distinct
    q: torch.Tensor  # [max_steps, B, H_q, d]
    k_app: torch.Tensor  # [max_steps, B, H_kv, d]
    v_app: torch.Tensor  # [max_steps, B, H_kv, d]
    q_logical_pos: np.ndarray  # [max_steps, B] int32
    app_logical_pos: np.ndarray  # [max_steps, B] int32
    events: List[EvictionEvent]
    # Free-form descriptive metadata copied into result rows (pattern, r, B, ...).
    meta: Dict[str, object] = field(default_factory=dict)
    # Optional independent oracle outputs (Impl-B), [max_steps, B, H_q, d] float64 on CPU.
    o_ref: Optional[np.ndarray] = None

    # ------------------------------------------------------------------ derived
    @property
    def B(self) -> int:
        return len(self.L_orig)

    @property
    def max_steps(self) -> int:
        return int(self.q.shape[0])

    @property
    def torch_dtype(self) -> torch.dtype:
        return torch_dtype(self.dtype)

    def seq_indptr(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.L_orig)]).astype(np.int64)

    def init_pages_per_seq(self) -> List[int]:
        P = self.page_size
        return [(L + P - 1) // P for L in self.L_orig]

    def init_page_indptr(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.init_pages_per_seq())]).astype(np.int64)

    def init_pages_of(self, b: int) -> np.ndarray:
        ip = self.init_page_indptr()
        return self.init_page_ids[ip[b] : ip[b + 1]]

    def event_at(self, step: int) -> Optional[int]:
        for i, ev in enumerate(self.events):
            if ev.after_step == step:
                return i
        return None

    def release_init_payload(self) -> None:
        """Drop the token-ordered initial K/V staging copy (memory runs, after setup).

        Replaces the tensors with fresh empty ones: a zero-length *view* (``k_init[:0]``) would keep
        the whole storage alive.
        """
        shape = (0,) + tuple(self.k_init.shape[1:])
        self.k_init = torch.empty(shape, dtype=self.k_init.dtype, device=self.k_init.device)
        self.v_init = torch.empty(shape, dtype=self.v_init.dtype, device=self.v_init.device)

    # --------------------------------------------------------------- validation
    def validate(self) -> None:
        """Structural checks mirroring the Impl-B `trace_io` contract (defensive copy)."""
        if self.observation_order not in C.ALLOWED_OBS_ORDERS:
            raise C.ContractError(f"Invalid observation_order {self.observation_order!r}")
        if self.split not in C.ALLOWED_SPLITS:
            raise C.ContractError(f"Invalid split {self.split!r}")
        torch_dtype(self.dtype)
        if self.num_qo_heads % self.num_kv_heads:
            raise C.ContractError("num_qo_heads must be a multiple of num_kv_heads")
        B, N = self.B, int(sum(self.L_orig))
        kv_shape = (N, self.num_kv_heads, self.head_dim)
        if tuple(self.k_init.shape) != kv_shape or tuple(self.v_init.shape) != kv_shape:
            raise C.ContractError(f"k_init/v_init must be {kv_shape}, got {tuple(self.k_init.shape)}")
        S = self.max_steps
        if tuple(self.q.shape) != (S, B, self.num_qo_heads, self.head_dim):
            raise C.ContractError(f"q has shape {tuple(self.q.shape)}")
        for name in ("k_app", "v_app"):
            if tuple(getattr(self, name).shape) != (S, B, self.num_kv_heads, self.head_dim):
                raise C.ContractError(f"{name} has shape {tuple(getattr(self, name).shape)}")
        for name in ("q_logical_pos", "app_logical_pos"):
            if getattr(self, name).shape != (S, B):
                raise C.ContractError(f"{name} must be [max_steps, B]")
        if self.logical_pos_init.shape != (N,):
            raise C.ContractError("logical_pos_init must be [N_orig]")
        n_pages = int(sum(self.init_pages_per_seq()))
        if self.init_page_ids.shape != (n_pages,):
            raise C.ContractError(f"init_page_ids must have {n_pages} entries")
        if len(np.unique(self.init_page_ids)) != n_pages or (n_pages and self.init_page_ids.min() < 0):
            raise C.ContractError("init_page_ids must be distinct non-negative page ids")
        if not self.events:
            raise C.ContractError("trace has no eviction events")
        steps = [ev.after_step for ev in self.events]
        if steps != sorted(set(steps)) or steps[0] < 0 or steps[-1] >= S:
            raise C.ContractError(f"event after_step values must be strictly increasing in [0, {S}): {steps}")
        for ev in self.events:
            if len(ev.survivor_token_ids) != B:
                raise C.ContractError("every event must list survivors for every sequence")
            for b, ids in enumerate(ev.survivor_token_ids):
                if ids.size == 0:
                    continue
                if np.any(np.diff(ids) <= 0):
                    raise C.ContractError(f"survivor ids of seq {b} must be sorted unique")
                if ids[0] < 0 or ids[-1] >= self.L_orig[b] + ev.after_step:
                    raise C.ContractError(f"survivor id out of range for seq {b} at step {ev.after_step}")
        for t in (self.k_init, self.v_init, self.q, self.k_app, self.v_app):
            if t.numel() and not torch.isfinite(t).all():
                raise C.ContractError("trace payload contains NaN/Inf")


# ---------------------------------------------------------------------------
# Loader for the proposed Impl-B npz layout (docs/impl-a-runtime.md)
# ---------------------------------------------------------------------------

def _ragged(arr: np.ndarray, indptr: np.ndarray) -> List[np.ndarray]:
    return [np.asarray(arr[indptr[i] : indptr[i + 1]], dtype=np.int32) for i in range(len(indptr) - 1)]


def load_npz_trace(path: str | Path, prefix: str = "", device: str | torch.device = "cpu",
                   split: Optional[str] = None) -> ReplayTrace:
    """Load one frozen trace from an npz file using the key layout in docs/impl-a-runtime.md.

    ``prefix`` selects one case inside a multi-case fixture file (e.g.
    ``"manual_zero_qk_0to5.bf16/"`` inside ``pilot_tiny_v1.npz``).

    The handoff goes through Impl-B's authoritative validator, ``trace_io.read_trace``: the
    semantic checks run and the recorded content hash (``meta_json.trace_sha256``) is recomputed
    from the stored arrays, so a trace edited after hashing is rejected before it reaches the
    GPU.  A trace without a recorded content hash is rejected too, because its rows could not be
    joined to the manifest.  ``split``, if given, must equal the split recorded in the trace.
    """
    import trace_io  # CPU-only (NumPy); imported lazily so Impl-A modules load without it

    path = Path(path)
    vt = trace_io.read_trace(path, prefix=prefix, validate=True)
    meta = dict(vt.meta)
    if not meta.get("trace_sha256"):
        raise C.ContractError(f"{path}:{prefix}: meta_json has no trace_sha256 content hash")
    if split is not None and vt.split != split:
        raise C.ContractError(f"{path}:{prefix}: trace split {vt.split!r} != requested {split!r}")
    dt = torch_dtype(vt.dtype)

    def t(a: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(a)).to(dt).to(device)

    tr = ReplayTrace(
        trace_id=vt.trace_id,
        trace_sha256=str(meta["trace_sha256"]),
        split=vt.split,
        dtype=vt.dtype,
        page_size=vt.page_size,
        num_qo_heads=vt.num_qo_heads,
        num_kv_heads=vt.num_kv_heads,
        head_dim=vt.head_dim,
        observation_order=vt.observation_order,
        L_orig=[int(x) for x in vt.L_orig],
        k_init=t(vt.k_init),
        v_init=t(vt.v_init),
        logical_pos_init=np.asarray(vt.logical_pos_init, dtype=np.int32),
        init_page_ids=np.asarray(vt.init_page_ids, dtype=np.int32),
        q=t(vt.q),
        k_app=t(vt.k_app),
        v_app=t(vt.v_app),
        q_logical_pos=np.asarray(vt.q_logical_pos, dtype=np.int32),
        app_logical_pos=np.asarray(vt.app_logical_pos, dtype=np.int32),
        events=[EvictionEvent(after_step=int(ev.after_step),
                              survivor_token_ids=[np.asarray(s, dtype=np.int32) for s in ev.survivor_token_ids])
                for ev in vt.events],
        meta=meta,
        o_ref=vt.o_ref,
    )
    tr.validate()
    return tr


def save_npz_trace(tr: ReplayTrace, path: str | Path, prefix: str = "",
                   extra: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, np.ndarray]:
    """Serialize `tr` with the proposed key layout (used for round-trip tests and handoff)."""
    meta = dict(tr.meta)
    meta.update({
        "trace_id": tr.trace_id, "split": tr.split, "dtype": tr.dtype, "page_size": tr.page_size,
        "num_qo_heads": tr.num_qo_heads, "num_kv_heads": tr.num_kv_heads, "head_dim": tr.head_dim,
        "observation_order": tr.observation_order, "num_events": len(tr.events),
    })
    out: Dict[str, np.ndarray] = {
        "meta_json": np.array(json.dumps(meta, sort_keys=True)),
        "L_orig": np.asarray(tr.L_orig, dtype=np.int32),
        "k_init": tr.k_init.float().cpu().numpy(),
        "v_init": tr.v_init.float().cpu().numpy(),
        "logical_pos_init": tr.logical_pos_init.astype(np.int32),
        "init_page_ids": tr.init_page_ids.astype(np.int32),
        "q": tr.q.float().cpu().numpy(),
        "k_app": tr.k_app.float().cpu().numpy(),
        "v_app": tr.v_app.float().cpu().numpy(),
        "q_logical_pos": tr.q_logical_pos.astype(np.int32),
        "app_logical_pos": tr.app_logical_pos.astype(np.int32),
    }
    for e, ev in enumerate(tr.events):
        out[f"ev{e}_after_step"] = np.array(ev.after_step, dtype=np.int32)
        ids = [np.asarray(s, dtype=np.int32) for s in ev.survivor_token_ids]
        out[f"ev{e}_surv_token_ids"] = np.concatenate(ids) if ids else np.zeros(0, np.int32)
        out[f"ev{e}_surv_indptr"] = np.concatenate([[0], np.cumsum([len(s) for s in ids])]).astype(np.int32)
    import trace_io

    hashed = {k: out[k] for k in trace_io.INPUT_KEYS}
    hashed.update({k: v for k, v in out.items() if k.startswith("ev")})
    hashed.update(observation_order=np.asarray(tr.observation_order),
                  page_size=np.asarray(tr.page_size, dtype=np.int32), dtype=np.asarray(tr.dtype))
    meta["trace_sha256"] = trace_io.content_sha256(hashed)
    out["meta_json"] = np.array(json.dumps(meta, sort_keys=True))
    if tr.o_ref is not None:
        out["o_ref"] = tr.o_ref
    if extra:
        out.update(extra)
    keyed = {prefix + k: v for k, v in out.items()}
    if path is not None:
        np.savez(path, **keyed)
    return keyed


# ---------------------------------------------------------------------------
# Dev-only synthetic generator (deterministic, generated directly on device)
# ---------------------------------------------------------------------------

def _select_survivors(rng: np.random.Generator, L: int, n_keep: int, pattern: str,
                      cluster_len: int) -> np.ndarray:
    if n_keep <= 0:
        return np.zeros(0, dtype=np.int32)
    if n_keep >= L:
        return np.arange(L, dtype=np.int32)
    if pattern == "scattered":
        ids = rng.choice(L, size=n_keep, replace=False)
    elif pattern == "clustered":
        # Whole runs of `cluster_len` consecutive tokens, truncated to exactly n_keep.
        n_blocks = (L + cluster_len - 1) // cluster_len
        need = (n_keep + cluster_len - 1) // cluster_len
        blocks = np.sort(rng.choice(n_blocks, size=min(n_blocks, need + 1), replace=False))
        ids = np.concatenate([np.arange(b * cluster_len, min(L, (b + 1) * cluster_len)) for b in blocks])
        ids = ids[:n_keep]
        if ids.size < n_keep:  # pathological tail: top up with random remaining ids
            rest = np.setdiff1d(np.arange(L), ids)
            ids = np.concatenate([ids, rng.choice(rest, size=n_keep - ids.size, replace=False)])
    else:
        raise C.ContractError(f"Unknown eviction pattern {pattern!r}")
    return np.sort(ids).astype(np.int32)


def synthetic_config(B: int, L: int | Sequence[int], r: float, pattern: str, max_steps: int = 64,
                     seed: int = 20261122, dtype: str = "bfloat16", observation_order: str = "append_before_query",
                     page_size: int = 16, num_qo_heads: int = 32, num_kv_heads: int = 8, head_dim: int = 128,
                     permute_pages: bool = True, cluster_len: int = 64, split: str = "dev") -> Dict[str, object]:
    L_list = [int(L)] * B if isinstance(L, int) else [int(x) for x in L]
    if len(L_list) != B:
        raise C.ContractError("len(L) must equal B")
    return {
        "generator": SYNTHETIC_GENERATOR_VERSION, "B": B, "L_orig": L_list, "r": float(r),
        "pattern": pattern, "max_steps": int(max_steps), "seed": int(seed), "dtype": dtype,
        "observation_order": observation_order, "page_size": page_size, "num_qo_heads": num_qo_heads,
        "num_kv_heads": num_kv_heads, "head_dim": head_dim, "permute_pages": bool(permute_pages),
        "cluster_len": int(cluster_len), "split": split,
    }


def config_sha256(cfg: Dict[str, object]) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()


def make_synthetic_trace(cfg: Dict[str, object], device: str | torch.device = "cuda:0",
                         shard: Optional[Sequence[int]] = None) -> ReplayTrace:
    """Build a deterministic single-event synthetic trace on `device` (dev benchmarking only).

    Values are N(0, 1) (Q, K) and N(0, 1) (V); with d=128 and the default
    1/sqrt(d) scale, logits are O(1), safe for both fp16 and bf16.
    Determinism: survivors / page permutation use NumPy PCG64(seed); payloads use
    a torch generator seeded on `device` (bitwise reproducible on the same GPU
    model + torch version, which is all the dev traces require).

    ``shard=(start, stop)`` (E3 request sharding) keeps only sequences
    ``start..stop-1``: survivor sets are drawn for the full batch first and then
    sliced, so the shards of ``P`` ranks carry exactly the survivor counts of the
    ``P=1`` workload; payload values are drawn with ``seed + start`` (they do not
    affect cost).
    """
    B_full = int(cfg["B"])
    L_full = list(cfg["L_orig"])
    P = int(cfg["page_size"])
    Hq, Hk, d = int(cfg["num_qo_heads"]), int(cfg["num_kv_heads"]), int(cfg["head_dim"])
    S = int(cfg["max_steps"])
    dt = torch_dtype(str(cfg["dtype"]))
    rng = np.random.default_rng(int(cfg["seed"]))
    lo, hi = (0, B_full) if shard is None else (int(shard[0]), int(shard[1]))
    if not 0 <= lo < hi <= B_full:
        raise C.ContractError(f"invalid shard {shard} for B={B_full}")
    survivors_full = [
        _select_survivors(rng, L, int(round(float(cfg["r"]) * L)), str(cfg["pattern"]), int(cfg["cluster_len"]))
        for L in L_full
    ]
    survivors = survivors_full[lo:hi]
    L_orig = L_full[lo:hi]
    B = hi - lo
    gen = torch.Generator(device=device)
    gen.manual_seed(int(cfg["seed"]) + lo)
    N = int(sum(L_orig))

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.float32).to(dt)

    k_init, v_init = randn(N, Hk, d), randn(N, Hk, d)
    q, k_app, v_app = randn(S, B, Hq, d), randn(S, B, Hk, d), randn(S, B, Hk, d)

    n_pages = sum((L + P - 1) // P for L in L_orig)
    page_ids = rng.permutation(n_pages) if cfg["permute_pages"] else np.arange(n_pages)
    logical_pos_init = np.concatenate([np.arange(L, dtype=np.int32) for L in L_orig]) if N else np.zeros(0, np.int32)
    app_pos = np.stack([np.asarray(L_orig, dtype=np.int32) + s for s in range(S)])
    sha = config_sha256(cfg)
    L_tag = "x".join(sorted({f"{L // 1024}k" if L % 1024 == 0 else str(L) for L in L_orig}))
    trace_id = f"dev_synth_b{B_full}_l{L_tag}_r{int(round(100 * float(cfg['r'])))}_{cfg['pattern']}_s{cfg['seed']}"
    if shard is not None:
        trace_id += f"_shard{lo}-{hi}"
    tr = ReplayTrace(
        trace_id=trace_id, trace_sha256=sha, split=str(cfg["split"]), dtype=str(cfg["dtype"]),
        page_size=P, num_qo_heads=Hq, num_kv_heads=Hk, head_dim=d,
        observation_order=str(cfg["observation_order"]), L_orig=L_orig,
        k_init=k_init, v_init=v_init, logical_pos_init=logical_pos_init,
        init_page_ids=page_ids.astype(np.int32), q=q, k_app=k_app, v_app=v_app,
        q_logical_pos=app_pos.copy(), app_logical_pos=app_pos,
        events=[EvictionEvent(after_step=0, survivor_token_ids=survivors)],
        meta={"trace_source": "synthetic", "pattern": cfg["pattern"], "r": float(cfg["r"]),
              "B": B, "B_full": B_full, "shard": [lo, hi],
              "L_orig_max": max(L_orig) if L_orig else 0, "generator_cfg": cfg},
    )
    return tr


def kv_bytes_per_token(num_kv_heads: int, head_dim: int, elem_bytes: int = 2) -> int:
    """S_tok = 2 planes * H_kv * d * 2 B (= 4096 B for Qwen3-8B geometry)."""
    return 2 * num_kv_heads * head_dim * elem_bytes


def page_round(L: int, P: int) -> int:
    return int(math.ceil(L / P)) * P
