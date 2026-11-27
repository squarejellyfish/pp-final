"""Deterministic trace generator and immutable manifest builder (Impl-B).

    # Gate P1 fixture (9 cases x {bf16, fp16}, with o_ref):
    python src/trace_gen.py pilot --out fixtures/pilot_tiny_v1.npz

    # Production manifest: 16 dev + 8 held_out + 4 cal traces, max_steps=64:
    python src/trace_gen.py manifest --out-dir traces_generated/manifest_v1 [--oracle small]

    # One ad-hoc trace:
    python src/trace_gen.py one --L 8192 --B 1 --r 0.25 --pattern scattered --out /tmp/t.npz

Synthetic traces (``trace_source="synthetic"``): one eviction event before step 1
(``after_step=0``), ``append_before_query`` decode replay with ``max_steps`` appends, logical
positions ``0..L-1`` then ``L+t-1``, a random physical page permutation, and N(0,1) payloads on the
bfloat16 grid (stored as float16 to halve size; exact in both dtypes).

Eviction patterns (same survivor count ``round(r*L)`` per sequence):
  * ``scattered``: uniformly random subset of token ids.
  * ``clustered``: contiguous runs of ``cluster_len`` tokens (default 256 = 16 pages) chosen at
    random, plus one partial run for the remainder, so holes are long and page-aligned-ish.

Real traces (``trace_source="qwen3_8b_real"``): :func:`trace_from_capture` converts a captured
post-QK-norm / post-RoPE Q/K/V layer dump into the same format with survivors from
:func:`snapkv_survivors`.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import contracts as C  # noqa: E402
from cpu_oracle import attach_oracle  # noqa: E402
from trace_io import (Event, Trace, manifest_entry_from_trace, round_to_bf16_grid,  # noqa: E402
                      validate_trace, write_manifest, write_traces)

DEFAULT_SEED = 20261122
HORIZON_GRID = (1, 2, 4, 8, 16, 32, 64)
GRID_L = (8192, 32768, 65536)
GRID_B = (1, 4)
GRID_R = (0.25, 0.5)
GRID_PATTERN = ("clustered", "scattered")
# Spec 4.4 pre-declared target calibration corners.
CAL_CONFIGS = (
    (8192, 1, 0.25, "clustered"),
    (65536, 4, 0.5, "clustered"),
    (32768, 4, 0.25, "scattered"),
    (32768, 1, 0.5, "scattered"),
)
N_HELD_OUT = 8


@dataclass(frozen=True)
class TraceConfig:
    L: int
    B: int
    r: float
    pattern: str
    split: str = "dev"
    max_steps: int = 64
    page_size: int = 16
    num_qo_heads: int = 32
    num_kv_heads: int = 8
    head_dim: int = 128
    dtype: str = "bfloat16"
    observation_order: str = "append_before_query"
    cluster_len: int = 256
    seed: int = DEFAULT_SEED

    @property
    def config_id(self) -> str:
        return f"b{self.B}_l{self.L // 1024}k_r{int(round(self.r * 100))}_{self.pattern}"

    @property
    def trace_id(self) -> str:
        return f"{self.split}_{self.config_id}"

    @property
    def family_id(self) -> str:
        return f"fam_{self.split}_{self.config_id}"

    def rng_seed(self) -> int:
        h = hashlib.sha256(f"{self.seed}|{self.trace_id}".encode()).digest()
        return int.from_bytes(h[:8], "little")


# ---------------------------------------------------------------------------
# survivor selection
# ---------------------------------------------------------------------------

def select_survivors(rng: np.random.Generator, L: int, n_keep: int, pattern: str,
                     cluster_len: int = 256) -> np.ndarray:
    if not 0 <= n_keep <= L:
        raise C.ContractError(f"n_keep={n_keep} outside [0, {L}]")
    if pattern == "scattered":
        return np.sort(rng.choice(L, size=n_keep, replace=False)).astype(np.int32)
    if pattern == "clustered":
        n_blocks = (L + cluster_len - 1) // cluster_len
        sizes = np.full(n_blocks, cluster_len)
        sizes[-1] = L - cluster_len * (n_blocks - 1)
        order = rng.permutation(n_blocks)
        keep: List[np.ndarray] = []
        remaining = n_keep
        for blk in order:
            if remaining == 0:
                break
            take = min(int(sizes[blk]), remaining)
            start = int(blk) * cluster_len
            keep.append(np.arange(start, start + take))
            remaining -= take
        return np.sort(np.concatenate(keep)).astype(np.int32) if keep else np.zeros(0, np.int32)
    raise C.ContractError(f"unknown eviction pattern {pattern!r}")


def snapkv_survivors(q_obs: np.ndarray, k: np.ndarray, n_keep: int, sink: int = 4,
                     recent: int = 32) -> np.ndarray:
    """SnapKV-style survivor ids for one sequence from real post-RoPE activations.

    q_obs: [w, H_q, d] queries of the last ``w`` prefix tokens; k: [L, H_kv, d].
    Keeps ``sink`` first tokens and ``recent`` last tokens, then the highest attention mass
    (summed over observation queries and heads, GQA-contiguous mapping) until ``n_keep``.
    """
    L, hkv, d = k.shape
    hq = q_obs.shape[1]
    g = hq // hkv
    n_keep = min(n_keep, L)
    qg = q_obs.astype(np.float64).reshape(q_obs.shape[0], hkv, g, d)
    s = np.einsum("whgd,lhd->whgl", qg, k.astype(np.float64)) / np.sqrt(d)
    s -= s.max(axis=-1, keepdims=True)
    p = np.exp(s)
    p /= p.sum(axis=-1, keepdims=True)
    score = p.sum(axis=(0, 1, 2))
    forced = np.zeros(L, bool)
    forced[: min(sink, L)] = True
    forced[max(0, L - recent):] = True
    score = np.where(forced, np.inf, score)
    keep = np.argsort(-score, kind="stable")[:n_keep]
    return np.sort(keep).astype(np.int32)


# ---------------------------------------------------------------------------
# trace construction
# ---------------------------------------------------------------------------

def _payload(rng: np.random.Generator, shape, store_dtype) -> np.ndarray:
    return round_to_bf16_grid(rng.standard_normal(shape, dtype=np.float32)).astype(store_dtype)


def make_synthetic_trace(cfg: TraceConfig, store_dtype=np.float16, L_orig: Optional[Sequence[int]] = None) -> Trace:
    rng = np.random.default_rng(cfg.rng_seed())
    L = np.asarray(L_orig if L_orig is not None else [cfg.L] * cfg.B, dtype=np.int32)
    B, N, S = L.size, int(L.sum()), cfg.max_steps
    hq, hkv, d, P = cfg.num_qo_heads, cfg.num_kv_heads, cfg.head_dim, cfg.page_size
    n_pages = int(((L + P - 1) // P).sum())
    survivors = [select_survivors(rng, int(l), int(round(cfg.r * int(l))), cfg.pattern, cfg.cluster_len)
                 for l in L]
    app = np.stack([L + t for t in range(S)]).astype(np.int32)
    tr = Trace(
        trace_id=cfg.trace_id, split=cfg.split, dtype=cfg.dtype, page_size=P,
        num_qo_heads=hq, num_kv_heads=hkv, head_dim=d, observation_order=cfg.observation_order,
        L_orig=L,
        k_init=_payload(rng, (N, hkv, d), store_dtype),
        v_init=_payload(rng, (N, hkv, d), store_dtype),
        logical_pos_init=np.concatenate([np.arange(l, dtype=np.int32) for l in L]),
        init_page_ids=rng.permutation(n_pages).astype(np.int32),
        q=_payload(rng, (S, B, hq, d), store_dtype),
        k_app=_payload(rng, (S, B, hkv, d), store_dtype),
        v_app=_payload(rng, (S, B, hkv, d), store_dtype),
        q_logical_pos=app if cfg.observation_order == "append_before_query" else app - 1,
        app_logical_pos=app,
        events=[Event(0, survivors)],
        meta=dict(
            family_id=cfg.family_id, config_id=cfg.config_id, rng_seed=cfg.rng_seed(),
            generator_seed=cfg.seed, trace_source="synthetic", eviction_pattern=cfg.pattern,
            retention_target=cfg.r, L_nominal=cfg.L, horizon_grid_H=[h for h in HORIZON_GRID if h <= S],
            cluster_len=cfg.cluster_len if cfg.pattern == "clustered" else None,
        ),
    )
    validate_trace(tr)
    return tr


def trace_from_capture(trace_id: str, split: str, captures: Sequence[Dict[str, np.ndarray]],
                       r: float, max_steps: int = 64, dtype: str = "bfloat16", layer_idx: int = 0,
                       obs_window: int = 32, page_size: int = 16, seed: int = DEFAULT_SEED,
                       store_dtype=np.float16, **meta) -> Trace:
    """Build a ``qwen3_8b_real`` trace from per-prompt captures of one layer.

    Each capture holds ``q [T, H_q, d]``, ``k [T, H_kv, d]``, ``v [T, H_kv, d]`` (post q_norm/k_norm
    and RoPE, i.e. exactly what is written to the KV cache).  The first ``T - max_steps`` tokens
    form the cache that is evicted; the last ``max_steps`` tokens are replayed as decode steps
    (``append_before_query``).  Survivors come from :func:`snapkv_survivors` on the last
    ``obs_window`` prefix queries.
    """
    Ls, ks, vs, qs, kas, vas, survs = [], [], [], [], [], [], []
    for cap in captures:
        q, k, v = (round_to_bf16_grid(cap[x]) for x in ("q", "k", "v"))
        T = k.shape[0]
        L = T - max_steps
        if L <= obs_window:
            raise C.ContractError(f"capture too short: T={T}, max_steps={max_steps}")
        Ls.append(L)
        ks.append(k[:L]); vs.append(v[:L])
        qs.append(q[L:]); kas.append(k[L:]); vas.append(v[L:])
        survs.append(snapkv_survivors(q[L - obs_window:L], k[:L], int(round(r * L))))
    L = np.asarray(Ls, np.int32)
    hkv, d = ks[0].shape[1:]
    hq = qs[0].shape[1]
    n_pages = int(((L + page_size - 1) // page_size).sum())
    app = np.stack([L + t for t in range(max_steps)]).astype(np.int32)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}|{trace_id}".encode()).digest()[:8], "little"))
    tr = Trace(
        trace_id=trace_id, split=split, dtype=dtype, page_size=page_size,
        num_qo_heads=hq, num_kv_heads=hkv, head_dim=d, observation_order="append_before_query",
        L_orig=L,
        k_init=np.concatenate(ks).astype(store_dtype), v_init=np.concatenate(vs).astype(store_dtype),
        logical_pos_init=np.concatenate([np.arange(l, dtype=np.int32) for l in L]),
        init_page_ids=rng.permutation(n_pages).astype(np.int32),
        q=np.stack(qs, axis=1).astype(store_dtype),
        k_app=np.stack(kas, axis=1).astype(store_dtype),
        v_app=np.stack(vas, axis=1).astype(store_dtype),
        q_logical_pos=app, app_logical_pos=app,
        events=[Event(0, survs)],
        meta=dict(trace_source="qwen3_8b_real", layer_idx=layer_idx, eviction_pattern="snapkv",
                  retention_target=r, rng_seed=seed, family_id=meta.pop("family_id", f"fam_{trace_id}"),
                  horizon_grid_H=[h for h in HORIZON_GRID if h <= max_steps] or [max_steps], **meta),
    )
    validate_trace(tr)
    return tr


# ---------------------------------------------------------------------------
# manifest plan
# ---------------------------------------------------------------------------

def _balanced(chosen: Sequence[tuple], min_count: int = 2) -> bool:
    for axis, values in enumerate((GRID_L, GRID_B, GRID_R, GRID_PATTERN)):
        for val in values:
            if sum(1 for c in chosen if c[axis] == val) < min_count:
                return False
    return True


def default_plan(seed: int = DEFAULT_SEED, max_steps: int = 64, dtype: str = "bfloat16") -> List[TraceConfig]:
    """16 dev + 8 held_out grid cells (spec 5.1 E1) + 4 cal corners (spec 4.4), disjoint families.

    Held-out cells are drawn (seeded) from the 20 grid cells that are not calibration corners and
    must cover every L, B, r and pattern value at least twice.
    """
    grid = list(itertools.product(GRID_L, GRID_B, GRID_R, GRID_PATTERN))
    candidates = [c for c in grid if c not in CAL_CONFIGS]
    rng = np.random.default_rng(seed)
    for _ in range(10_000):
        pick = [candidates[i] for i in sorted(rng.choice(len(candidates), N_HELD_OUT, replace=False))]
        if _balanced(pick):
            break
    else:  # pragma: no cover
        raise RuntimeError("could not draw a balanced held-out set")
    held = set(pick)
    kw = dict(seed=seed, max_steps=max_steps, dtype=dtype)
    plan = [TraceConfig(*c, split="held_out" if c in held else "dev", **kw) for c in grid]
    plan += [TraceConfig(*c, split="cal", **kw) for c in CAL_CONFIGS]
    return plan


def build_manifest(out_dir: Path, plan: Sequence[TraceConfig], oracle: str = "none",
                   oracle_max_tokens: int = 8192, only_splits: Optional[Sequence[str]] = None,
                   verbose: bool = True) -> Path:
    out_dir = Path(out_dir)
    entries = []
    for cfg in plan:
        if only_splits and cfg.split not in only_splits:
            continue
        tr = make_synthetic_trace(cfg)
        if oracle == "all" or (oracle == "small" and int(tr.L_orig.max()) <= oracle_max_tokens):
            attach_oracle(tr)
        rel = f"{cfg.split}/{cfg.trace_id}.npz"
        write_traces(out_dir / rel, {"": tr})
        entries.append(manifest_entry_from_trace(tr, rel, has_oracle=tr.o_ref is not None,
                                                 survivor_counts=tr.events[0].counts()))
        if verbose:
            print(f"[trace_gen] {rel}  sha={entries[-1]['trace_sha256'][:12]}  oracle={tr.o_ref is not None}")
    return write_manifest(out_dir / "manifest_v1.json", entries, generator="src/trace_gen.py",
                          generator_seed=plan[0].seed if plan else None)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("pilot", help="write fixtures/pilot_tiny_v1.npz")
    p.add_argument("--out", default=str(HERE.parent / "fixtures" / "pilot_tiny_v1.npz"))

    m = sub.add_parser("manifest", help="write the production manifest and traces")
    m.add_argument("--out-dir", default=str(HERE.parent / "traces_generated" / "manifest_v1"))
    m.add_argument("--seed", type=int, default=DEFAULT_SEED)
    m.add_argument("--max-steps", type=int, default=64)
    m.add_argument("--dtype", default="bfloat16", choices=C.ALLOWED_DTYPES)
    m.add_argument("--oracle", default="none", choices=("none", "small", "all"))
    m.add_argument("--splits", default="", help="comma list, e.g. dev,cal (default: all)")
    m.add_argument("--dry-run", action="store_true", help="print the plan only")

    o = sub.add_parser("one", help="write one synthetic trace")
    o.add_argument("--L", type=int, required=True)
    o.add_argument("--B", type=int, default=1)
    o.add_argument("--r", type=float, required=True)
    o.add_argument("--pattern", default="scattered", choices=GRID_PATTERN)
    o.add_argument("--split", default="dev", choices=C.ALLOWED_SPLITS)
    o.add_argument("--max-steps", type=int, default=64)
    o.add_argument("--dtype", default="bfloat16", choices=C.ALLOWED_DTYPES)
    o.add_argument("--seed", type=int, default=DEFAULT_SEED)
    o.add_argument("--oracle", action="store_true")
    o.add_argument("--out", required=True)

    a = ap.parse_args(argv)
    if a.cmd == "pilot":
        from pilot_fixtures import build_pilot_traces
        traces = build_pilot_traces()
        write_traces(a.out, traces, compress=True)
        print(f"[trace_gen] wrote {len(traces)} cases to {a.out}")
        for prefix, tr in traces.items():
            print(f"  {prefix:<52} sha={tr.content_sha256()[:12]}"
                  + (f"  faults={tr.meta['fault_tolerance_excess']}" if tr.fault_cases else ""))
    elif a.cmd == "manifest":
        plan = default_plan(a.seed, a.max_steps, a.dtype)
        if a.dry_run:
            for c in plan:
                print(f"{c.split:<9} {c.trace_id}")
            return 0
        splits = [s for s in a.splits.split(",") if s] or None
        path = build_manifest(Path(a.out_dir), plan, oracle=a.oracle, only_splits=splits)
        print(f"[trace_gen] manifest: {path}")
    else:
        cfg = TraceConfig(a.L, a.B, a.r, a.pattern, split=a.split, max_steps=a.max_steps,
                          dtype=a.dtype, seed=a.seed)
        tr = make_synthetic_trace(cfg)
        if a.oracle:
            attach_oracle(tr)
        write_traces(a.out, {"": tr})
        print(json.dumps({"trace_id": tr.trace_id, "trace_sha256": tr.content_sha256(), "out": a.out}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
