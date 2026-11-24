"""Impl-B trace container, npz I/O, content hashing, and immutable-manifest validation.

NumPy + standard library only (no torch, no Impl-A code).

On-disk layout (one or more traces per ``.npz``; see ``docs/impl-b.md``) matches the layout
Impl-A's ``replay_trace.load_npz_trace`` reads (``docs/impl-a-runtime.md`` section 4):

    cases                                  1-D str array of prefixes (multi-case files only)
    <p>meta_json                           0-d str; JSON with trace_id, split, dtype, page_size,
                                           num_qo_heads, num_kv_heads, head_dim, observation_order,
                                           num_events, trace_sha256 (+ descriptive fields)
    <p>L_orig                              [B] int32
    <p>k_init, <p>v_init                   [sum L_orig, H_kv, d]  (token order, sequences concatenated)
    <p>logical_pos_init                    [sum L_orig] int32
    <p>init_page_ids                       [sum ceil(L_orig/P)] int32, distinct
    <p>q                                   [max_steps, B, H_q, d]
    <p>k_app, <p>v_app                     [max_steps, B, H_kv, d]
    <p>q_logical_pos, <p>app_logical_pos   [max_steps, B] int32
    <p>ev{e}_after_step                    0-d int32
    <p>ev{e}_surv_token_ids, ev{e}_surv_indptr   ragged int32, [B+1]
    <p>o_ref                               [max_steps, B, H_q, d] float64 (Impl-B oracle, optional)
    <p>expected_*                          optional per-arm metadata tables
    <p>fault_cases                         optional str array (faults that MUST fail on this case)

Step semantics (frozen here, shared with the oracle):
  * token ids: initial tokens of sequence b are ``0 .. L_orig[b]-1``; the token appended at step
    ``t`` (1-based) gets id ``L_orig[b] + t - 1``.
  * step t: ``append_before_query`` -> append(t), query(t); ``query_before_append`` -> query(t),
    append(t).  An event with ``after_step == s`` is applied after step s finishes
    (``s == 0``: before step 1).  Survivors must be tokens that are alive at that moment.
  * a query attends to alive tokens with ``logical_pos <= q_logical_pos``; ``validate_trace``
    additionally requires that this position filter removes nothing, so the Compact arm (which has
    no mask) and the Masked arm see the same token set.

Payloads are stored as float32 (fixtures) or float16 (large production traces).  Generators put
every payload value on the bfloat16 grid inside the binary16 normal range, so the stored values
are exactly representable in both float16 and bfloat16 and one oracle output serves both dtypes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

import contracts as C

INPUT_KEYS = (
    "L_orig",
    "k_init",
    "v_init",
    "logical_pos_init",
    "init_page_ids",
    "q",
    "k_app",
    "v_app",
    "q_logical_pos",
    "app_logical_pos",
)
META_REQUIRED = (
    "trace_id",
    "split",
    "dtype",
    "page_size",
    "num_qo_heads",
    "num_kv_heads",
    "head_dim",
    "observation_order",
    "num_events",
)


@dataclass
class Event:
    after_step: int
    survivor_token_ids: List[np.ndarray]  # per sequence, sorted unique int32

    def counts(self) -> List[int]:
        return [int(s.size) for s in self.survivor_token_ids]


@dataclass
class Trace:
    trace_id: str
    split: str
    dtype: str
    page_size: int
    num_qo_heads: int
    num_kv_heads: int
    head_dim: int
    observation_order: str
    L_orig: np.ndarray
    k_init: np.ndarray
    v_init: np.ndarray
    logical_pos_init: np.ndarray
    init_page_ids: np.ndarray
    q: np.ndarray
    k_app: np.ndarray
    v_app: np.ndarray
    q_logical_pos: np.ndarray
    app_logical_pos: np.ndarray
    events: List[Event]
    meta: Dict[str, object] = field(default_factory=dict)
    o_ref: Optional[np.ndarray] = None
    expected: Dict[str, np.ndarray] = field(default_factory=dict)
    fault_cases: Tuple[str, ...] = ()

    # ----------------------------------------------------------------- derived
    @property
    def B(self) -> int:
        return int(self.L_orig.shape[0])

    @property
    def max_steps(self) -> int:
        return int(self.q.shape[0])

    @property
    def group_size(self) -> int:
        return self.num_qo_heads // self.num_kv_heads

    def seq_indptr(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.L_orig, dtype=np.int64)])

    def pages_per_seq(self) -> np.ndarray:
        P = self.page_size
        return (self.L_orig.astype(np.int64) + P - 1) // P

    def page_indptr(self) -> np.ndarray:
        return np.concatenate([[0], np.cumsum(self.pages_per_seq())])

    def event_after(self, step: int) -> Optional[int]:
        for i, ev in enumerate(self.events):
            if ev.after_step == step:
                return i
        return None

    def content_sha256(self) -> str:
        return content_sha256(self.input_arrays())

    def input_arrays(self) -> Dict[str, np.ndarray]:
        """Arrays that define the trace (excludes oracle outputs and expectations)."""
        out = {k: np.asarray(getattr(self, k)) for k in INPUT_KEYS}
        out["observation_order"] = np.asarray(self.observation_order)
        out["page_size"] = np.asarray(self.page_size, dtype=np.int32)
        out["dtype"] = np.asarray(self.dtype)
        for e, ev in enumerate(self.events):
            ids, indptr = ragged_pack(ev.survivor_token_ids)
            out[f"ev{e}_after_step"] = np.asarray(ev.after_step, dtype=np.int32)
            out[f"ev{e}_surv_token_ids"] = ids
            out[f"ev{e}_surv_indptr"] = indptr
        return out


# ---------------------------------------------------------------------------
# Hashing and ragged helpers
# ---------------------------------------------------------------------------

def content_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Deterministic SHA-256 over (name, dtype, shape, bytes) of each array, sorted by name.

    Independent of zip packaging (``np.savez`` embeds timestamps, so file hashes are not stable).
    """
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        h.update(name.encode())
        h.update(b"\0")
        h.update(str(a.dtype.str if a.dtype.kind != "U" else "U").encode())
        h.update(b"\0")
        h.update(repr(tuple(a.shape)).encode())
        h.update(b"\0")
        if a.dtype.kind == "U":
            h.update("\x1f".join(map(str, a.reshape(-1).tolist())).encode())
        else:
            h.update(a.tobytes())
        h.update(b"\0")
    return h.hexdigest()


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def ragged_pack(seqs: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    indptr = np.zeros(len(seqs) + 1, dtype=np.int32)
    for i, s in enumerate(seqs):
        indptr[i + 1] = indptr[i] + int(np.asarray(s).size)
    flat = (np.concatenate([np.asarray(s, dtype=np.int32) for s in seqs])
            if seqs else np.zeros(0, dtype=np.int32))
    return flat.astype(np.int32), indptr


def ragged_unpack(flat: np.ndarray, indptr: np.ndarray) -> List[np.ndarray]:
    return [np.asarray(flat[indptr[i]:indptr[i + 1]], dtype=np.int32) for i in range(len(indptr) - 1)]


def round_to_bf16_grid(x: np.ndarray, flush_below: float = 2.0 ** -14) -> np.ndarray:
    """Round float values to the nearest bfloat16 (ties to even), flushing |x| < 2^-14 to 0.

    Result is float32 and exactly representable in bfloat16 *and* (inside +-65504) in float16.
    """
    f = np.ascontiguousarray(x, dtype=np.float32)
    if np.any(~np.isfinite(f)) or np.any(np.abs(f) > 65000.0):
        raise C.ContractError("values must be finite and within the binary16 range")
    u = f.view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    out = u.astype(np.uint32).view(np.float32).copy()
    out[np.abs(out) < flush_below] = 0.0
    return out


def is_exact_in_half_dtypes(x: np.ndarray) -> bool:
    f = np.asarray(x, dtype=np.float32)
    return bool(np.array_equal(f.astype(np.float16).astype(np.float32), f)
                and np.array_equal(round_to_bf16_grid(f, flush_below=0.0), f))


# ---------------------------------------------------------------------------
# Schedule (shared step semantics)
# ---------------------------------------------------------------------------

def iter_schedule(tr: Trace) -> Iterator[Tuple[str, int]]:
    """Yield ("evict", e), ("append", t), ("query", t) in execution order (t is 1-based)."""
    e0 = tr.event_after(0)
    if e0 is not None:
        yield ("evict", e0)
    for t in range(1, tr.max_steps + 1):
        if tr.observation_order == "append_before_query":
            yield ("append", t)
            yield ("query", t)
        else:
            yield ("query", t)
            yield ("append", t)
        e = tr.event_after(t)
        if e is not None:
            yield ("evict", e)


# ---------------------------------------------------------------------------
# npz read / write
# ---------------------------------------------------------------------------

def _trace_meta(tr: Trace) -> Dict[str, object]:
    meta = dict(tr.meta)
    meta.update(
        trace_id=tr.trace_id,
        split=tr.split,
        dtype=tr.dtype,
        page_size=int(tr.page_size),
        num_qo_heads=int(tr.num_qo_heads),
        num_kv_heads=int(tr.num_kv_heads),
        head_dim=int(tr.head_dim),
        observation_order=tr.observation_order,
        num_events=len(tr.events),
        max_steps=tr.max_steps,
        trace_sha256=tr.content_sha256(),
        schema_version=C.SCHEMA_VERSION,
    )
    return meta


def trace_to_arrays(tr: Trace, prefix: str = "") -> Dict[str, np.ndarray]:
    arrays = {}
    for k, v in tr.input_arrays().items():
        if k in ("observation_order", "page_size", "dtype"):
            continue  # carried in meta_json
        arrays[prefix + k] = v
    arrays[prefix + "meta_json"] = np.asarray(json.dumps(_trace_meta(tr), sort_keys=True))
    if tr.o_ref is not None:
        arrays[prefix + "o_ref"] = np.asarray(tr.o_ref, dtype=np.float64)
    for k, v in tr.expected.items():
        arrays[prefix + k] = np.asarray(v)
    if tr.fault_cases:
        arrays[prefix + "fault_cases"] = np.asarray(list(tr.fault_cases))
    return arrays


def write_traces(path: Path | str, traces: Mapping[str, Trace], compress: bool = False) -> Path:
    """Write one or more traces. A single trace with prefix "" is written without ``cases``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    prefixes = list(traces)
    if prefixes != [""]:
        for p in prefixes:
            if not p or not p.endswith("/"):
                raise C.ContractError(f"multi-case prefixes must be non-empty and end with '/': {p!r}")
        arrays["cases"] = np.asarray(prefixes)
    for p, tr in traces.items():
        arrays.update(trace_to_arrays(tr, p))
    (np.savez_compressed if compress else np.savez)(path, **arrays)
    return path


def list_cases(path: Path | str) -> List[str]:
    with np.load(path, allow_pickle=False) as z:
        return [str(c) for c in z["cases"]] if "cases" in z.files else [""]


def read_trace(path: Path | str, prefix: str = "", validate: bool = True) -> Trace:
    with np.load(path, allow_pickle=False) as z:
        def g(k: str) -> np.ndarray:
            return z[prefix + k]

        meta = json.loads(str(g("meta_json")))
        missing = [k for k in META_REQUIRED if k not in meta]
        if missing:
            raise C.ContractError(f"{prefix}meta_json missing {missing}")
        events = [
            Event(int(g(f"ev{e}_after_step")), ragged_unpack(g(f"ev{e}_surv_token_ids"), g(f"ev{e}_surv_indptr")))
            for e in range(int(meta["num_events"]))
        ]
        expected = {k[len(prefix):]: z[k] for k in z.files
                    if k.startswith(prefix + "expected_")}
        fk = prefix + "fault_cases"
        tr = Trace(
            trace_id=str(meta["trace_id"]),
            split=str(meta["split"]),
            dtype=str(meta["dtype"]),
            page_size=int(meta["page_size"]),
            num_qo_heads=int(meta["num_qo_heads"]),
            num_kv_heads=int(meta["num_kv_heads"]),
            head_dim=int(meta["head_dim"]),
            observation_order=str(meta["observation_order"]),
            L_orig=np.asarray(g("L_orig"), dtype=np.int32),
            k_init=g("k_init"),
            v_init=g("v_init"),
            logical_pos_init=np.asarray(g("logical_pos_init"), dtype=np.int32),
            init_page_ids=np.asarray(g("init_page_ids"), dtype=np.int32),
            q=g("q"),
            k_app=g("k_app"),
            v_app=g("v_app"),
            q_logical_pos=np.asarray(g("q_logical_pos"), dtype=np.int32),
            app_logical_pos=np.asarray(g("app_logical_pos"), dtype=np.int32),
            events=events,
            meta=meta,
            o_ref=np.asarray(g("o_ref"), dtype=np.float64) if prefix + "o_ref" in z.files else None,
            expected=expected,
            fault_cases=tuple(str(x) for x in z[fk]) if fk in z.files else (),
        )
    if validate:
        validate_trace(tr)
        recorded = meta.get("trace_sha256")
        if recorded is not None and recorded != tr.content_sha256():
            raise C.ContractError(f"{prefix or path}: trace_sha256 mismatch (content changed after hashing)")
    return tr


# ---------------------------------------------------------------------------
# Trace validation
# ---------------------------------------------------------------------------

def validate_trace(tr: Trace) -> None:
    """Reject structurally or semantically invalid traces (spec 2.3 ``trace_io`` row)."""
    err = C.ContractError
    if tr.observation_order not in C.ALLOWED_OBS_ORDERS:
        raise err(f"invalid observation_order {tr.observation_order!r}")
    if tr.split not in C.ALLOWED_SPLITS:
        raise err(f"invalid split {tr.split!r}")
    if tr.dtype not in C.ALLOWED_DTYPES:
        raise err(f"invalid dtype {tr.dtype!r}")
    if tr.page_size <= 0 or tr.head_dim <= 0 or tr.num_kv_heads <= 0:
        raise err("page_size, head_dim and num_kv_heads must be positive")
    if tr.num_qo_heads % tr.num_kv_heads:
        raise err("num_qo_heads must be a multiple of num_kv_heads")
    B, S, N = tr.B, tr.max_steps, int(tr.L_orig.sum())
    if B <= 0 or S <= 0:
        raise err("trace needs B >= 1 and max_steps >= 1")
    if np.any(tr.L_orig < 0):
        raise err("L_orig must be non-negative")
    Hkv, Hq, d = tr.num_kv_heads, tr.num_qo_heads, tr.head_dim
    shapes = {
        "k_init": (N, Hkv, d), "v_init": (N, Hkv, d), "logical_pos_init": (N,),
        "q": (S, B, Hq, d), "k_app": (S, B, Hkv, d), "v_app": (S, B, Hkv, d),
        "q_logical_pos": (S, B), "app_logical_pos": (S, B),
        "init_page_ids": (int(tr.pages_per_seq().sum()),),
    }
    for name, shp in shapes.items():
        got = tuple(np.asarray(getattr(tr, name)).shape)
        if got != shp:
            raise err(f"{name} must have shape {shp}, got {got}")
    for name in ("k_init", "v_init", "q", "k_app", "v_app"):
        a = getattr(tr, name)
        if a.dtype.kind != "f":
            raise err(f"{name} must be floating point")
        if a.size and not np.isfinite(a).all():
            raise err(f"{name} contains NaN/Inf")
    if tr.o_ref is not None:
        if tr.o_ref.shape != (S, B, Hq, d):
            raise err(f"o_ref must have shape {(S, B, Hq, d)}")
        if not np.isfinite(tr.o_ref).all():
            raise err("o_ref contains NaN/Inf")
    pages = tr.init_page_ids
    if pages.size and (pages.min() < 0 or np.unique(pages).size != pages.size):
        raise err("init_page_ids must be distinct and non-negative")
    if not tr.events:
        raise err("trace has no eviction events")
    steps = [ev.after_step for ev in tr.events]
    if steps != sorted(set(steps)) or steps[0] < 0 or steps[-1] >= S:
        raise err(f"event after_step values must be strictly increasing in [0, {S}): {steps}")
    for f in tr.fault_cases:
        if f not in ("rope", "gqa_strided"):
            raise err(f"unknown fault case {f!r}")

    # Semantic walk: survivors alive at eviction, position filter removes nothing at query time.
    sp = tr.seq_indptr()
    alive = [dict(zip(range(int(tr.L_orig[b])), tr.logical_pos_init[sp[b]:sp[b + 1]].tolist()))
             for b in range(B)]
    for b in range(B):
        if len(set(alive[b].values())) != len(alive[b]):
            raise err(f"seq {b}: duplicate logical positions in initial tokens")
    for op, i in iter_schedule(tr):
        if op == "append":
            for b in range(B):
                tid = int(tr.L_orig[b]) + i - 1
                pos = int(tr.app_logical_pos[i - 1, b])
                if pos in alive[b].values():
                    raise err(f"seq {b} step {i}: appended logical_pos {pos} duplicates a live token")
                alive[b][tid] = pos
        elif op == "query":
            for b in range(B):
                qp = int(tr.q_logical_pos[i - 1, b])
                if alive[b] and max(alive[b].values()) > qp:
                    raise err(f"seq {b} step {i}: live token with logical_pos > q_logical_pos {qp} "
                              "(Compact and Masked would see different token sets)")
        else:
            ev = tr.events[i]
            if len(ev.survivor_token_ids) != B:
                raise err(f"event {i} must list survivors for all {B} sequences")
            for b, ids in enumerate(ev.survivor_token_ids):
                if ids.size and np.any(np.diff(ids) <= 0):
                    raise err(f"event {i} seq {b}: survivor ids must be sorted ascending and unique")
                missing = [int(t) for t in ids if int(t) not in alive[b]]
                if missing:
                    raise err(f"event {i} seq {b}: survivors {missing[:5]} are not alive tokens")
                alive[b] = {int(t): alive[b][int(t)] for t in ids}


# ---------------------------------------------------------------------------
# Immutable manifest (manifest_v1.json)
# ---------------------------------------------------------------------------

MANIFEST_ENTRY_FIELDS = tuple(f for f in C.TraceManifestEntry.__dataclass_fields__)


def manifest_entry_from_trace(tr: Trace, path: str, **extra) -> Dict[str, object]:
    m = tr.meta
    entry: Dict[str, object] = {
        "schema_version": C.SCHEMA_VERSION,
        "trace_id": tr.trace_id,
        "family_id": str(m.get("family_id", tr.trace_id)),
        "split": tr.split,
        "rng_seed": int(m.get("rng_seed", 0)),
        "dtype": tr.dtype,
        "kv_layout": "NHD_tuple",
        "page_size": tr.page_size,
        "num_qo_heads": tr.num_qo_heads,
        "num_kv_heads": tr.num_kv_heads,
        "head_dim": tr.head_dim,
        "batch_size": tr.B,
        "horizon_grid_H": list(m.get("horizon_grid_H", [tr.max_steps])),
        "observation_order": tr.observation_order,
        "eviction_pattern": str(m.get("eviction_pattern", "custom")),
        "retention_target": float(m.get("retention_target", 0.0)),
        "max_steps": tr.max_steps,
        "trace_sha256": tr.content_sha256(),
        "trace_source": str(m.get("trace_source", "synthetic")),
        "model_name": str(m.get("model_name", "Qwen/Qwen3-8B")),
        "layer_idx": m.get("layer_idx"),
        "path": path,
        "seq_orig_lens": [int(x) for x in tr.L_orig],
        "events": [
            {
                "event_step": ev.after_step,
                "coordinate_system": "immutable_token_id",
                "survivor_counts": ev.counts(),
            }
            for ev in tr.events
        ],
    }
    for k in ("L_nominal", "config_id"):
        if k in m:
            entry[k] = m[k]
    entry.update(extra)
    return entry


def _entry_dataclass(entry: Mapping[str, object]) -> C.TraceManifestEntry:
    kw = {k: entry[k] for k in MANIFEST_ENTRY_FIELDS if k in entry}
    kw["horizon_grid_H"] = tuple(kw["horizon_grid_H"])
    return C.TraceManifestEntry(**kw)


def write_manifest(path: Path | str, entries: Sequence[Mapping[str, object]], **header) -> Path:
    path = Path(path)
    doc = {"schema_version": C.SCHEMA_VERSION, "manifest_version": "v1", **header,
           "entries": list(entries)}
    validate_manifest_doc(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2, sort_keys=False) + "\n")
    return path


def load_manifest(path: Path | str) -> Dict[str, object]:
    doc = json.loads(Path(path).read_text())
    validate_manifest_doc(doc)
    return doc


def validate_manifest_doc(doc: Mapping[str, object]) -> None:
    entries = doc.get("entries")
    if not isinstance(entries, list) or not entries:
        raise C.ContractError("manifest must have a non-empty 'entries' list")
    keys = set()
    for e in entries:
        key = (e["trace_id"], e["trace_sha256"])
        if key in keys:
            raise C.ContractError(f"duplicate manifest key {key}")
        keys.add(key)
    C.validate_manifest_splits([_entry_dataclass(e) for e in entries])


def verify_manifest_files(manifest_path: Path | str, check_oracle: bool = False) -> List[str]:
    """Re-read every trace, recompute content hashes and compare to the manifest. Returns trace ids."""
    manifest_path = Path(manifest_path)
    doc = load_manifest(manifest_path)
    seen = []
    for e in doc["entries"]:
        p = manifest_path.parent / str(e["path"])
        prefix = str(e.get("prefix", ""))
        tr = read_trace(p, prefix)
        if tr.trace_id != e["trace_id"]:
            raise C.ContractError(f"{p}: trace_id {tr.trace_id!r} != manifest {e['trace_id']!r}")
        if tr.split != e["split"]:
            raise C.ContractError(f"{p}: split {tr.split!r} != manifest {e['split']!r}")
        if tr.content_sha256() != e["trace_sha256"]:
            raise C.ContractError(f"{p}: content sha256 differs from manifest")
        if check_oracle and tr.o_ref is None:
            raise C.ContractError(f"{p}: missing o_ref")
        seen.append(tr.trace_id)
    return seen


def manifest_index(doc: Mapping[str, object]) -> Dict[str, Mapping[str, object]]:
    return {str(e["trace_id"]): e for e in doc["entries"]}


def validate_rows_against_manifest(rows: Sequence[Mapping[str, object]],
                                   doc: Mapping[str, object]) -> None:
    """Every result row must reference a manifest trace with the same sha256 and split."""
    idx = manifest_index(doc)
    for r in rows:
        tid = str(r["trace_id"])
        if tid not in idx:
            raise C.ContractError(f"result row references unknown trace_id {tid!r}")
        e = idx[tid]
        if str(r["trace_sha256"]) != e["trace_sha256"]:
            raise C.ContractError(f"{tid}: result trace_sha256 does not match manifest")
        if "split" in r and str(r["split"]) != e["split"]:
            raise C.ContractError(f"{tid}: result split {r['split']!r} != manifest {e['split']!r}")
        if "H" in r and int(r["H"]) > int(e["max_steps"]):
            raise C.ContractError(f"{tid}: H={r['H']} exceeds max_steps={e['max_steps']}")
