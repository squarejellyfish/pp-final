#!/usr/bin/env python3
"""Offline Qwen/Qwen3-8B GPU trace capture (post-QK-Norm + post-RoPE, native 8k / 32k).

Runs ``Qwen/Qwen3-8B`` once on 1x RTX 4090 (~0.2 GPU-h) over long-context prompts, hooks
selected Transformer layers (default: early/mid/late = 0, 17, 35) to capture post-``q_norm`` /
post-``k_norm`` and post-RoPE ``Q, K, V`` tensors before KV-cache write, verifies bit-exact
agreement against HuggingFace's ``DynamicCache`` on a short prefix, and converts captures into
immutable ``qwen3_8b_real`` traces via ``src/trace_gen.py::trace_from_capture`` (SnapKV-style
survivor selection).

Memory note (24 GiB RTX 4090):
    Calls ``model.model(...)`` (backbone only, skipping ``lm_head``) with ``use_cache=False`` and
    ``attn_implementation="sdpa"`` one prompt at a time (``B=1`` on GPU), offloading only the
    selected layers to CPU immediately.  This avoids materializing the ~10 GiB ``[32832, 151936]``
    vocab logits tensor so 32k capture fits inside 24 GiB VRAM (~17 GiB peak).

Examples:
    # From local text files (offline CSIE host):
    python scripts/capture_qwen3_traces.py --text-dir /path/to/texts \\
        --lengths 8192,32768 --batch-sizes 1 --ratios 0.25,0.5 --layers 0,17,35 \\
        --out-dir traces_generated/qwen3_real_v1

    # From a HuggingFace dataset:
    python scripts/capture_qwen3_traces.py --dataset wikitext --dataset-config wikitext-103-raw-v1 \\
        --dataset-split test --lengths 8192,32768 --batch-sizes 1,4 --ratios 0.25,0.5 \\
        --out-dir traces_generated/qwen3_real_v1
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import contracts as C  # noqa: E402
import result_export as RX  # noqa: E402
from cpu_oracle import attach_oracle  # noqa: E402
from trace_gen import DEFAULT_SEED, trace_from_capture  # noqa: E402
from trace_io import manifest_entry_from_trace, write_manifest, write_traces  # noqa: E402

DEFAULT_MODEL = "Qwen/Qwen3-8B"
DEFAULT_LAYERS = (0, 17, 35)
DEFAULT_LENGTHS = (8192, 32768)
DEFAULT_RATIOS = (0.25, 0.5)


# ---------------------------------------------------------------------------
# Pure CPU helpers (unit-tested without torch / transformers)
# ---------------------------------------------------------------------------

def slice_token_streams(
    token_ids: Sequence[int],
    count: int,
    total_len: int,
    *,
    allow_wrap: bool = False,
) -> List[List[int]]:
    """Slice ``count`` disjoint token streams of exact length ``total_len``."""
    if count < 1 or total_len < 1:
        raise C.ContractError(f"count ({count}) and total_len ({total_len}) must be positive")
    ids = [int(t) for t in token_ids]
    need = count * total_len
    if len(ids) < need:
        if not allow_wrap or not ids:
            raise C.ContractError(
                f"Need {need} tokens ({count} x {total_len}), got {len(ids)}. "
                "Supply a longer corpus or pass --allow-wrap."
            )
        reps = (need + len(ids) - 1) // len(ids)
        ids = (ids * reps)[:need]
    return [ids[i * total_len : (i + 1) * total_len] for i in range(count)]


def build_real_traces_and_manifest(
    captures_by_length: Mapping[int, Mapping[int, Sequence[Mapping[str, np.ndarray]]]],
    out_dir: Path | str,
    *,
    batch_sizes: Sequence[int] = (1,),
    ratios: Sequence[float] = DEFAULT_RATIOS,
    split: str = "held_out",
    max_steps: int = 64,
    dtype: str = "bfloat16",
    obs_window: int = 32,
    seed: int = DEFAULT_SEED,
    oracle_max_L: int = 8192,
    model_name: str = DEFAULT_MODEL,
    prompt_source: str = "text",
) -> Tuple[Path, List[Dict[str, object]]]:
    """Convert captured ``{L: {layer_idx: [cap_0, ...]}}`` arrays into frozen traces + manifest."""
    if split not in C.ALLOWED_SPLITS:
        raise C.ContractError(f"Invalid split {split!r}")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, object]] = []
    for L in sorted(captures_by_length):
        by_layer = captures_by_length[L]
        for layer_idx in sorted(by_layer):
            if not (0 <= layer_idx < C.QWEN3_8B_NUM_LAYERS):
                raise C.ContractError(f"layer_idx {layer_idx} outside [0, {C.QWEN3_8B_NUM_LAYERS})")
            caps = list(by_layer[layer_idx])
            for B in batch_sizes:
                if len(caps) < B:
                    raise C.ContractError(
                        f"L={L} layer={layer_idx}: need B={B} prompt captures, have {len(caps)}"
                    )
                selected = caps[:B]
                for r in ratios:
                    r_tag = int(round(float(r) * 100))
                    l_tag = f"{L // 1024}k" if L % 1024 == 0 else str(L)
                    trace_id = f"{split}_qwen3_l{layer_idx:02d}_b{B}_{l_tag}_r{r_tag}_snapkv"
                    family_id = f"fam_{trace_id}"
                    tr = trace_from_capture(
                        trace_id=trace_id,
                        split=split,
                        captures=selected,
                        r=float(r),
                        max_steps=max_steps,
                        dtype=dtype,
                        layer_idx=layer_idx,
                        obs_window=obs_window,
                        seed=seed,
                        model_name=model_name,
                        prompt_source=prompt_source,
                        family_id=family_id,
                        L_nominal=L,
                    )
                    if oracle_max_L > 0 and L <= oracle_max_L:
                        attach_oracle(tr)
                    rel = f"{split}/{trace_id}.npz"
                    write_traces(out_dir / rel, {"": tr})
                    entry = manifest_entry_from_trace(
                        tr, rel, has_oracle=tr.o_ref is not None, survivor_counts=tr.events[0].counts()
                    )
                    entries.append(entry)
    manifest_path = write_manifest(
        out_dir / "manifest_qwen3_real.json",
        entries,
        generator="scripts/capture_qwen3_traces.py",
        generator_seed=seed,
    )
    return manifest_path, entries


# ---------------------------------------------------------------------------
# PyTorch / HuggingFace Qwen3-8B capture hook (lazy imports)
# ---------------------------------------------------------------------------

def _extract_cache_kv(past_key_values, layer_idx: int):
    """Support both legacy ``DynamicCache.key_cache`` and newer ``.layers[i].keys`` APIs."""
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        return past_key_values.key_cache[layer_idx], past_key_values.value_cache[layer_idx]
    if hasattr(past_key_values, "layers"):
        layer_cache = past_key_values.layers[layer_idx]
        return layer_cache.keys, layer_cache.values
    return past_key_values[layer_idx][0], past_key_values[layer_idx][1]


def _make_qwen3_attn_pre_hook(
    layer_idx: int,
    apply_rotary_fn: Callable,
    sink: Dict[int, Dict[str, np.ndarray]],
    keep_device_tensors: Optional[Dict[int, Tuple[object, object]]] = None,
):
    """Forward pre-hook on ``Qwen3Attention`` capturing post-QK-Norm & post-RoPE ``Q, K, V``."""
    import torch

    def _hook(module, args, kwargs):
        hidden_states = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        position_embeddings = kwargs.get("position_embeddings")
        if position_embeddings is None:
            # Positional fallback: Qwen3Attention.forward(hidden_states, position_embeddings, ...)
            if len(args) < 2:
                raise RuntimeError(
                    f"Layer {layer_idx}: position_embeddings not passed to self_attn; "
                    "check transformers version for Qwen3Attention.forward signature."
                )
            position_embeddings = args[1]
        cos, sin = position_embeddings
        with torch.no_grad():
            input_shape = hidden_states.shape[:-1]
            head_dim = getattr(module, "head_dim", hidden_states.shape[-1] // module.config.num_attention_heads)
            hidden_shape = (*input_shape, -1, head_dim)
            q = module.q_proj(hidden_states).view(hidden_shape)
            k = module.k_proj(hidden_states).view(hidden_shape)
            v = module.v_proj(hidden_states).view(hidden_shape)
            if hasattr(module, "q_norm") and module.q_norm is not None:
                q = module.q_norm(q)
            if hasattr(module, "k_norm") and module.k_norm is not None:
                k = module.k_norm(k)
            q = q.transpose(1, 2)  # [B, H_q, T, d]
            k = k.transpose(1, 2)  # [B, H_kv, T, d]
            v = v.transpose(1, 2)  # [B, H_kv, T, d]
            q, k = apply_rotary_fn(q, k, cos, sin)
            if keep_device_tensors is not None:
                keep_device_tensors[layer_idx] = (k.detach(), v.detach())
            # Batch size is 1 per capture pass -> squeeze batch to [T, H, d] on CPU immediately.
            sink[layer_idx] = {
                "q": q[0].transpose(0, 1).detach().to(torch.float32).cpu().numpy(),
                "k": k[0].transpose(0, 1).detach().to(torch.float32).cpu().numpy(),
                "v": v[0].transpose(0, 1).detach().to(torch.float32).cpu().numpy(),
            }

    return _hook


def verify_hook_against_dynamic_cache(
    backbone,
    layers: Sequence[int],
    apply_rotary_fn: Callable,
    sample_ids: Sequence[int],
    device,
) -> None:
    """Assert bit-exact K/V match between our pre-hook and HF DynamicCache on a short prefix."""
    import torch

    prefix = torch.tensor([list(sample_ids[:32])], dtype=torch.long, device=device)
    sink: Dict[int, Dict[str, np.ndarray]] = {}
    dev_kv: Dict[int, Tuple[object, object]] = {}
    handles = [
        backbone.layers[i].self_attn.register_forward_pre_hook(
            _make_qwen3_attn_pre_hook(i, apply_rotary_fn, sink, keep_device_tensors=dev_kv),
            with_kwargs=True,
        )
        for i in layers
    ]
    try:
        with torch.no_grad():
            out = backbone(input_ids=prefix, use_cache=True)
        pkv = out.past_key_values
        for i in layers:
            cache_k, cache_v = _extract_cache_kv(pkv, i)
            hook_k, hook_v = dev_kv[i]
            if not torch.equal(hook_k, cache_k) or not torch.equal(hook_v, cache_v):
                max_dk = float((hook_k.float() - cache_k.float()).abs().max().item())
                max_dv = float((hook_v.float() - cache_v.float()).abs().max().item())
                raise RuntimeError(
                    f"Layer {i} hook mismatch vs DynamicCache: max|dK|={max_dk:.3g}, max|dV|={max_dv:.3g}"
                )
    finally:
        for h in handles:
            h.remove()


def _load_token_stream(args, tokenizer, min_tokens: int) -> Tuple[List[int], str]:
    if args.synthetic_tokens:
        rng = np.random.default_rng(args.seed)
        vocab = int(getattr(tokenizer, "vocab_size", 151936))
        ids = rng.integers(100, max(101, vocab - 100), size=min_tokens).tolist()
        return ids, "synthetic_tokens"
    if args.text_dir:
        root = Path(args.text_dir)
        files = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".txt", ".md"))
        if not files:
            raise SystemExit(f"No .txt/.md files found under {root}")
        ids: List[int] = []
        for fp in files:
            text = fp.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                ids.extend(tokenizer.encode(text, add_special_tokens=False))
            if len(ids) >= min_tokens:
                break
        return ids, f"text_dir:{root.name}"
    if args.dataset:
        from datasets import load_dataset  # type: ignore

        ds = load_dataset(args.dataset, args.dataset_config or None, split=args.dataset_split)
        ids = []
        col = args.text_column
        for row in ds:
            text = row.get(col, "")
            if isinstance(text, str) and text.strip():
                ids.extend(tokenizer.encode(text, add_special_tokens=False))
            if len(ids) >= min_tokens:
                break
        return ids, f"hf:{args.dataset}"
    raise SystemExit("Pass one prompt source: --text-dir PATH, --dataset NAME, or --synthetic-tokens")


def run_gpu_capture(args) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb  # type: ignore

    t0 = time.perf_counter()
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    lengths = [int(x) for x in args.lengths.split(",") if x.strip()]
    batch_sizes = [int(x) for x in args.batch_sizes.split(",") if x.strip()]
    ratios = [float(x) for x in args.ratios.split(",") if x.strip()]
    max_B = max(batch_sizes)
    total_tokens_needed = sum(max_B * (L + args.max_steps) for L in lengths)

    print(f"[capture] loading tokenizer & {args.model} on {device} (bf16, sdpa)", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.local_files_only)
    token_stream, prompt_source = _load_token_stream(args, tokenizer, total_tokens_needed)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=args.local_files_only,
    )
    model.eval()
    backbone = model.model.to(device)
    # Drop lm_head so we never allocate [T, vocab] logits at 32k context.
    del model
    torch.cuda.empty_cache()

    print(f"[capture] verifying post-QK-Norm + post-RoPE hook against DynamicCache on layers {layers}", flush=True)
    verify_hook_against_dynamic_cache(backbone, layers, apply_rotary_pos_emb, token_stream, device)
    print("[capture] DynamicCache bit-exact K/V check PASSED", flush=True)

    captures_by_length: Dict[int, Dict[int, List[Dict[str, np.ndarray]]]] = {
        L: {i: [] for i in layers} for L in lengths
    }
    offset = 0
    for L in lengths:
        T = L + args.max_steps
        need = max_B * T
        streams = slice_token_streams(token_stream[offset:], max_B, T, allow_wrap=args.allow_wrap)
        offset += need if len(token_stream) - offset >= need else 0
        for b, seq_ids in enumerate(streams):
            sink: Dict[int, Dict[str, np.ndarray]] = {}
            handles = [
                backbone.layers[i].self_attn.register_forward_pre_hook(
                    _make_qwen3_attn_pre_hook(i, apply_rotary_pos_emb, sink),
                    with_kwargs=True,
                )
                for i in layers
            ]
            try:
                inp = torch.tensor([seq_ids], dtype=torch.long, device=device)
                with torch.no_grad():
                    backbone(input_ids=inp, use_cache=False)
                torch.cuda.synchronize(device)
            finally:
                for h in handles:
                    h.remove()
            for i in layers:
                captures_by_length[L][i].append(sink[i])
            print(f"[capture] L={L} prompt {b + 1}/{max_B} done (T={T}, layers={layers})", flush=True)

    manifest_path, entries = build_real_traces_and_manifest(
        captures_by_length,
        args.out_dir,
        batch_sizes=batch_sizes,
        ratios=ratios,
        split=args.split,
        max_steps=args.max_steps,
        dtype=args.dtype,
        obs_window=args.obs_window,
        seed=args.seed,
        oracle_max_L=args.oracle_max_L,
        model_name=args.model,
        prompt_source=prompt_source,
    )
    wall_s = time.perf_counter() - t0
    run_id = f"{dt.datetime.now():%Y%m%d_%H%M%S}_qwen3_capture_{uuid.uuid4().hex[:6]}"
    RX.append_ledger(
        Path(args.out_dir) / "gpu_ledger.csv",
        C.GpuLedgerRow(
            run_id=run_id,
            env_id=args.env_id or "qwen3_capture",
            resource_id=args.resource_id or f"local_gpu{device.index or 0}",
            exp_id=args.exp_id,
            num_active_gpus=1,
            wall_s=round(wall_s, 3),
            notes=f"capture {args.model} L={lengths} layers={layers} n_traces={len(entries)} src={prompt_source}",
        ),
    )
    print(json.dumps({
        "manifest": str(manifest_path),
        "n_traces": len(entries),
        "wall_s": round(wall_s, 2),
        "prompt_source": prompt_source,
    }, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layers", default=",".join(map(str, DEFAULT_LAYERS)),
                    help="comma-separated Qwen3-8B layer indices in [0, 35]")
    ap.add_argument("--lengths", default=",".join(map(str, DEFAULT_LENGTHS)),
                    help="comma-separated prefix lengths L_orig (native Qwen3-8B <= 32768)")
    ap.add_argument("--batch-sizes", default="1", help="comma-separated batch sizes (e.g. 1 or 1,4)")
    ap.add_argument("--ratios", default=",".join(map(str, DEFAULT_RATIOS)),
                    help="comma-separated SnapKV retention ratios")
    ap.add_argument("--max-steps", type=int, default=64)
    ap.add_argument("--obs-window", type=int, default=32)
    ap.add_argument("--dtype", default="bfloat16", choices=list(C.ALLOWED_DTYPES))
    ap.add_argument("--split", default="held_out", choices=list(C.ALLOWED_SPLITS))
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--oracle-max-L", type=int, default=8192,
                    help="attach float64 CPU o_ref for traces with L <= this (0 disables)")
    ap.add_argument("--out-dir", default=str(ROOT / "traces_generated" / "qwen3_real_v1"))
    ap.add_argument("--exp-id", default="E1", choices=["E0", "E1", "E2", "E3", "E4", "E5"])
    ap.add_argument("--env-id", default="")
    ap.add_argument("--resource-id", default="")
    ap.add_argument("--local-files-only", action="store_true",
                    help="load model/tokenizer strictly from local HF cache (offline CSIE host)")

    src = ap.add_argument_group("prompt source (choose one)")
    src.add_argument("--text-dir", default="", help="directory of local .txt/.md files")
    src.add_argument("--dataset", default="", help="HuggingFace dataset name (e.g. wikitext)")
    src.add_argument("--dataset-config", default="", help="HuggingFace dataset config")
    src.add_argument("--dataset-split", default="test")
    src.add_argument("--text-column", default="text")
    src.add_argument("--synthetic-tokens", action="store_true",
                     help="plumbing test only: deterministic random token ids")
    src.add_argument("--allow-wrap", action="store_true",
                     help="repeat token stream if corpus is shorter than total required tokens")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    return run_gpu_capture(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
