#!/usr/bin/env python3
"""Rebuttal promise #3 (zwvH W4): real end-to-end Qwen3-8B decoding, Compact vs Masked, one RTX 4090.

Unlike ``rebuttal_extras.py project`` (replayed 1-layer attention + a separately timed
non-attention step), this runs the whole model: every decode step executes all 36 real layers
(RMSNorm, QKV, q/k-norm, RoPE, KV append, FlashInfer FA2 paged attention, o_proj, SwiGLU MLP),
the final norm, the LM head and a greedy argmax read back to the host, as a decode loop would.

Per (L, B, r) cell:
  1. Chunked HF prefill (sdpa) of L wikitext tokens per sequence. The post-RoPE K/V of every layer
     go into a paged NHD pool (page size 16, capacity L + H per sequence) held in pinned host
     memory; a forward pre-hook takes each layer's last ``obs_window`` queries.
  2. SnapKV survivors per layer and sequence (same rule as ``trace_gen.snapkv_survivors``: 4 sink +
     32 recent tokens forced, then top attention mass of the last 32 prefix queries), n = r * L.
  3. Paired, order-rotated trials of three arms on the same pre-eviction pool (uploaded untimed):
       compact  gather survivors into fresh consecutive pages (per-layer ``index_select(out=)``,
                as ``layout_compact``), release the source pool, then decode with no mask.
       masked   keep the pool; build per-layer alive bits, packed once (sync-free, the layout
                flashinfer 0.7.5.post1 reads, F1/F3). One ``plan()`` per step is shared by the 36
                layers; each layer swaps in its own packed mask before ``run()``.
       dense    no eviction (reference): full pool, no mask.
     Each decode step t feeds the true next corpus token at original position L + t (teacher
     forcing, so both arms do identical work; no re-RoPE). Timed: eviction + H steps, with a
     host sync per step (the argmax read). T(H) is the cumulative time after H steps.
  4. Check: dense step-0 logits vs HF's own DynamicCache decode; compact vs masked logits and
     greedy tokens on every step of the (untimed) warm-up trial.

  python scripts/e2e_decode.py --out-dir results_raw/R2_rtx4090_e2e/e2e
Writes trials.csv (one row per trial), summary.csv (medians, gain = T_masked/T_compact per H),
checks.json and env.json.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import statistics
import sys
import time
from pathlib import Path

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # pool + copy peak is ~22 GiB of 23.5

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from attn_common import PagedAttention, build_paged_meta  # noqa: E402  (same FA2 contract as the replay)

P = 16
HQ, HKV, D = 32, 8, 128
HORIZONS = (1, 2, 4, 8, 16, 32, 64)
ARMS = ("compact", "masked", "dense")


def rup(x: int, m: int = P) -> int:
    return (x + m - 1) // m * m


# ----------------------------------------------------------------------------- corpus
def load_tokens(tok, need: int, args) -> list:
    from datasets import load_dataset
    ds = load_dataset(args.dataset, args.dataset_config, split=args.dataset_split)
    ids: list = []
    for row in ds:
        t = row.get("text", "")
        if isinstance(t, str) and t.strip():
            ids.extend(tok.encode(t, add_special_tokens=False))
        if len(ids) >= need:
            return ids[:need]
    raise SystemExit(f"corpus too short: need {need} tokens, have {len(ids)}")


# ----------------------------------------------------------------------------- prefill
def prefill(model, ids: torch.Tensor, H: int, obs_window: int, ratios, chunk: int, dev):
    """Returns pinned host pools k/v [36, B*cap/P, P, 8, 128], survivors {r: [36, B, n] int64 (GPU)},
    and HF's logits for the first decode token (validation of our decode loop)."""
    from transformers import DynamicCache
    from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
    B, T = ids.shape
    L = T - H - 1
    cap = rup(L + H)
    layers = model.model.layers
    nl = len(layers)
    q_obs = [None] * nl
    grab = {"on": False}

    def mk_hook(i):
        def hook(mod, args, kwargs):
            if not grab["on"]:
                return
            hs = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            h = hs[:, -obs_window:]
            q = mod.q_norm(mod.q_proj(h).view(B, -1, HQ, D)).transpose(1, 2)
            k_dummy = q[:, :1]
            q, _ = apply_rotary_pos_emb(q, k_dummy, cos[:, -obs_window:], sin[:, -obs_window:])
            q_obs[i] = q.float()  # [B, HQ, w, D]
        return hook

    hooks = [layers[i].self_attn.register_forward_pre_hook(mk_hook(i), with_kwargs=True) for i in range(nl)]
    cache = DynamicCache(config=model.config)
    with torch.inference_mode():
        for s in range(0, L, chunk):
            grab["on"] = s + chunk >= L
            model.model(input_ids=ids[:, s : min(L, s + chunk)].to(dev), past_key_values=cache, use_cache=True)
        grab["on"] = False
        for h in hooks:
            h.remove()
        kpool = torch.zeros(nl, B, cap, HKV, D, dtype=torch.bfloat16, pin_memory=True)
        vpool = torch.zeros_like(kpool).pin_memory()
        surv = {r: torch.empty(nl, B, int(round(r * L)), dtype=torch.int64, device=dev) for r in ratios}
        for i in range(nl):
            lay = cache.layers[i]
            k, v = lay.keys, lay.values  # [B, HKV, L, D], post k_norm + RoPE
            kpool[i, :, :L].copy_(k.transpose(1, 2))
            vpool[i, :, :L].copy_(v.transpose(1, 2))
            # SnapKV (GQA-contiguous: query head h -> kv head h // G), fp32 on GPU.
            qg = q_obs[i].view(B, HKV, HQ // HKV, obs_window, D)
            s = torch.einsum("bhgwd,bhld->bhgwl", qg, k.float()) / math.sqrt(D)
            score = torch.softmax(s, dim=-1).sum(dim=(1, 2, 3))  # [B, L]
            del s
            score[:, :4] = float("inf")
            score[:, L - 32 :] = float("inf")
            for r, sv in surv.items():
                sv[i] = torch.sort(torch.topk(score, sv.shape[-1], dim=-1).indices, dim=-1).values
        # HF reference logits for decode step 0 (token L at position L, full cache).
        out = model(input_ids=ids[:, L : L + 1].to(dev), past_key_values=cache, use_cache=True)
        ref_logits = out.logits[:, -1].float().cpu()
    del cache, out
    torch.cuda.empty_cache()
    return kpool.view(nl, B * cap // P, P, HKV, D), vpool.view(nl, B * cap // P, P, HKV, D), surv, ref_logits, L, cap


# ----------------------------------------------------------------------------- decode
class Decoder:
    """Whole-model decode step over per-layer paged pools; non-attention code is HF's own modules."""

    def __init__(self, model, dev):
        from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb
        self.rope = apply_rotary_pos_emb
        self.m, self.head, self.dev = model.model, model.lm_head, dev
        self.attn = PagedAttention(dev, HQ, HKV, D, P, torch.bfloat16)

    @torch.inference_mode()
    def step(self, tok, pos_ids, kpool, vpool, app_idx, masks=None):
        B = tok.shape[0]
        h = self.m.embed_tokens(tok)[:, None, :]
        cos, sin = self.m.rotary_emb(h, pos_ids)
        w = self.attn.wrapper
        for i, layer in enumerate(self.m.layers):
            a = layer.self_attn
            x = layer.input_layernorm(h)
            q = a.q_norm(a.q_proj(x).view(B, 1, HQ, D)).transpose(1, 2)
            k = a.k_norm(a.k_proj(x).view(B, 1, HKV, D)).transpose(1, 2)
            q, k = self.rope(q, k, cos, sin)
            kp, vp = kpool[i], vpool[i]
            kp.view(-1, HKV, D).index_copy_(0, app_idx, k[:, :, 0])
            vp.view(-1, HKV, D).index_copy_(0, app_idx, a.v_proj(x).view(B, HKV, D))
            if masks is not None:
                w._custom_mask_buf = masks[i]
            o = w.run(q[:, :, 0].contiguous(), (kp, vp))
            h = h + a.o_proj(o.view(B, 1, HQ * D))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        return self.head(self.m.norm(h)[:, 0])


def run_trial(arm, dec, kcpu, vcpu, surv, ids, L, cap, H, dev, keep_logits=False):
    nl, B = kcpu.shape[0], ids.shape[0]
    # ---- untimed setup: the pre-eviction pool exists on the GPU before the policy runs
    kpool = kcpu.to(dev, non_blocking=True)
    vpool = vcpu.to(dev, non_blocking=True)
    n = surv.shape[-1] if surv is not None else L
    if arm == "compact":
        capc = rup(n + H)
        src_idx = (surv + torch.arange(B, device=dev)[None, :, None] * cap).view(nl, B * n)
        tables = [np.arange(b * capc // P, (b + 1) * capc // P) for b in range(B)]
        base = np.arange(B) * capc + n
    else:
        tables = [np.arange(b * cap // P, (b + 1) * cap // P) for b in range(B)]
        base = np.arange(B) * cap + L
        if arm == "masked":
            sv = (surv + torch.arange(B, device=dev)[None, :, None] * cap).view(nl, B * n)
    app_idx = [torch.from_numpy(base + t).to(dev) for t in range(H)]
    pos_ids = [torch.full((B, 1), L + t, dtype=torch.long, device=dev) for t in range(H)]
    toks = [ids[:, L + t].to(dev) for t in range(H)]
    shifts = torch.arange(8, dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(dev)
    mem0 = torch.cuda.memory_allocated(dev)
    logits_out, preds = [], []

    # ---- timed: eviction + H decode steps
    t0 = time.perf_counter()
    masks_rows = None
    if arm == "compact":
        kd = torch.empty(nl, B * capc // P, P, HKV, D, dtype=kpool.dtype, device=dev)
        vd = torch.empty_like(kd)
        # per (layer, request) index_select into consecutive destination slots (layout_compact, no scratch)
        for i in range(nl):
            ks, vs = kpool[i].view(-1, HKV, D), vpool[i].view(-1, HKV, D)
            kdi, vdi = kd[i].view(-1, HKV, D), vd[i].view(-1, HKV, D)
            for b in range(B):
                sp = src_idx[i, b * n : (b + 1) * n]
                torch.index_select(ks, 0, sp, out=kdi[b * capc : b * capc + n])
                torch.index_select(vs, 0, sp, out=vdi[b * capc : b * capc + n])
        del kpool, vpool, ks, vs  # release the source pool (M_old + M_new peak, then M_new)
        kpool, vpool = kd, vd
    elif arm == "masked":
        alive = torch.zeros(nl, B * cap, dtype=torch.bool, device=dev)
        alive.scatter_(1, sv, True)
        alive = alive.view(nl, B, cap)
        alive[:, :, L:] = True  # append slots
        masks_rows = (alive.view(nl, B, cap // 8, 8).to(torch.uint8) << shifts).sum(-1, dtype=torch.int32).to(torch.uint8)
    torch.cuda.synchronize()
    t_evict = (time.perf_counter() - t0) * 1e3
    cum = []
    cache: dict = {}
    for t in range(H):
        lens = np.full(B, (n if arm == "compact" else L) + t + 1, dtype=np.int64)
        meta = build_paged_meta(tables, lens, lens, P, cache)
        masks = None
        if arm == "masked":
            if B == 1:
                masks = masks_rows[:, 0]
            else:  # request b's bytes at byte offset bit_indptr[b] (F1 layout), all 36 layers at once
                nb = int((lens[0] + 7) // 8)
                masks = torch.empty(nl, int(lens.sum()) + 8, dtype=torch.uint8, device=dev)
                for b in range(B):
                    off = int(lens[:b].sum())
                    masks[:, off : off + nb] = masks_rows[:, b, :nb]
        dec.attn.plan(meta, packed_custom_mask=None if masks is None else masks[0])
        logits = dec.step(toks[t], pos_ids[t], kpool, vpool, app_idx[t], masks)
        pred = logits.argmax(-1).cpu()  # the host read a decode loop does every step
        cum.append((time.perf_counter() - t0) * 1e3)
        preds.append(pred)
        if keep_logits:
            logits_out.append(logits.float().cpu())  # validation pass only (the discarded warm-up)
    peak = (torch.cuda.max_memory_allocated(dev) - mem0) / 2**30
    del kpool, vpool
    return dict(t_evict_ms=t_evict, cum_ms=cum, peak_incr_gib=peak, preds=torch.stack(preds), logits=logits_out)


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--cells", default="8192:1,8192:4,32768:1", help="L:B pairs")
    ap.add_argument("--ratios", default="0.25,0.5")
    ap.add_argument("--H", type=int, default=64)
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--obs-window", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--dataset", default="Salesforce/wikitext")
    ap.add_argument("--dataset-config", default="wikitext-103-raw-v1")
    ap.add_argument("--dataset-split", default="test")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    ratios = [float(x) for x in args.ratios.split(",")]
    cells = [tuple(int(v) for v in c.split(":")) for c in args.cells.split(",")]
    H = args.H
    hs = [h for h in HORIZONS if h <= H]
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, attn_implementation="sdpa").to(dev).eval()
    cfg = model.config
    assert (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim) == (HQ, HKV, D), cfg
    need = max(B * (L + H + 1) for L, B in cells)
    corpus = load_tokens(tok, need, args)
    dec = Decoder(model, dev)
    env = dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, model=args.model,
               started=dt.datetime.now().isoformat(timespec="seconds"), args=vars(args))
    import flashinfer, transformers
    env.update(flashinfer=flashinfer.__version__, transformers=transformers.__version__)
    (out / "env.json").write_text(json.dumps(env, indent=1))

    trials_f = (out / "trials.csv").open("w", newline="")
    tw = csv.writer(trials_f)
    tw.writerow(["L", "B", "r", "arm", "rep", "t_evict_ms", *[f"T_H{h}_ms" for h in hs], "step_median_ms", "peak_incr_gib"])
    checks, summary = [], []
    for L, B in cells:
        ids = torch.tensor(corpus[: B * (L + H + 1)], dtype=torch.long).view(B, L + H + 1)
        tp = time.perf_counter()
        kcpu, vcpu, surv_all, ref_logits, L_, cap = prefill(model, ids, H, args.obs_window, ratios, args.chunk, dev)
        assert L_ == L
        print(f"== L={L} B={B}: prefill+SnapKV {time.perf_counter() - tp:.1f}s", flush=True)
        # dense step-0 vs HF DynamicCache decode
        r0 = run_trial("dense", dec, kcpu, vcpu, None, ids, L, cap, 1, dev, keep_logits=True)
        d0 = (r0["logits"][0] - ref_logits).abs().max().item()
        ag0 = bool((r0["logits"][0].argmax(-1) == ref_logits.argmax(-1)).all())
        for r in ratios:
            surv = surv_all[r]
            res = {a: [] for a in ARMS}
            for rep in range(-1, args.repeats):  # rep -1: warm-up, discarded
                order = ARMS[rep % 3 :] + ARMS[: rep % 3]
                for arm in order:
                    keep = rep < 0 and arm != "dense"  # warm-up doubles as the untimed validation pass
                    x = run_trial(arm, dec, kcpu, vcpu, None if arm == "dense" else surv, ids, L, cap, H, dev, keep_logits=keep)
                    if keep:
                        res[f"{arm}_logits"], res[f"{arm}_preds"] = x["logits"], x["preds"]
                    if rep < 0:
                        continue
                    res[arm].append(x)
                    steps = np.diff([0.0] + x["cum_ms"])
                    tw.writerow([L, B, r, arm, rep, f"{x['t_evict_ms']:.3f}", *[f"{x['cum_ms'][h - 1]:.3f}" for h in hs],
                                 f"{float(np.median(steps[1:])):.3f}", f"{x['peak_incr_gib']:.4f}"])
            trials_f.flush()
            lc, lm = torch.stack(res["compact_logits"]), torch.stack(res["masked_logits"])
            pc, pm, pd = res["compact_preds"], res["masked_preds"], res["dense"][0]["preds"]
            # teacher-forced NLL of the true next token (eviction quality; identical for both layouts)
            tgt = ids[:, L + 1 : L + H + 1].T
            nll = lambda lg: float(torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1)))
            chk = dict(L=L, B=B, r=r, n_keep=int(surv.shape[-1]),
                       dense_vs_hf_step0_max_abs_logit=d0, dense_vs_hf_step0_argmax_equal=ag0,
                       compact_vs_masked_max_abs_logit=float((lc - lm).abs().max()),
                       compact_vs_masked_greedy_agree=float((pc == pm).float().mean()),
                       evicted_vs_dense_greedy_agree=float((pc == pd).float().mean()),
                       nll_compact=nll(lc), nll_masked=nll(lm))
            checks.append(chk)
            print("   check", json.dumps(chk), flush=True)
            med = {a: {h: statistics.median(x["cum_ms"][h - 1] for x in res[a]) for h in hs} for a in ARMS}
            for h in hs:
                row = dict(L=L, B=B, r=r, H=h, **{f"T_{a}_ms": round(med[a][h], 3) for a in ARMS},
                           gain_masked_over_compact=round(med["masked"][h] / med["compact"][h], 4),
                           compact_speedup_vs_dense=round(med["dense"][h] / med["compact"][h], 4))
                summary.append(row)
            ev = {a: statistics.median(x["t_evict_ms"] for x in res[a]) for a in ARMS}
            st = {a: statistics.median(float(np.median(np.diff(x["cum_ms"])[1:])) if H > 1 else x["cum_ms"][0] for x in res[a]) for a in ARMS}
            pk = {a: max(x["peak_incr_gib"] for x in res[a]) for a in ARMS}
            print(f"   r={r}: evict ms {ev}; step ms {st}; peak GiB {pk}; "
                  f"gain@H{H} {med['masked'][H] / med['compact'][H]:.3f} @H1 {med['masked'][1] / med['compact'][1]:.3f}", flush=True)
            del res, lc, lm
        del kcpu, vcpu, surv_all
        torch.cuda.empty_cache()
    trials_f.close()
    with (out / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out / "checks.json").write_text(json.dumps(checks, indent=1))
    print("wrote", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
