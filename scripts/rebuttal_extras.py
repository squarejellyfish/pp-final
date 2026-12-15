"""Rebuttal extras (one GPU, run after the latency sweep; never concurrently with it).

  python scripts/rebuttal_extras.py ctrl     # T_ctrl: wall time of one select_layout call
  python scripts/rebuttal_extras.py nonattn  # non-attention time of one Qwen3-8B decode step
  python scripts/rebuttal_extras.py realstep [model]  # real HF Qwen3-8B decode step, short context
  python scripts/rebuttal_extras.py project <results dir> <step json> [H]  # projected whole-step gain

``nonattn`` times the 36 layers' dense projections (QKV, O, gate/up, down; bf16 random weights)
plus the LM head for B in {1, 4}, cycling over a ring of distinct layer weights larger than L2
so every GEMM streams its weights from DRAM, as in a real decode step. Norms, RoPE and sampling
are omitted (they make the real step slower, so the projected end-to-end gain is an upper bound).

``realstep`` times one real decode step (all 36 layers, norms, RoPE, LM head, greedy argmax) of the
HF model at a 128-token context, where attention is negligible, for B in {1, 4}. Plain eager HF is
launch-bound, so this W is an overestimate of a tuned engine's and its projected gain is a lower bound.

``project`` reads every results.csv under <results dir> and, per (trace, B), prints
(H*W_B + T_masked(H)) / (H*W_B + T_compact(H)) with W_B = json["B{B}_ms"] and T = median host wall
time of the replayed 36-layer attention segment (timing_scope *_L36).
"""

import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def ctrl() -> None:
    from cost_controller import Workload, load_model, select_layout
    man = json.loads((ROOT / "traces_generated/manifest_v1/manifest_v1.json").read_text())
    model = load_model(ROOT / "results_raw/E1_rtx4090/model_4090.json")
    us = []
    for e in man["entries"]:
        for H in (1, 2, 4, 8, 16, 32, 64):
            wl = Workload.from_manifest_entry(e, H)
            for budget in (0.194, 2.0):
                select_layout(wl, model, budget, 0.0)  # warm
                t = []
                for _ in range(50):
                    t0 = time.perf_counter()
                    select_layout(wl, model, budget, 0.0)
                    t.append((time.perf_counter() - t0) * 1e6)
                us.append(statistics.median(t))
    us.sort()
    print(json.dumps({"cells": len(us), "median_us": statistics.median(us), "max_us": us[-1]}))


def nonattn() -> None:
    import torch
    dev, dt = torch.device("cuda:0"), torch.bfloat16
    hid, inter, q, kv, vocab, layers = 4096, 12288, 4096, 1024, 151936, 36
    ring = 6  # 6 x 386 MB of layer weights >> 48 MB L2
    W = [dict(qkv=torch.randn(q + 2 * kv, hid, device=dev, dtype=dt), o=torch.randn(hid, q, device=dev, dtype=dt),
              gu=torch.randn(2 * inter, hid, device=dev, dtype=dt), d=torch.randn(hid, inter, device=dev, dtype=dt))
         for _ in range(ring)]
    head = torch.randn(vocab, hid, device=dev, dtype=dt)
    out = {}
    for B in (1, 4):
        x = torch.randn(B, hid, device=dev, dtype=dt)

        def step():
            h = x
            for i in range(layers):
                w = W[i % ring]
                h = (h @ w["qkv"].T)[:, :q] @ w["o"].T
                g = h @ w["gu"].T
                h = (torch.nn.functional.silu(g[:, :inter]) * g[:, inter:]) @ w["d"].T
            return h @ head.T

        for _ in range(5):
            step()
        ts = []
        for _ in range(30):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            step()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e3)
        out[f"B{B}_ms"] = statistics.median(ts)
    out["gpu"] = torch.cuda.get_device_name(dev)
    print(json.dumps(out))


def realstep() -> None:
    import torch
    from transformers import AutoModelForCausalLM
    name = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen3-8B"
    dev, ctx = torch.device("cuda:0"), 128
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(dev).eval()
    out = {"model": name, "ctx": ctx}
    with torch.inference_mode():
        for B in (1, 4):
            o = model(torch.randint(0, model.config.vocab_size, (B, ctx), device=dev), use_cache=True)
            past, tok, ts = o.past_key_values, o.logits[:, -1:].argmax(-1), []
            for i in range(35):  # 5 warmup + 30 timed; context grows to ctx + 35, still tiny
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                o = model(tok, past_key_values=past, use_cache=True)
                tok = o.logits[:, -1:].argmax(-1)
                torch.cuda.synchronize()
                if i >= 5:
                    ts.append((time.perf_counter() - t0) * 1e3)
                past = o.past_key_values
            out[f"B{B}_ms"] = statistics.median(ts)
    out["gpu"] = torch.cuda.get_device_name(dev)
    print(json.dumps(out))


def project() -> None:
    import collections
    import csv
    res, W = Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
    H = sys.argv[4] if len(sys.argv) > 4 else "64"
    d = collections.defaultdict(list)
    for f in res.rglob("results.csv"):
        for r in csv.DictReader(f.open()):
            if r["H"] == H and r["arm"] in ("compact", "masked"):
                d[(r["trace_id"], int(r["B"]), r["arm"])].append(float(r["t_segment_host_wall_ms"]))
    rows = []
    for t, B in sorted({k[:2] for k in d}):
        c, m = statistics.median(d[(t, B, "compact")]), statistics.median(d[(t, B, "masked")])
        w = int(H) * W[f"B{B}_ms"]
        rows.append(((w + m) / (w + c), c / (w + c), t, c, m))
    print("trace,T_compact_ms,T_masked_ms,gain,attn_share_of_compact_step")
    for g, s, t, c, m in sorted(rows):
        print(f"{t},{c:.1f},{m:.1f},{g:.3f},{s:.3f}")
    g, s = [r[0] for r in rows], [r[1] for r in rows]
    print(json.dumps({"H": int(H), "traces": len(rows), "gain_min": min(g), "gain_median": statistics.median(g),
                      "gain_max": max(g), "share_min": min(s), "share_max": max(s)}), file=sys.stderr)


if __name__ == "__main__":
    {"ctrl": ctrl, "nonattn": nonattn, "realstep": realstep, "project": project}[sys.argv[1]]()
