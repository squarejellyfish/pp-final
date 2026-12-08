"""Rebuttal extras (one GPU, run after the latency sweep; never concurrently with it).

  python scripts/rebuttal_extras.py ctrl     # T_ctrl: wall time of one select_layout call
  python scripts/rebuttal_extras.py nonattn  # non-attention time of one Qwen3-8B decode step

``nonattn`` times the 36 layers' dense projections (QKV, O, gate/up, down; bf16 random weights)
plus the LM head for B in {1, 4}, cycling over a ring of distinct layer weights larger than L2
so every GEMM streams its weights from DRAM, as in a real decode step. Norms, RoPE and sampling
are omitted (they make the real step slower, so the projected end-to-end gain is an upper bound).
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


if __name__ == "__main__":
    {"ctrl": ctrl, "nonattn": nonattn}[sys.argv[1]]()
