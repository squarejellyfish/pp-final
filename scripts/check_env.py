"""Read-only environment, GPU DRAM-copy, and FlashInfer smoke check for Copy or Keep? (v1.2).

Run on CSIE RTX 4090/3090 hosts and RTX 5070 Ti laptops to produce a redacted
env_manifest.json and verify:
  1. Actual visible GPUs, VRAM, clocks, driver, CUDA/PyTorch/FlashInfer versions.
  2. Basic CUDA D2D copy bandwidth (STREAM-like copy check on device DRAM).
  3. Minimal FlashInfer FA2 boolean custom_mask smoke test (Section 3.2 example:
     slots 0..5, survivors [0, 2, 5], Q=K=0, V=[1, 9, 4, 9, 9, 10] -> O == 5.0).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict


def _run_cmd(cmd: list[str], timeout: int = 10) -> Dict[str, Any]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {
            "ok": proc.returncode == 0,
            "returncode": proc.returncode,
            "stdout": proc.stdout.strip(),
            "stderr": proc.stderr.strip(),
        }
    except Exception as exc:
        return {"ok": False, "error": str(exc)}


def probe_nvidia_smi() -> Dict[str, Any]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False}
    q = _run_cmd([
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.limit",
        "--format=csv,noheader",
    ])
    topo = _run_cmd(["nvidia-smi", "topo", "-m"])
    return {
        "available": True,
        "gpus_csv": q.get("stdout", "").splitlines() if q.get("ok") else [],
        "query_error": None if q.get("ok") else q.get("stderr") or q.get("error"),
        "topology_available": bool(topo.get("ok")),
    }


def probe_cuda_and_dram_bw(device_idx: int) -> Dict[str, Any]:
    info: Dict[str, Any] = {"torch_installed": False, "cuda_available": False}
    try:
        import torch
    except Exception as exc:
        info["error"] = str(exc)
        return info

    info["torch_installed"] = True
    info["torch_version"] = torch.__version__
    info["torch_cuda_version"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())
    if not info["cuda_available"]:
        return info

    info["device_count"] = int(torch.cuda.device_count())
    dev = torch.device(f"cuda:{device_idx}")
    props = torch.cuda.get_device_properties(dev)
    info["device_index"] = device_idx
    info["device_name"] = props.name
    info["sm_arch"] = f"sm_{props.major}{props.minor}"
    info["multi_processor_count"] = int(props.multi_processor_count)
    info["total_vram_gib"] = round(props.total_memory / (1024 ** 3), 3)

    # Small D2D copy check (64 MiB read + 64 MiB write = 128 MiB per copy)
    n_bytes = 64 * 1024 * 1024
    src = torch.empty(n_bytes // 4, dtype=torch.float32, device=dev)
    dst = torch.empty_like(src)
    src.fill_(1.0)
    for _ in range(5):
        dst.copy_(src)
    torch.cuda.synchronize(dev)

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    iters = 20
    start.record()
    for _ in range(iters):
        dst.copy_(src)
    end.record()
    torch.cuda.synchronize(dev)
    ms_per_iter = start.elapsed_time(end) / iters
    gb_per_s = ((2.0 * n_bytes) / 1e9) / (ms_per_iter / 1e3)
    info["dram_d2d_copy_ms_64mib"] = round(ms_per_iter, 4)
    info["dram_d2d_copy_gbps"] = round(gb_per_s, 2)
    return info


def probe_flashinfer_smoke(device_idx: int) -> Dict[str, Any]:
    res: Dict[str, Any] = {"flashinfer_installed": False, "smoke_status": "skipped"}
    try:
        import torch
        import flashinfer
    except Exception as exc:
        res["error"] = str(exc)
        return res

    res["flashinfer_installed"] = True
    res["flashinfer_version"] = getattr(flashinfer, "__version__", "unknown")
    if not torch.cuda.is_available():
        res["smoke_status"] = "no_cuda"
        return res

    try:
        dev = torch.device(f"cuda:{device_idx}")
        H_q, H_kv, d, page_size = 32, 8, 128, 16
        workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=dev)
        wrapper = flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper(
            workspace, kv_layout="NHD", backend="fa2"
        )

        # Manual worked example (Section 3.2): slots 0..5, survivors [0,2,5], V=[1,9,4,9,9,10] -> 5.0
        q = torch.zeros((1, H_q, d), dtype=torch.float16, device=dev)
        k_masked = torch.zeros((1, page_size, H_kv, d), dtype=torch.float16, device=dev)
        v_masked = torch.zeros((1, page_size, H_kv, d), dtype=torch.float16, device=dev)
        vals = [1.0, 9.0, 4.0, 9.0, 9.0, 10.0]
        for slot, val in enumerate(vals):
            v_masked[0, slot, :, 0] = val

        qo_indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        kv_indptr = torch.tensor([0, 1], dtype=torch.int32, device=dev)
        kv_indices = torch.tensor([0], dtype=torch.int32, device=dev)

        # Masked arm (kv_len=6, boolean custom_mask)
        last_len_m = torch.tensor([6], dtype=torch.int32, device=dev)
        mask_bool = torch.tensor([True, False, True, False, False, True], dtype=torch.bool, device=dev)
        wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=kv_indices,
            paged_kv_last_page_len=last_len_m,
            num_qo_heads=H_q,
            num_kv_heads=H_kv,
            head_dim_qk=d,
            page_size=page_size,
            custom_mask=mask_bool,
            causal=False,
            pos_encoding_mode="NONE",
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )
        o_masked = wrapper.run(q, (k_masked, v_masked))

        # Compact arm (kv_len=3, no mask)
        k_compact = torch.zeros((1, page_size, H_kv, d), dtype=torch.float16, device=dev)
        v_compact = torch.zeros((1, page_size, H_kv, d), dtype=torch.float16, device=dev)
        for dst_slot, val in enumerate([1.0, 4.0, 10.0]):
            v_compact[0, dst_slot, :, 0] = val
        last_len_c = torch.tensor([3], dtype=torch.int32, device=dev)
        wrapper.plan(
            qo_indptr=qo_indptr,
            paged_kv_indptr=kv_indptr,
            paged_kv_indices=kv_indices,
            paged_kv_last_page_len=last_len_c,
            num_qo_heads=H_q,
            num_kv_heads=H_kv,
            head_dim_qk=d,
            page_size=page_size,
            custom_mask=None,
            causal=False,
            pos_encoding_mode="NONE",
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )
        o_compact = wrapper.run(q, (k_compact, v_compact))

        expected = torch.zeros_like(o_compact)
        expected[:, :, 0] = 5.0
        err_m = float((o_masked.float() - expected.float()).abs().max().item())
        err_c = float((o_compact.float() - expected.float()).abs().max().item())
        ok_m = bool(torch.allclose(o_masked.float(), expected.float(), rtol=2e-3, atol=2e-3))
        ok_c = bool(torch.allclose(o_compact.float(), expected.float(), rtol=2e-3, atol=2e-3))
        res.update({
            "smoke_status": "passed" if (ok_m and ok_c) else "failed",
            "max_abs_err_masked": err_m,
            "max_abs_err_compact": err_c,
            "has_nan_inf": bool(
                torch.isnan(o_masked).any() or torch.isinf(o_masked).any()
                or torch.isnan(o_compact).any() or torch.isinf(o_compact).any()
            ),
        })
    except Exception as exc:
        res["smoke_status"] = "error"
        res["error"] = repr(exc)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Copy or Keep? v1.2 environment diagnostic")
    ap.add_argument("--device", type=int, default=0, help="CUDA device index")
    ap.add_argument("--out", type=str, default="", help="Optional path to write env_manifest.json")
    args = ap.parse_args()

    manifest = {
        "schema_version": "1.2",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "profilers": {
            "nsys_available": shutil.which("nsys") is not None,
            "ncu_available": shutil.which("ncu") is not None,
        },
        "nvidia_smi": probe_nvidia_smi(),
        "cuda": probe_cuda_and_dram_bw(args.device),
        "flashinfer": probe_flashinfer_smoke(args.device),
    }

    text = json.dumps(manifest, indent=2)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
