"""NVML telemetry (clocks, temperature, power, per-process memory) -- never inside timed regions."""

from __future__ import annotations

import os
from typing import Dict, Optional

try:
    import pynvml  # provided by nvidia-ml-py

    pynvml.nvmlInit()
    _NVML_OK = True
except Exception:  # pragma: no cover
    pynvml = None
    _NVML_OK = False


def _nvml_index(torch_index: int) -> int:
    """Map a torch device ordinal to an NVML index, honouring numeric CUDA_VISIBLE_DEVICES."""
    vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    if vis:
        parts = [p.strip() for p in vis.split(",") if p.strip()]
        if torch_index < len(parts) and parts[torch_index].isdigit():
            return int(parts[torch_index])
    return torch_index


class GpuTelemetry:
    def __init__(self, torch_index: int = 0):
        self.ok = _NVML_OK
        self.handle = None
        if self.ok:
            try:
                self.handle = pynvml.nvmlDeviceGetHandleByIndex(_nvml_index(torch_index))
            except Exception:
                self.ok = False

    def sample(self) -> Dict[str, float]:
        out = {"sm_clock_mhz": -1, "mem_clock_mhz": -1, "gpu_temp_c": -1, "power_w": -1.0}
        if not self.ok:
            return out
        try:
            out["sm_clock_mhz"] = int(pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_SM))
            out["mem_clock_mhz"] = int(pynvml.nvmlDeviceGetClockInfo(self.handle, pynvml.NVML_CLOCK_MEM))
            out["gpu_temp_c"] = int(pynvml.nvmlDeviceGetTemperature(self.handle, pynvml.NVML_TEMPERATURE_GPU))
            out["power_w"] = round(pynvml.nvmlDeviceGetPowerUsage(self.handle) / 1000.0, 2)
        except Exception:
            pass
        return out

    def static_info(self) -> Dict[str, object]:
        if not self.ok:
            return {}
        info: Dict[str, object] = {}
        for key, fn in (
            ("power_limit_w", lambda: pynvml.nvmlDeviceGetPowerManagementLimit(self.handle) / 1000.0),
            ("max_sm_clock_mhz", lambda: pynvml.nvmlDeviceGetMaxClockInfo(self.handle, pynvml.NVML_CLOCK_SM)),
            ("max_mem_clock_mhz", lambda: pynvml.nvmlDeviceGetMaxClockInfo(self.handle, pynvml.NVML_CLOCK_MEM)),
            ("pci_bus_id", lambda: pynvml.nvmlDeviceGetPciInfo(self.handle).busId),
            ("driver_version", lambda: pynvml.nvmlSystemGetDriverVersion()),
        ):
            try:
                v = fn()
                info[key] = v.decode() if isinstance(v, bytes) else v
            except Exception:
                pass
        return info

    def foreign_processes(self) -> int:
        """Number of *other* compute processes on this GPU (shared-host telemetry, spec 5.2 item 4)."""
        if not self.ok:
            return -1
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle)
            return sum(1 for p in procs if p.pid != os.getpid())
        except Exception:
            return -1

    def process_used_gib(self, pid: Optional[int] = None) -> float:
        """NVML-reported device memory of `pid` (context + allocator reservations); -1 if unknown.

        In containers the NVML pid namespace may differ from ours; then falls back to the
        device-wide used memory (documented as such in memory rows' sidecar).
        """
        if not self.ok:
            return -1.0
        pid = os.getpid() if pid is None else pid
        try:
            for p in pynvml.nvmlDeviceGetComputeRunningProcesses(self.handle):
                if p.pid == pid and p.usedGpuMemory is not None:
                    return p.usedGpuMemory / 2**30
        except Exception:
            pass
        return -1.0

    def device_used_gib(self) -> float:
        if not self.ok:
            return -1.0
        try:
            return pynvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**30
        except Exception:
            return -1.0
