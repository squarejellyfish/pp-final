# 05 Related Work and Reuse
Updated 2026-11-17 by codex / gpt-6.1-sol. Primary docs and selected technical sections were checked; not every full paper was read. No prior speedup predicts this project's results.

## Closest work

| Source | Implication |
| --- | --- |
| [DiffKV](https://arxiv.org/html/2412.03131) | Parallel KV compaction exists. Repository documents Ada/Hopper/newer, so not a universal drop-in baseline |
| [ThinKV](https://arxiv.org/html/2510.01290v2) | Sections 5.1-5.2 study gather overhead and specialized masked slot reuse. The 37x TPOT and about 35% attention slowdowns are different metrics/settings |
| [PagedEviction](https://arxiv.org/html/2509.04377v1) | Whole-page pruning is prior art and generally changes survivor identity; a separate policy track |
| [AsymCache](https://arxiv.org/html/2606.02964v1) | Disjoint cached segments and cost-aware management exist, in a different prefix-reuse/prefill setting |
| [LongFlow](https://arxiv.org/abs/2603.11504) | Fused attention/scoring/eviction; abstract checked. Fusion alone is not novelty |
| [TriAttention docs](https://nvidia.github.io/TensorRT-LLM/features/kv-cache-compression.html) | Physical compaction exists; documented implementation has platform restrictions |
| [GPU portability/autotuning](https://arxiv.org/abs/2505.03780) | Hardware-specific tuning is established; abstract checked |
| [Transfer autotuning](https://arxiv.org/abs/2401.04669) | Few-measurement adaptation is established in general; abstract checked |

Read full relevant methods before the paper claims a gap. Candidate delta: this exact position-preserving, capacity-constrained layout decision; low calibration cost; held-out regret and amortization against cheap baselines. Novelty unconfirmed.

## Issue evidence is not validated performance

[vLLM RFC 51948](https://github.com/vllm-project/vllm/issues/51948) separates logical positions from storage. [RFC 57672](https://github.com/vllm-project/vllm/issues/57672) discusses rotation drift and limits its latency claims to a component. [Issue 55463](https://github.com/vllm-project/vllm/issues/55463) proposes an in-place compactor; its benchmark is an author claim. PR 53876 was not freshly retrieved; an earlier summary is not evidence of current status or an untouched topic.

## Adopt / extend / build

| Component | Decision |
| --- | --- |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer) | Adopt supported attention; extend with a thin layout adapter. Apache-2.0 |
| [FlashInfer-Bench](https://github.com/flashinfer-ai/flashinfer-bench) | Reuse trace/benchmark conventions if practical. Apache-2.0 |
| [CUB DeviceSelect](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_select.cuh) | Adopt index selection from masks when needed; BSD-3 source notice |
| [Kernel Tuner](https://github.com/KernelTuner/kernel_tuner) | Optional bounded launch tuning; Apache-2.0 |
| [Triton](https://github.com/triton-lang/triton) | Optional modern-GPU kernel path; current NVIDIA support floor SM 8.0 |
| Project code | Build layout contract/adapter, capacity-aware controller, fixed calibration protocol and independent oracle |

CUB index selection does not time full K/V movement. FlashInfer's generic autotuning documentation does not prove that it implements this compact-versus-mask decision. Inspect licenses before copying source; the exact DiffKV license was not successfully retrieved.

## Platform evidence

[GPU architectures](https://developer.nvidia.com/cuda/gpus), [legacy GPUs](https://developer.nvidia.com/cuda/gpus/legacy), [laptop specifications](https://www.nvidia.com/en-us/geforce/laptops/compare/), [FlashInfer installation](https://docs.flashinfer.ai/installation.html), [attention masks](https://docs.flashinfer.ai/api/attention.html).

[Workstation policy](https://nasalab.csie.ntu.edu.tw/workstation/GPU_server.html) documents daily eligible-user quota, context-based accounting and memory-pressure termination. Eligibility and availability remain unconfirmed. No private login details are included.

## Search method

Local wiki first, then public GitHub, official docs, PyPI and primary papers. Exa/Firecrawl were unavailable; the available web tool was used. No installations or GPU runs were performed. Re-check the closest methods/source and recent work before finalizing the novelty claim.
