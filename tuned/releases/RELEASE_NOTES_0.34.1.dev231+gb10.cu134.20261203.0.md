# vLLM 0.34.1.dev231 — gb10 cu134 (0.34.1.dev231+gb10.cu134.20261203.0)

Single-arch vllm wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Channel: dev (a build of upstream main, not of an upstream release tag; published as a pre-release)
- Release label: 20261203.0 (UTC date of the tuned commit)
- Built from commit d08cd27fda037b36a78f58cdf7ee5a93eb34839c; tested at d08cd27fda037b36a78f58cdf7ee5a93eb34839c
- Upstream base: upstream/main merge-base 34b780fe66bdf3df173358774eb4f29f684b8368 (unchanged since 0.34.1.dev221)
- Prebuilt dependencies: requirements/gb10.txt (torch, torchvision, flashinfer-python, flashinfer-jit-cache, flashinfer-jit-cache-sm121a) and https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.20261113.0/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.20261113.0-cp314-cp314-linux_aarch64.whl
- Wheel sha256: e135fb4eca237350b8355be00fe77322bf01cc31d8e4fa523e06ac1e984fcb72

## Behaviour changes

- **CuTe DSL kernels ship pre-built, and a run-time CuTe DSL compile is an error**
  (`TunedFlags.CUTEDSL_COMPILE_BLOCKED`, 46a4641efc, turned on for gb10 in 56337a6f72). Several vLLM kernels are
  written in CuTe DSL and compiled at every start, in the serving process (CuTe DSL compiler plus ptxas, result kept in
  memory only): the skinny GEMM for small-batch bf16 linears, the low-latency bf16 router GEMM, and every
  `VllmCuTeDSLJitKernel` (DeepSeek-V4's indexer and sparse-attention kernels among them). This wheel ships 54 of
  those executors already compiled (32 skinny GEMM, 22 others; sm_121a SASS only, no PTX), exported at packaging
  from the lists in `tuned/cutedsl_units/` (3fe3ae8f82, 989c2245ec, 9185ea4898, f46dbbf494). They cover
  Nemotron-3-Super-120B-A12B-NVFP4 and the four gb10 acceptance models; a start that needs one of them loads it
  instead of compiling.

  With the flag, the worker blocks `cutlass.cute.compile` before the model loads. A model that needs a unit this wheel
  does not ship, or that reaches a CuTe DSL compile site without the pre-built hook, **fails to start**, raising
  `CutedslCompileBlocked` with the kernel's name and, for a listed kind, the exact line to add to a
  `tuned/cutedsl_units/` list. Some DeepSeek-V4 units are keyed on KV-cache layout values, so the same model served
  with other settings (for example a longer `--max-model-len`) may need other units. To run such a model on this
  wheel today, record its units and repackage; there is no run-time switch.

  Measured on GB10, Nemotron-3-Super NVFP4 (`--mamba-backend flashinfer`): engine init about 3 s shorter (14 skinny
  units no longer compiled); median time per output token at 1/2/4 requests 58.72/70.71/84.50 ms with pre-built units
  against 58.86-59.12/69.40-71.12/86.03-86.87 ms compiled (three control runs), so no decode difference.

## Other changes since 0.34.1.dev221

None outside the CuTe DSL work above.

## Tests

Scope (from the attached test log): gates; import check; tuned/gb10_acceptance_test.sh (stand-ins, all variants); python -m pytest tuned/tests
Skips by design: upstream's pytest suite (tests/) is not run (G3, recorded decision, docs/ARCHITECTURE.md); no multi-GPU tests
Result: === Full test suite summary: acceptance + tuned tests passed ===

The gate tests the unstamped wheel, in which every TunedFlags flag is False, so its acceptance run (4 PASS:
the two NemotronH stand-ins, deepseek-v4-tiny-random, qwen2-vl-tiny-random; 3 documented SKIPs; 57 tuned tests)
ran with CuTe DSL compiles allowed and no pre-built units. The baked flags were checked separately on this packaged
wheel, installed, with default environment. Every model logged "CuTe DSL kernel compiles are blocked in this process" and "torch.compile is off by default", and
none compiled or was refused a CuTe DSL kernel (no "is not pre-built" line, no `CutedslCompileBlocked`).

| model | settings | result |
|---|---|---|
| NVIDIA-Nemotron-3-Nano-4B-BF16 | acceptance settings (`LLM()`, max_model_len 512) | generated; 12 skinny units loaded |
| NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 | acceptance settings, `mamba_backend=flashinfer` | generated; 6 skinny units loaded |
| deepseek-v4-tiny-random | acceptance settings, `kv_cache_dtype=fp8_ds_mla` | generated; 3 skinny units loaded (warmup log), its 22 other listed units loaded with none compiled |
| qwen2-vl-tiny-random | acceptance settings | generated; needs no units |
| NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | `vllm serve --mamba-backend flashinfer --gpu-memory-utilization 0.75` | ready in 56 s, engine init 16.1 s; 14 skinny units loaded; random 512 in / 256 out: median TPOT 55.67 ms at 1 request (17.5 tok/s), 81.34 ms at 4 (46.9 tok/s) |

The first Super attempt rebooted the test node: the node's own health watchdog timed out `nvidia-smi -L` (8 s limit)
while Super was loading, alongside a driver `NV_ERR_NO_MEMORY` message. The GPU was not hung and vLLM kept running; the
same watchdog trip happened once before on that node during a Super load, with an earlier wheel. Not a wheel issue;
the rerun above completed.

## Install

```
pip install "vllm @ https://github.com/zbrad/vllm/releases/download/v0.34.1.dev231%2Bgb10.cu134.20261203.0/vllm-0.34.1.dev231+gb10.cu134.20261203.0-cp314-cp314-linux_aarch64.whl"
```
