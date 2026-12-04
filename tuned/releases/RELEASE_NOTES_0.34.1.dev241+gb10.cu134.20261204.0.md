# vLLM 0.34.1.dev241 — gb10 cu134 (0.34.1.dev241+gb10.cu134.20261204.0)

Single-arch vllm wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Channel: dev (a build of upstream main, not of an upstream release tag; published as a pre-release)
- Release label: 20261204.0 (UTC date of the tuned commit)
- Built from commit fefcf02c69a859db50e0acb501e46f4b06154603; tested at fefcf02c69a859db50e0acb501e46f4b06154603; packaged at a9bcae63d6 (tuned/triton_cache.sh fix only)
- Upstream base: upstream/main merge-base 34b780fe66bdf3df173358774eb4f29f684b8368 (unchanged since 0.34.1.dev221)
- Prebuilt dependencies: requirements/gb10.txt (torch, torchvision, flashinfer-python, flashinfer-jit-cache, flashinfer-jit-cache-sm121a) and https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.20261113.0/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.20261113.0-cp314-cp314-linux_aarch64.whl
- Wheel sha256: 4dcf751947c0ab332c7daee9d65f856fd8e748b905152c69410616ce158504c1

## Behaviour changes

- **Triton kernels ship pre-built, and a run-time Triton compile is an error**
  (`TunedFlags.TRITON_CACHE_ONLY`, 7eb88b0445, turned on for gb10 in fefcf02c69). Triton compiles a kernel the first
  time vLLM calls it with a new specialization, at every cold start and sometimes mid-serving. This wheel ships those
  kernels in `vllm/tuned_triton_cache/` (683 kernels, 26 MB, sm_121a cubins built by the ptxas bundled with triton
  3.8.0), recorded by serving each supported model with about 4,000 requests covering prompt lengths, batch sizes and
  sampling features (`tuned/record_triton_cache.py`, recipes in `tuned/triton_cache_recipes/`):
  Nemotron-3-Super-120B-A12B-NVFP4 and the four gb10 acceptance models, each with the serve arguments in its recipe.

  Importing vllm sets `TRITON_CACHE_DIR` to that directory and `TRITON_CACHE_MANAGER` to
  `vllm.ext.triton_gate:TritonCacheOnlyManager`, plus `TRITON_DISABLE_LINE_INFO=1` and `TRITON_PTXAS_PATH` /
  `TRITON_PTXAS_BLACKWELL_PATH` naming triton's bundled ptxas (each kernel's cache key holds these). Values you set
  yourself are kept, but any of them other than these defaults makes kernels miss. The cache is read only; nothing is
  written at run time.

  **Strict:** a kernel not in the cache raises `TritonBuildBlocked` naming it. At startup the model fails to start;
  while serving, the engine stops and **every request in flight fails**. That happens for:
  - a model other than the five above;
  - other serve settings than the recipe's: for example `--max-num-seqs 8` on Nemotron-3-Nano-4B fails at startup
    (checked), and `--max-model-len` changes the kernel set too;
  - features not recorded: speculative decoding, LoRA, watermarking, thinking budget, prompt embeddings;
  - torch.compile turned back on (Inductor's kernels are not recorded; it is off by default).
  To serve another model or setting, add a recipe, record and repackage; there is no run-time switch.

- **triton is pinned to 3.8.0** in requirements/gb10.txt (23fd88a445). Nothing pinned it before: a fresh install
  of dev231 resolved triton 3.9.0, which this build was never tested with.

## Other changes since 0.34.1.dev231

Release tooling only (tuned/): `tuned/triton_cache.sh record|verify`, package.sh shipping the cache, release.sh
requiring a passing verify for this wheel (00da291d3a, d31f103ed0, 878db347d9, 3fe6fd9303, a9bcae63d6); smoke_test.sh
runs its kernel tests with stock Triton, since one covers a kernel no supported model uses (44bd257ad6).

## Tests

Scope (from the attached test log): gates; import check; tuned/gb10_acceptance_test.sh (stand-ins, all variants); python -m pytest tuned/tests
Skips by design: upstream's pytest suite (tests/) is not run (G3, recorded decision, docs/ARCHITECTURE.md); no multi-GPU tests
Result: === Full test suite summary: acceptance + tuned tests passed ===

The gate tests the unstamped wheel, in which every TunedFlags flag is False (Triton compiles allowed, no cache).
The packaged wheel was checked separately, installed into the build venv with its own defaults
(`tuned/triton_cache.sh verify`, log attached): each of the five recipes served about 730-830 other requests than
the recording used (seeded random prompt lengths, batch sizes, sampling values, structured output, images for
qwen2-vl).

| recipe | requests ok | failed | Triton builds blocked | engine alive after |
|---|---|---|---|---|
| NVIDIA-Nemotron-3-Nano-4B-BF16 | 731 | 0 | 0 | yes |
| NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 | 731 | 0 | 0 | yes |
| deepseek-v4-tiny-random | 749 | 0 | 0 | yes |
| qwen2-vl-tiny-random | 831 | 0 | 0 | yes |
| NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | 731 | 0 | 0 | yes |

Smoke test on the packaged wheel: passed. The recording's first Super attempt rebooted the test node through its own
health watchdog (`nvidia-smi -L` over 8 s during the load, the third time on that node); the watchdog was changed to
tolerate slow probes and the rerun completed. Not a wheel issue.

## Install

```
pip install "vllm @ https://github.com/zbrad/vllm/releases/download/v0.34.1.dev241%2Bgb10.cu134.20261204.0/vllm-0.34.1.dev241+gb10.cu134.20261204.0-cp314-cp314-linux_aarch64.whl"
```
