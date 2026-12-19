# vLLM 0.35.0 — gb10 cu134 (0.35.0+gb10.cu134.202612190943)

Single-arch vllm wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Channel: release tag (a build of upstream release v0.35.0 plus the tuned commits; published as a pre-release)
- Release label: 202612190943 (UTC build time, YYYYMMDDhhmm)
- Built from commit 14b718806ccd0dee06e77c8ac9b84c72a00b5e4d; tested at 14b718806ccd0dee06e77c8ac9b84c72a00b5e4d
- Upstream base: tag v0.35.0 (4cc0dd4cb95e7cbe783e2532778520cfda95b914), merged in 71c4464d9f
- Prebuilt dependencies: requirements/gb10.txt (torch, torchvision, flashinfer-python, flashinfer-jit-cache, flashinfer-jit-cache-sm121a) and https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.20261113.0/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.20261113.0-cp314-cp314-linux_aarch64.whl
- Wheel sha256: c44d60b74c160b36894f4d986b5a3493ca7b273b4f61d844ef62d36c5139be0e

## Changes since 0.35.0rc1.dev990

- **First release from the `tuned-builds-0.35.0` branch.** Tuned branches now follow upstream release tags only, so
  this build is upstream's v0.35.0 release, not a commit of upstream main (dev990 was main past v0.34.0). The branch
  was cut from the v0.34.0 merge, v0.35.0 merged in 71c4464d9f, and the fork's commits carried over.
- **FlashInfer 0.7.6.post1+gb10.cu134.202612190824** (d05f3a48ff), replacing 0.7.6.post1+gb10.cu134.20261210.0. That
  FlashInfer pre-release ships the SM12x GDN prefill kernels (Qwen3.5-family linear attention) pre-built, and pins
  nvidia-cutlass-dsl 4.8.0 and apache-tvm-ffi 0.1.11 to match this wheel's; see its release notes. torch, torchvision
  and triton (3.8.0) are unchanged.
- gb10 acceptance runs strict (no FlashInfer JIT, no downloads) by default, as the shipped wheel does (bd3df64370).
- Build preflight fixes for this branch: the test pins follow upstream v0.35.0 (transformers 5.25.1,
  huggingface-hub 2.4.0; cf8ab703a5), and the relative-import check skips the build-generated vllm/_version.py
  (14b718806c).
- Repository housekeeping, no change to the wheel's behaviour: agent rule files and upstream automation moved off
  default-loaded paths (de4c34b9b7, 1e34673b99); tuned-common vendored up to a0da67e; UTC stamp labels (a1374bedfc,
  be29b8a98e).

The shipped cache: 709 Triton cache entries, 17.5 MB uncompressed in `vllm/tuned_triton_cache/` (counted from the
wheel), recorded from 7 recipes; plus the pre-built CuTe DSL units in `tuned/cutedsl_units/` (66 lines across 4
models).

## Tests

Scope (from the attached test log): gates; import check; python -m pytest tuned/tests; tuned/gb10_acceptance_test.sh (stand-ins, all variants)
Skips by design: upstream's pytest suite (tests/) is not run (G3, recorded decision, docs/ARCHITECTURE.md); no multi-GPU tests
Result: === Full test suite summary: acceptance + tuned tests passed ===

Shipped-cache verify (`tuned/triton_cache.sh verify`, the stamped wheel in a fresh venv, Triton cache gate on): all 7
recipes passed with 0 Triton builds blocked, and the acceptance test with the wheel's own defaults gave 4 PASS
(Nemotron-3-Nano-4B-BF16, Nemotron-3-Nano-30B-A3B-NVFP4, deepseek-v4-tiny-random, qwen2-vl-tiny-random) and 3 known
SKIP (DeepSeek-V4-Pro-Tiny bad checkpoint, deepseek-v3-tiny MLA dims too small, muse-spark TRT-LLM MoE SM100-only):
"Acceptance with the shipped cache: passed".

Known limit: models outside the recipes (for example Qwen3.5-family, MiniCPM5, LFM2.5) still fail to start under the
shipped gates on unrecorded Triton kernels and CuTe DSL units; adding them is the next build.

## Install

```
pip install "vllm @ https://github.com/zbrad/vllm/releases/download/v0.35.0%2Bgb10.cu134.202612190943/vllm-0.35.0+gb10.cu134.202612190943-cp314-cp314-linux_aarch64.whl"
```
