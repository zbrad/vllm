# vLLM 0.36.0rc2 — gb10 cu134 (0.36.0rc2+gb10.cu134.202612242244)

Single-arch vllm wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Channel: release candidate (a build of upstream pre-release tag v0.36.0rc2 plus the tuned commits and four upstream
  Mistral 5 NemoChonk pull requests; published as a pre-release)
- Release label: 202612242244 (UTC build time, YYYYMMDDhhmm)
- Built from commit 4d258c0fed1309c4442a9769ce8abea848b7710b; tested at 4d258c0fed1309c4442a9769ce8abea848b7710b
  (later commits touch tuned/ only: the NemoChonk recipe, CuTe DSL units and recorder fix in 178bd8f187)
- Upstream base: tag v0.36.0rc2 (a0c6a959be5875d0f62c08537dc24b8fc2412b84), merged in e8440e764d
- Prebuilt dependencies: requirements/gb10.txt (torch, torchvision, flashinfer-python, flashinfer-jit-cache, flashinfer-jit-cache-sm121a, pyzmq) and https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.20261113.0/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.20261113.0-cp314-cp314-linux_aarch64.whl
- Wheel sha256: 18db716956c74d74be9762007fa97bc9ebcf39705a7b3467ba816809b1b4069e

## Changes since 0.35.0+gb10.cu134.202612190943

- **First build from the `tuned-builds-0.36.0` branch, on upstream's release candidate v0.36.0rc2.** The branch was
  cut from `tuned-builds-0.35.0` and rc2 merged in e8440e764d (64 conflicts; the commit message lists each
  resolution). Upstream moved CUDA arch selection into `cmake/cuda_archs.cmake`, so the native-only rule
  (`VLLM_TUNED_NATIVE_ONLY`: a cross-major +PTX arch builds natively for 12.1a, no PTX) is re-implemented there; the
  fork's 12.1, Marlin 8.9 and 10.3a-only GDN changes are re-applied to rc2's CMakeLists.txt. The wheel is versioned
  0.36.0rc2 (`tuned/upstream_version.py` accepts rcN tags, 42f1f2c5b0).
- **Mistral 5 NemoChonk support**, cherry-picked from upstream main ahead of a release: vllm-project/vllm#75326
  (4eb33a976d), #75716 (7445f2eda9), #75682 (606f26faa3), #75718 (c4b5a134dd).
- **NemoChonk Nano 95B-A7B Preview is a shipped recipe** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, revision
  001e8a39): text, TP 1, `--max-model-len 8192 --gpu-memory-utilization 0.65`, Mistral tokenizer, config and load
  formats. Under the shipped gates it must be served with
  `--kernel-config '{"linear_backend_per_quant":{"mxfp8":"marlin"}}'`: FlashInfer's MXFP8 linears quantize
  activations with a CuTe DSL kernel (`MXFP8QuantizeSwizzledKernel`) compiled at run time, which the CuTe DSL gate
  stops, so the 88 MXFP8 dense linears run on Marlin (weight-only; activations unquantized). The routed MXFP4 experts
  are on Marlin by default on SM 12.x. Its 12 skinny GEMM units ship pre-built. Not recorded: image inputs, MTP
  speculative decoding, and other context lengths. NemoChonk Flash (422B) does not fit one GB10.
- Everything on `tuned-builds-0.35.0` since the 0.35.0 release, unpublished until now: FlashInfer
  0.7.6.post1+gb10.cu134.202612191439 (bba42ac9e0, replacing 202612190824); FlashInfer's CUDA norms when CuTe DSL
  compiles are blocked (2fed31d1d7); zbrad/pyzmq 27.3.0+ipc.20261110.0 (82e8c371ba); models the shipped Triton cache
  cannot serve are refused before their weights load (5d449dfb82); DeepGEMM and TileLang run only shipped kernels
  (097e3d419e, 6462060afd); tiered tests run smallest tier first (601b9c78c9, be074fb404, 5ade8fbaf2); recipes for
  LFM2.5-24B-A2B, Ornith-1.5-35B-A3B-NVFP4, Qwen3.8-27B and DeepSeek-V2-Lite-Chat (fb178c7dd1, 3451446a5c).
- Dependencies follow rc2 (transformers >= 5.18.0, < 5.28.0; huggingface_hub >= 2.6.0; test pins transformers 5.27.0,
  huggingface-hub 2.6.0, 377e033bda). The tuned setuptools floor (>= 84.2) is kept (4d258c0fed). torch 2.15.0,
  torchvision 0.29.2 and triton 3.8.0 are unchanged.
- Repository housekeeping, no change to the wheel's behaviour: five upstream agent rule files moved off
  default-loaded paths (34edd34528).

The shipped cache: 955 Triton cubins in 868 kernel groups (37 MB) recorded from 12 recipes, with their DeepGEMM and
TileLang kernels; plus the pre-built CuTe DSL units in `tuned/cutedsl_units/` (111 lines across 9 models).

## Tests

Scope (from the attached test log): gates; import check; python -m pytest tuned/tests; tier under5 ungated; tuned/gb10_acceptance_test.sh (stand-ins, all variants)
Skips by design: upstream's pytest suite (tests/) is not run (G3, recorded decision, docs/ARCHITECTURE.md); no multi-GPU tests
Result: === Pre-package test summary: passed ===

Post-package test (`tuned/post_package_test.sh`, the shipped wheel, every gate on): package checks passed; the
acceptance test gave 4 PASS (Nemotron-3-Nano-4B-BF16, Nemotron-3-Nano-30B-A3B-NVFP4, deepseek-v4-tiny-random,
qwen2-vl-tiny-random) and 3 known SKIP (DeepSeek-V4-Pro-Tiny bad checkpoint, deepseek-v3-tiny MLA dims too small,
muse-spark TRT-LLM MoE SM100-only) with 0 kernel builds blocked; all 12 recipes served, smallest tier first, with 0
failed requests and 0 blocked builds (NemoChonk Nano: 808 requests). "=== Post-package test summary: passed ===".
Not run: upstream's `tests/models/mistral` tests.

NemoChonk Nano answer check (the shipped wheel, gates on, the recipe's settings, `reasoning_effort` low, temperature
1.0): "primes below 100" gave 25, "17 * 23" gave 391, "capital of Australia" gave Canberra. With no
`--reasoning-parser` the thinking comes back inside `content` as `[THINK]...[/THINK]`; upstream's recipe
(`recipes/models/mistralai/NemoChonk-Nano-95B-A7B-Preview.yaml`) adds `--reasoning-parser` and the Mistral tool-call
parser, which were not tested on this build.

Known limits: a model or serving setting outside the recipes can still fail to start under the shipped gates on an
unrecorded Triton kernel or CuTe DSL unit. pillow 13.0.0 has CVE-2026-137940, with no fixed release yet (audit
warning).

## Install

```
pip install "vllm @ https://github.com/zbrad/vllm/releases/download/v0.36.0rc2%2Bgb10.cu134.202612242244/vllm-0.36.0rc2+gb10.cu134.202612242244-cp314-cp314-linux_aarch64.whl"
```
