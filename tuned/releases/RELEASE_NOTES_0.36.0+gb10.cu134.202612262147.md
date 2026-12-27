# vLLM 0.36.0 — gb10 cu134 (0.36.0+gb10.cu134.202612262147)

Single-arch vllm wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Channel: release (a build of upstream release tag v0.36.0 plus the tuned commits and the four upstream
  Mistral 5 NemoChonk pull requests carried since 0.36.0rc2, which v0.36.0 does not include)
- Release label: 202612262147 (UTC build time, YYYYMMDDhhmm)
- Built from commit 72b17b6394b2cc769e1e3d2bd7b498b1106a9d61; tested at 72b17b6394b2cc769e1e3d2bd7b498b1106a9d61
- Upstream base: tag v0.36.0 (770a0d5eab90), merged in 97302c3dbf. The `upstream/main` merge-base the generated
  line named, `86057816a9`, is not the base
- Prebuilt dependencies: requirements/gb10.txt (torch, torchvision, flashinfer-python, flashinfer-jit-cache, flashinfer-jit-cache-sm121a, pyzmq) and https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.202612260724/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.202612260724-cp314-cp314-linux_aarch64.whl
- Wheel sha256: 918e731edeeb41ddb806bf9bbf55149fc10635069191f371f5662f99bcbd4a2f

## Changes since 0.36.0rc2+gb10.cu134.202612242244

- **Upstream v0.36.0, the release** (97302c3dbf; `tuned/repo.env` names it, 7868ded3f2). v0.36.0 is rc2 plus two
  upstream CI commits, so the vLLM code is rc2's; the five Buildkite scripts those commits touch were moved to
  `advisory_github/` by the merge tool. The wheel is versioned 0.36.0.
- **Rebuilt on the new GB10 stack** (72b17b6394): torch 2.15.0+gb10.cu134.202612260544 (NCCL 2.32.3), torchvision
  0.29.2+gb10.cu134.202612261327, FlashInfer 0.7.6.post1+gb10.cu134.202612260712 (the three wheels) and
  flash-attention 2.7.2.post1+gb10.cu134.202612260724. That flash-attention is built on cb32b88131, the commit
  v0.36.0 pins (rc2's wheel used one built on b273a02621); it drops FA2's append-KV kernels, which vLLM's wrapper
  does not call.
- **MXFP8 linears default to Marlin when CuTe DSL compiles are blocked** (40adfb2c97): FlashInfer's MXFP8 linears
  quantize activations with a CuTe DSL kernel compiled at first use, which the shipped gate stops. NemoChonk Nano no
  longer needs `--kernel-config '{"linear_backend_per_quant":{"mxfp8":"marlin"}}'` to start (rc2's notes said it
  did). Its test runs against the installed build (ca6ca3abe1).
- **The Triton-cache recorder runs each server under tuned-common's MemGuard** (2b6330d7de, tuned-common vendored at
  1533e6e): the variant's memory floor (16 GiB on gb10) stops a recipe's whole process group.
- Still carried ahead of an upstream release, unchanged since rc2: vllm-project/vllm#75326 (4eb33a976d), #75716
  (7445f2eda9), #75682 (606f26faa3), #75718 (c4b5a134dd).

The shipped cache: 955 Triton cubins in 868 kernel groups (37 MB) recorded from 12 recipes with this build, with
their DeepGEMM and TileLang kernels; plus the pre-built CuTe DSL units in `tuned/cutedsl_units/` (92 exported).

## Tests

Scope (from the attached test log): gates; import check; python -m pytest tuned/tests; tier under5 ungated; tuned/gb10_acceptance_test.sh (stand-ins, all variants)
Skips by design: upstream's pytest suite (tests/) is not run (G3, recorded decision, docs/ARCHITECTURE.md); no multi-GPU tests
Result: === Pre-package test summary: passed ===

Post-package test (`tuned/post_package_test.sh`, the shipped wheel, every gate on): package checks passed; the
acceptance test gave 4 PASS (Nemotron-3-Nano-4B-BF16, Nemotron-3-Nano-30B-A3B-NVFP4, deepseek-v4-tiny-random,
qwen2-vl-tiny-random) and 3 known SKIP (DeepSeek-V4-Pro-Tiny bad checkpoint, deepseek-v3-tiny MLA dims too small,
muse-spark TRT-LLM MoE SM100-only); all 12 recipes served, smallest tier first, with 0 failed requests and 0 blocked
builds (NemoChonk Nano: 808 requests, Nemotron-3-Super-120B: 731). "=== Post-package test summary: passed ===".
The lowest MemAvailable during it was 19.0 GiB.

Known limits: a model or serving setting outside the recipes can still fail to start under the shipped gates on an
unrecorded Triton kernel or CuTe DSL unit.

## Install

```
pip install "vllm @ https://github.com/zbrad/vllm/releases/download/v0.36.0%2Bgb10.cu134.202612262147/vllm-0.36.0+gb10.cu134.202612262147-cp314-cp314-linux_aarch64.whl"
```
