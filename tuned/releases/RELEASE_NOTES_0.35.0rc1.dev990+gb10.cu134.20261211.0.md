# vLLM 0.35.0rc1.dev990 — gb10 cu134 (0.35.0rc1.dev990+gb10.cu134.20261211.0)

Single-arch vllm wheel for NVIDIA GB10 (DGX Spark, Blackwell, SM 12.1 accelerated) (TORCH_CUDA_ARCH_LIST=12.1a), CUDA 13.4.

- Channel: dev (a build of upstream main, not of an upstream release tag; published as a pre-release)
- Release label: 20261211.0 (UTC date of the tuned commit)
- Built from commit 7f414c6ab81ad22a7302ad0655f11a8e4b124fcc; tested at 7f414c6ab81ad22a7302ad0655f11a8e4b124fcc
- Upstream base: upstream/main merge-base bb0f90db102dea4361349fca3dda05001853c4f5 (2414 upstream commits after
  0.34.1.dev241's base 34b780fe66; merged in b6f238ce31)
- Prebuilt dependencies: requirements/gb10.txt (torch, torchvision, flashinfer-python, flashinfer-jit-cache, flashinfer-jit-cache-sm121a) and https://github.com/zbrad/flash-attention-vllm/releases/download/v2.7.2.post1%2Bgb10.cu134.20261113.0/vllm_flash_attn-2.7.2.post1%2Bgb10.cu134.20261113.0-cp314-cp314-linux_aarch64.whl
- Wheel sha256: 0b3b6159185d0dd8f977104ef000f5beb43d5fb9b0f24e0887b369b1fe3c3d06

## Changes since 0.34.1.dev241

- **FlashInfer 0.7.6.post1** (`v0.7.6.post1+gb10.cu134.20261210.0`, a25eeff96f), replacing 0.7.4+gb10.cu134.20261122.0;
  upstream's requirements/cuda.txt pins flashinfer-python 0.7.6.post1 too. Also following upstream cuda.txt:
  nvidia-cudnn-frontend >=1.33.0 and humming-kernels 0.1.20 (03b2c537be). torch, torchvision and triton (3.8.0) are
  unchanged.
- **Fixed: NemotronH at the acceptance test's settings was blocked in 0.34.1.dev241.** Its shipped Triton cache was
  recorded at `--max-model-len 8192` only. At 512 tokens (the acceptance test's setting, a 0.30 share) both NemotronH
  stand-ins failed to start with `TritonBuildBlocked` (postprocess_mamba_fused_kernel); dev241's checks missed it because
  the acceptance test runs on the unstamped wheel, with the cache gate off. Two recipes now record those settings
  (7f414c6ab8), and this wheel was also run through the acceptance test with its own defaults, gate on (below).
  Other `--max-model-len` or `--max-num-seqs` values than a recipe's can still be blocked: see the dev241 notes.
- The Super-120B recipe records at `--gpu-memory-utilization 0.70` (df6a244eb2), so recording stays above the 16 GiB
  memory guard (lowest seen this time: 19 GiB).
- Tooling: build.sh runs a preflight and full_test.sh runs tuned/tests before acceptance, to fail before the compile
  on drift (96bc0e29ff); package.sh rewrites a DRAFT notes file on every run (996b90f29f; dev988's draft had kept the
  cache-less wheel's sha256); tuned-common vendored with vendor.py (0726a34bec, 21164cca47).
- Repository housekeeping, no change to the wheel's behaviour: agent rule files moved off default-loaded paths
  (73cc1b4ad6), six tracked files matching .gitignore moved to ignored_tracked/ (46caf22ce3), and the two ROCm HIP
  modules moved into `hip` packages (4270a7c811, a0efffb632).

The shipped cache: 669 Triton cache entries, 14.9 MB uncompressed in `vllm/tuned_triton_cache/` (counted from the
wheel), recorded from 7 recipes.

## Tests

Scope (from the attached test log): gates; import check; python -m pytest tuned/tests; tuned/gb10_acceptance_test.sh (stand-ins, all variants)
Skips by design: upstream's pytest suite (tests/) is not run (G3, recorded decision, docs/ARCHITECTURE.md); no multi-GPU tests
Result: === Full test suite summary: acceptance + tuned tests passed ===

The gate tests the unstamped wheel, in which every TunedFlags flag is False (Triton compiles allowed, no cache).
The packaged wheel was checked separately, installed into the build venv with its own defaults:

- `tuned/triton_cache.sh verify` (log attached): each recipe served other requests than the recording used.

| recipe | requests ok | failed | Triton builds blocked | engine alive after |
|---|---|---|---|---|
| NVIDIA-Nemotron-3-Nano-4B-BF16 (8192) | 731 | 0 | 0 | yes |
| NVIDIA-Nemotron-3-Nano-4B-BF16 (512, acceptance settings) | 765 | 0 | 0 | yes |
| NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 (8192) | 731 | 0 | 0 | yes |
| NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4 (512, acceptance settings) | 765 | 0 | 0 | yes |
| deepseek-v4-tiny-random | 749 | 0 | 0 | yes |
| qwen2-vl-tiny-random | 831 | 0 | 0 | yes |
| NVIDIA-Nemotron-3-Super-120B-A12B-NVFP4 | 731 | 0 | 0 | yes |

- `tuned/gb10_acceptance_test.sh` with the cache gate on: PASS for Nemotron-3-Nano-4B-BF16,
  Nemotron-3-Nano-30B-A3B-NVFP4, deepseek-v4-tiny-random and qwen2-vl-tiny-random; the three documented skips
  (bad-checkpoint, mla-dims-too-small, trtllm-moe-sm100-only); no Triton build blocked.
  Run after verify, with the packaged wheel still installed: `TUNED_PYTHON=tuned/build/cu134/venv/bin/python bash
  tuned/gb10_acceptance_test.sh` (no TRITON_* variables set); its log is not attached.
- Smoke test on the packaged wheel: passed.

## Install

```
pip install "vllm @ https://github.com/zbrad/vllm/releases/download/v0.35.0rc1.dev990%2Bgb10.cu134.20261211.0/vllm-0.35.0rc1.dev990+gb10.cu134.20261211.0-cp314-cp314-linux_aarch64.whl"
```
