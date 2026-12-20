# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flags a tuned wheel carries (zbrad/vllm tuned-builds; no upstream counterpart).

In a source checkout nothing is asserted. `tuned/package.sh` rewrites the values
below inside the wheel, and only after it has checked the compiled libraries. The
code then reads the wheel, not the environment of whatever launched it, so a tuned
install behaves the same however it is started.

Keep the assignment lines exactly as written: package.sh edits them with sed, and
`tuned/tests/test_tuned_flags.py` fails if the two disagree.
"""


class TunedFlags:
    """Build-time assertions about this install."""

    # True only if package.sh verified, with cuobjdump, that
    # vllm_flash_attn/_vllm_fa2_C holds native cubins for the wheel's arch and no
    # PTX, so it can never need the driver to JIT-compile PTX at run time.
    FLASH_ATTN_FA2_NATIVE_ONLY: bool = False

    # Default for FLASHINFER_DISABLE_JIT and FLASHINFER_NO_DOWNLOAD: an op outside the
    # shipped AOT cache, or a kernel artifact not installed, is a hard error, not a
    # silent JIT build or download. Applied with setdefault in vllm/env_override.py,
    # so an explicit (even empty) value still wins.
    FLASHINFER_DISABLE_JIT: bool = False

    # Default NCCL_MAX_NCHANNELS=2 when the whole job is one process (world size
    # across DP is 1). vLLM still creates an NCCL communicator per parallel group
    # with one rank each, and with NCCL's default channel count each held 0.38-0.51
    # GiB of buffers (about 3 GiB in all on a 24 GiB RTX 4090); 2 channels cut that
    # to 0.24 GiB. Applied with setdefault in vllm/v1/worker/gpu_worker.py, so an
    # explicit value still wins, and never for more than one rank.
    NCCL_SINGLE_RANK_FEW_CHANNELS: bool = False

    # Default torch.compile off: an unset compilation mode resolves to NONE instead of
    # VLLM_COMPILE (vllm/config/vllm.py), so CUDA graphs stay but nothing is compiled
    # per model. Measured on gb10 (2026-11-21): within ~1% on dense models and an MoE,
    # ~3% slower on a hybrid Mamba MoE, 14-17 s faster cold start, no per-model
    # torch.compile cache to build or ship. An explicit mode (-cc.mode=3) still wins.
    TORCH_COMPILE_OFF_BY_DEFAULT: bool = False

    # Any CuTe DSL kernel compile (cutlass.cute.compile) is a hard error, raised
    # naming the kernel (vllm/ext/cutedsl_gate.py, installed by the worker before
    # the model loads), and a skinny GEMM unit the wheel does not ship pre-built is
    # one too. Set only for a wheel that ships the pre-built units of
    # tuned/cutedsl_units/ and whose variant opts in (repo.env): a model with a
    # unit not listed there, or any other CuTe DSL kernel, then fails to start.
    CUTEDSL_COMPILE_BLOCKED: bool = False

    # Triton runs kernels only from the cache shipped in the wheel
    # (vllm/tuned_triton_cache/, recorded by running each supported model): any
    # Triton build, at startup or while serving, is a hard error naming the
    # artifact (vllm/ext/triton_gate.py). Applied with setdefault in
    # vllm/env_override.py, so an explicit TRITON_CACHE_DIR or
    # TRITON_CACHE_MANAGER still wins; setting both is how a cache is recorded.
    TRITON_CACHE_ONLY: bool = False

    # DeepGEMM and TileLang run kernels only from those shipped beside the Triton
    # cache (vllm/tuned_triton_cache/_deepgemm and _tilelang, recorded in the same
    # runs): neither compiles at run time. DG_JIT_CACHE_DIR names an empty
    # per-process root, then the shipped one, and DG_JIT_NVCC_COMPILER names the
    # shipped stub, which answers `--version` with the recording's nvcc (part of
    # every DeepGEMM cache key) and refuses any compile; the worker installs
    # vllm/ext/tilelang_gate.py. Applied with setdefault in vllm/env_override.py, so
    # explicit values still win; setting them is how the kernels are recorded.
    DEEPGEMM_TILELANG_CACHE_ONLY: bool = False
