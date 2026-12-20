#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Acceptance test for the GB10 software stack (torch/flash-attn/flashinfer,
# see requirements/gb10.txt): confirms vLLM can load and generate with small
# stand-ins for the two model families the flashinfer-jit-cache release's
# AOT build was scoped to (NemotronH hybrid Mamba+Attention, DeepSeek-V4
# MLA), without needing the real 120B/multi-hundred-GB checkpoints.
#
# On gb10 it runs strict no-JIT by default, as the shipped gb10 wheel does
# (tuned/package.sh sets TunedFlags.FLASHINFER_DISABLE_JIT for gb10 only):
# FLASHINFER_DISABLE_JIT=1 and FLASHINFER_NO_DOWNLOAD=1, so an op outside
# flashinfer's AOT cache, or a kernel artifact that is not installed, fails
# the run by name instead of being JIT-built or downloaded. Evidence that the
# stand-ins pass that way: 2026-12-11 at 96bc0e29ff, all four runnable ones
# passed with both set and flashinfer logged "runs pre-built kernels only"
# (an earlier note here said strict no-JIT coverage was not achievable with
# small stand-ins; that is no longer true). To allow JIT and downloads, pass
# both EMPTY: FLASHINFER_DISABLE_JIT= FLASHINFER_NO_DOWNLOAD= (flashinfer
# checks them truthily, so only empty vs non-empty matters). Other variants
# ship no flashinfer AOT cache for these ops (rtx40: tuned/repo.env) and keep
# JIT allowed.

set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# The toolkit venv's python (tuned/pre_package_test.sh and post_package_test.sh pass it). -I below keeps the repo root, the cwd, off sys.path,
# so `from vllm import` loads the installed wheel and not the source tree.
: "${TUNED_PYTHON:?TUNED_PYTHON must name the toolkit venv python (tuned/pre_package_test.sh sets it)}"
# The variant picks the strict no-JIT defaults, memory shares and skips below; it is never guessed. tuned/env.sh exports
# it, and pre_package_test.sh and post_package_test.sh source env.sh before running this script.
if [[ -z "${GPU_TUNED_VARIANT:-}" ]]; then
  echo "ERROR: gb10_acceptance_test.sh: GPU_TUNED_VARIANT is not set. Run it through tuned/pre_package_test.sh <variant> or" \
       "tuned/post_package_test.sh <variant>, or source tuned/env.sh <variant> (with CUDA_TAG set) first." >&2
  exit 2
fi

# flashinfer checks both truthily (flashinfer/jit/core.py, jit/cubin_loader.py). gb10:
# default both to 1 unless set; an explicit empty value (JIT allowed) is kept. Set here
# rather than left to the wheel, because a build tested before package.sh has the flag
# still False. Other variants: FLASHINFER_DISABLE_JIT is exported EMPTY rather than
# unset, since an explicit empty value wins over the wheel's setdefault
# (vllm/env_override.py) the same way.
if [[ "${GPU_TUNED_VARIANT}" == "gb10" ]]; then
  export FLASHINFER_DISABLE_JIT="${FLASHINFER_DISABLE_JIT-1}"
  export FLASHINFER_NO_DOWNLOAD="${FLASHINFER_NO_DOWNLOAD-1}"
else
  export FLASHINFER_DISABLE_JIT="${FLASHINFER_DISABLE_JIT-}"
fi

# Same assertion tuned/run_gb10.sh makes (see _check_flash_attn_ptx_compat
# in vllm/platforms/cuda.py): zbrad/flash-attention-vllm's tuned/build.sh
# compiles _vllm_fa2_C with CUDA_ARCHS=12.1a, a real native sm_121a cubin
# (verified via cuobjdump, no embedded PTX) -- not upstream's PTX-only
# consumer-Blackwell build the check otherwise guards against. Without
# this, the dense-NemotronH case below (flash-attn attention backend)
# fails on a driver/toolkit-skew false positive rather than exercising
# the actual stack.
export VLLM_FLASH_ATTN_NO_PTX="${VLLM_FLASH_ATTN_NO_PTX-1}"

# model_id:kv_cache_dtype:mamba_backend:label quadruples (kv_cache_dtype/
# mamba_backend empty -> vLLM defaults "auto"/"triton"). The -Tiny/
# -tiny-random entries are small stand-ins sharing the relevant AOT-scoped
# shapes (head_dim/qk_rope_head_dim) with the real target models, not the
# target models themselves.
#
# NemotronH (dense stand-in): runs with vLLM's default Triton Mamba SSU
# kernel (mamba_backend left unset below), NOT flashinfer's AOT-cached SSU
# op -- proves NemotronH runs correctly on the GB10 stack (flash-attn
# attention, flashinfer sampling, Triton mamba), not that flashinfer's SSU
# path works. Forcing mamba_backend="flashinfer" does NOT work for this
# specific model even with JIT allowed: Nemotron-3-Nano-4B-BF16's
# mamba_head_dim=80 fails a compile-time static_assert in flashinfer's own
# CUDA source ("DIM must be divisible by TMA_STATE_ROWS") -- a fundamental
# kernel limitation for that head dim, not an AOT-cache gap.
#
# NemotronH (NVFP4 MoE stand-in): nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4
# closes the gap the above paragraph used to describe as untestable. It
# shares Nemotron-3-Super-120B's mamba_head_dim=64 (confirmed via
# config.json) AND has real NVFP4-quantized routed MoE experts (confirmed
# via hf_quant_config.json, modelopt v0.29.0, group size 16) at a
# manageable 19GB/5-shard download -- unlike Nemotron-3-Nano-30B-A3B-BF16
# (right head_dim, but 63GB and unquantized) or Nano-4B (quantized-shape
# irrelevant since it's dense BF16, and wrong head_dim besides). Run here
# with mamba_backend="flashinfer" explicitly (independent of this script's
# global FLASHINFER_DISABLE_JIT setting -- see header comment): confirmed
# 2026-07-06 under FLASHINFER_DISABLE_JIT=1 (strict no-JIT) that
# `ssu_dispatch.py` selects "Using flashinfer Mamba SSU backend." and
# generates correctly, with no MissingJITCacheError -- i.e. flashinfer's
# AOT SSU cache genuinely covers mamba_head_dim=64, and NVFP4 MoE expert
# weight loading (the routed_experts.py copy_ fix from 989b7a835) works
# outside the DeepSeek-V4 codepath it was originally verified against.
# This does not substitute for testing the real Super-120B checkpoint
# (different scale entirely), but is the strongest available evidence
# short of that checkpoint that the combination works on this stack.
#
# Qwen2-VL (tiny-random): attempted to exercise the vision-language code
# path (qwen_vl_triton_warmup, guarded this session in e51fa53e77 against
# a missing-torchvision ImportError), but the model class can't even be
# imported without torchvision -- transformers/models/qwen2_vl/image_
# processing_qwen2_vl.py hard-imports `torchvision.transforms.v2` at
# module level, and vllm/model_executor/models/qwen2_vl.py pulls smart_
# resize from that module at import time. Confirmed 2026-09-12. Since
# 2026-11-17 gb10 depends on zbrad/vision's torchvision (requirements/gb10.txt)
# and this stand-in runs there; other variants have no torchvision yet and keep
# the deps-gap-torchvision skip below.
#
# DeepSeek-V3 (tiny-random): attempted to close the MLA-attention coverage
# gap left while both DeepSeek-V4 stand-ins below were skipped. Real
# MLA head dims, but shrunk too far for the stand-in's own good: FLASH_ATTN's
# MLA prefill kernel only supports specific real-world (qk_nope_head_dim,
# qk_rope_head_dim, v_head_dim) combinations, and this stand-in's
# (16, 16, 16) isn't one of them ("No valid MLA prefill backend found").
# Same failure shape as the NemotronH mamba_head_dim=80 limitation above --
# see mla-dims-too-small below. Confirmed 2026-09-12.
# GPU memory share vLLM may claim, as a fraction of the machine. The GB10 has ONE 121 GiB pool shared by the GPU, the OS
# and every other process (unified memory), and vLLM pre-allocates its KV cache to fill the share. The old 0.85 made it
# allocate a 95 GiB KV cache for a 4B model with a 512-token context, which exhausted the pool: the driver reported
# NV_ERR_NO_MEMORY, nvidia-smi hung, and the node's gb10-health-gate rebooted the machine (2026-10-19, mid-test). These
# stand-ins need weights (the NVFP4 30B MoE is the largest, about 18 GiB) plus a few GiB; 0.30 is about 36 GiB.
# rtx40 is a discrete 24 GiB card (RTX 4090), not a shared pool, and the NVFP4 30B stand-in's weights take 18.22 GiB.
# Three settings make it fit (measured on an RTX 4090 under WSL2, 2026-11-09; at 0.80 its KV cache was -0.71 GiB):
#   - NCCL_MAX_NCHANNELS=2: vLLM creates the world group and a group per parallel dimension (TP, PP, DP, PCP, EP,
#     ETP, ...), each an NCCL communicator even with one rank. Each cost 0.38-0.51 GiB of NCCL buffers with the default
#     channel count (world + 6 groups: 2.78 GiB); with 2 channels, 0.24 GiB in total. Free memory at engine start went
#     from 19.27 to 22.18 GiB. A single-rank communicator moves nothing between GPUs, so its channel count is unused.
#   - a 0.90 share (about 21.6 GiB): the NVFP4 stand-in's KV cache is then 1.29 GiB. About 2 GiB stays free for the
#     Windows desktop, which shares the GPU under WSL2 (0.5 GiB in use at idle).
#   - max_num_seqs=64: the NVFP4 NemotronH stand-in has 129 Mamba cache blocks at that share, and each decoding
#     sequence needs one, so vLLM's default of 256 refuses to start.
if [[ "${GPU_TUNED_VARIANT}" == "rtx40" ]]; then
  export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-2}"
  ACCEPT_GPU_MEM_UTIL="${ACCEPT_GPU_MEM_UTIL:-0.90}"
  ACCEPT_MAX_NUM_SEQS="${ACCEPT_MAX_NUM_SEQS:-64}"
fi
ACCEPT_GPU_MEM_UTIL="${ACCEPT_GPU_MEM_UTIL:-0.30}"
# Empty means vLLM's own default (gb10).
ACCEPT_MAX_NUM_SEQS="${ACCEPT_MAX_NUM_SEQS:-}"
# torchvision is a gb10 dependency only (requirements/gb10.txt); elsewhere the Qwen2-VL stand-in cannot import.
QWEN2_VL_SKIP="deps-gap-torchvision"
[[ "${GPU_TUNED_VARIANT}" == "gb10" ]] && QWEN2_VL_SKIP=""

MODELS=(
  "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16::::NemotronH (dense, stand-in for Nemotron-3-Super-120B)"
  "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-NVFP4::flashinfer::NemotronH (NVFP4 MoE, mamba_head_dim=64, stand-in for Nemotron-3-Super-120B's AOT-scoped MoE+SSU path)"
  "yujiepan/deepseek-v4-tiny-random:fp8_ds_mla:::DeepSeek-V4 MLA (tiny-random, stand-in for DeepSeek-V4-Flash)"
  "silence09/DeepSeek-V4-Pro-Tiny:fp8_ds_mla::bad-checkpoint:DeepSeek-V4 MLA (Pro-Tiny, second stand-in for cross-check)"
  "yujiepan/qwen2-vl-tiny-random:::${QWEN2_VL_SKIP}:Qwen2-VL (tiny-random, vision-language path + qwen_vl_triton_warmup torchvision guard)"
  "yujiepan/deepseek-v3-tiny-random:::mla-dims-too-small:DeepSeek-V3 MLA (tiny-random, BF16, closes the MLA-attention coverage gap)"
  "yujiepan/muse-spark-open-tiny-random:::trtllm-moe-sm100-only:Muse Spark (tiny-random, BF16, stand-in for Muse-Spark-Open-816B-A42B)"
)

# DeepSeek-V4 (tiny-random) runs: the DeepGEMM pin (82ca617e, cmake/external_projects/deepgemm.cmake) has the
# arch_major == 12 branch for the (gran_mn=1, gran_k=32) SF transform that DeepSeek-V4's NVFP4 expert scales need
# (the "Unknown SF transformation" gap, deepseek-ai/DeepGEMM#372). Until 2026-11-17 it was skipped as deepgemm-sm121;
# the last blocker was the FA4 cute/ tree's flash_attn imports (cmake/external_projects/vllm_flash_attn.cmake).
#
# Known, confirmed reasons the remaining models can't run on this stack today --
# these are documented skips, not failures of this test or of the gb10
# rework itself:
#   bad-checkpoint: this specific community checkpoint's config uses a
#     'hash_moe' mlp_layer_type not recognized by the installed
#     transformers/huggingface_hub version -- a checkpoint-schema
#     incompatibility unrelated to flashinfer or DeepGEMM. Retried
#     2026-11-17: the config now loads, but weight loading fails on a
#     checkpoint tensor named 'lm_lm_head' ("There is no module or parameter
#     named 'lm_lm_head' in DeepseekV4ForCausalLM"); still the checkpoint.
#   deps-gap-torchvision: the variant has no torchvision wheel (gb10 has one
#     since 2026-11-17, requirements/gb10.txt); transformers' Qwen2-VL image
#     processor hard-imports torchvision at module level, so vLLM can't even
#     import the model class. Blocks every Qwen2-VL model on that variant, not
#     a property of this specific tiny-random checkpoint.
#   mla-dims-too-small: FLASH_ATTN's MLA prefill kernel only supports
#     specific real-world head-dim combinations; this stand-in's shrunk
#     (16, 16, 16) qk_nope/qk_rope/v_head dims aren't among them
#     ("No valid MLA prefill backend found"). A real-scale DeepSeek-V3
#     checkpoint would use supported dims -- this is an artifact of
#     shrinking the model too far, not a stack regression.
#   trtllm-moe-sm100-only: Muse Spark's NVIDIA MoE runs only on flashinfer's
#     TRT-LLM fused MoE outside Hopper (vllm/models/muse_spark/nvidia/
#     muse_moe_runner.py: BF16 experts are hard-coded to FLASHINFER_TRTLLM and
#     ignore --moe-backend; NVFP4 raises NotImplementedError for any other
#     backend, and vLLM picks FLASHINFER_CUTLASS for NVFP4 on GB10). flashinfer
#     builds that module (fused_moe_trtllm_sm100) only for sm100/sm103/sm107,
#     so the sm121a jit-cache has none. Upstream gap, not a stack regression:
#     its open fallback PR (vllm #62064) still routes capability >= 10.0,
#     including sm12x, to TRT-LLM. Tried 2026-11-02: this stand-in loads and
#     fails in the TRT-LLM weight-layout conversion (its MoE hidden size 4 is
#     below the 128-wide block, so it would fail even with the kernel);
#     IlyasMoutawwakil/tiny-random-Muse-Spark-NVFP4 (config lacks
#     num_shared_experts) and trl-internal-testing/tiny-MuseSparkFor
#     ConditionalGeneration ("requires one RoPE theta per layer") do not load.
#     Revisit if upstream adds an sm12x MoE route for Muse Spark.

declare -a RESULTS=()
FAILED=0

for entry in "${MODELS[@]}"; do
  model_id="${entry%%:*}"
  rest="${entry#*:}"
  kv_cache_dtype="${rest%%:*}"
  rest="${rest#*:}"
  mamba_backend="${rest%%:*}"
  rest="${rest#*:}"
  skip_reason="${rest%%:*}"
  label="${rest#*:}"

  if [[ -n "${skip_reason}" ]]; then
    echo "=========================================="
    echo "Skipping: ${model_id} (${label})"
    echo "Reason: ${skip_reason} -- see script header for detail"
    echo "=========================================="
    RESULTS+=("SKIP  ${model_id}  (${label}) -- ${skip_reason}")
    continue
  fi

  echo "=========================================="
  echo "Testing: ${model_id} (${label})"
  echo "FLASHINFER_DISABLE_JIT=${FLASHINFER_DISABLE_JIT:-<empty, JIT allowed>}" \
    "FLASHINFER_NO_DOWNLOAD=${FLASHINFER_NO_DOWNLOAD:-<empty or unset, downloads allowed>}" \
    "kv_cache_dtype=${kv_cache_dtype:-auto} mamba_backend=${mamba_backend:-triton}"
  echo "=========================================="

  # Run from / : vllm's model-registry check spawns `python -m vllm.model_executor.models.registry`, which inherits the
  # cwd and (as -m) puts it on sys.path; with the repo root as cwd that child imported the source tree and its stale
  # in-tree extensions (vllm/*.so) instead of the installed wheel.
  if (cd / && "${TUNED_PYTHON}" -I -c "
from vllm import LLM, SamplingParams

kwargs = {}
if '${mamba_backend}':
    kwargs['mamba_backend'] = '${mamba_backend}'
if '${ACCEPT_MAX_NUM_SEQS}':
    kwargs['max_num_seqs'] = int('${ACCEPT_MAX_NUM_SEQS}')

llm = LLM(
    model='${model_id}',
    gpu_memory_utilization=${ACCEPT_GPU_MEM_UTIL},
    max_model_len=512,
    trust_remote_code=False,
    kv_cache_dtype='${kv_cache_dtype:-auto}',
    **kwargs,
)
sp = SamplingParams(max_tokens=16, temperature=0.0)
out = llm.generate(['Hello, my name is'], sp)
text = out[0].outputs[0].text
assert text, 'empty generation output'
print(f'ACCEPTANCE_OK: ${model_id}: {text!r}')
"); then
    RESULTS+=("PASS  ${model_id}  (${label})")
  else
    RESULTS+=("FAIL  ${model_id}  (${label})")
    FAILED=1
  fi
done

echo ""
echo "=========================================="
echo "Summary"
echo "=========================================="
for r in "${RESULTS[@]}"; do
  echo "${r}"
done

exit "${FAILED}"
