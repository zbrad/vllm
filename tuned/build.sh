#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# tuned/build.sh <variant> — build the vllm wheel for one GPU variant (gb10/rtx40/rtx50) and one CUDA
# toolkit. It creates the toolkit's build venv (tuned/build/<cuda-tag>/venv), installs the build and
# runtime dependencies into it, then makes the unstamped wheel with tuned/wheel.sh. The compile is the
# long step. Nothing is installed into the user site or ~/.local: the venv is this toolkit's own.
#
#   CUDA_TAG=cu134 bash tuned/build.sh gb10
#
# Stage order (docs/ARCHITECTURE.md B3): build.sh -> pre_package_test.sh -> package.sh -> post_package_test.sh ->
# (review and commit the release notes) -> release.sh -> publish.sh.
#
# requirements/gb10.txt stays under requirements/: setup.py reads it, and its `-r common.txt` resolves
# relative to that directory.
set -euo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/build.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"

command -v python3 &>/dev/null || { echo "ERROR: python3 not found on PATH." >&2; exit 1; }

VENV_DIR="${GPU_TUNED_VENV_DIR}"
# Create or reuse (verified), activate, upgrade pip, current setuptools: one shared setup (C9, tuned-common).
gpu_tuned_setup_build_venv "${VENV_DIR}" "${REPO_ROOT}" || exit 1

echo "=========================================="
echo "Building vllm for ${GPU_TUNED_HW_LABEL}"
echo "=========================================="
echo "Toolkit:   ${CUDA_TAG} (${CUDA_HOME})"
echo "Venv:      ${VENV_DIR}"
echo "Python:    $(python3 --version)"
echo ""

# Preflight, before any dependency install or compile: the checks that need neither the wheel nor a GPU. A requirements
# pin left behind by an upstream merge, or a relative import broken by a module move, otherwise surfaced only at the end
# of the pre-package test (2026-12-11: the rtx40 pins, the test pins and mxfp4/hip/rdna3.py, each after a full compile).
echo "Preflight: requirements pins and relative imports"
pip install --quiet "$(grep -E '^pytest==' tuned/requirements-test.txt)"
python3 -m pytest -q -p no:cacheprovider tuned/tests/test_gb10_requirements.py tuned/tests/test_relative_imports.py \
    || { echo "ERROR: preflight failed; fix the above before building." >&2; exit 1; }
echo ""

echo "Installing build-time requirements..."
pip install --upgrade pip
pip install build wheel

if [[ "${GPU_TUNED_NEEDS_PREBUILT_DEPS}" == "true" ]]; then
    # torch comes from requirements/<variant>.txt (a pinned zbrad/pytorch wheel), so the cuda.txt pin is dropped.
    grep -v '^torch' requirements/build/cuda.txt | pip install -r /dev/stdin
    echo "Installing ${GPU_TUNED_VARIANT} requirements (torch @ URL, flashinfer, etc.)"
    pip install -r "requirements/${GPU_TUNED_VARIANT}.txt"
    echo "Installing prebuilt vllm_flash_attn wheel (native ${GPU_TUNED_TORCH_ARCH}, no PTX, no FA3)"
    # --no-deps: its own metadata pins the stock torch it was built against, not the tuned torch above.
    pip install --no-deps "${GPU_TUNED_FLASH_ATTN_WHEEL_URL}"

    echo "Auditing already-installed tuned packages"
    # Non-fatal: surfaces a stock torch or flashinfer that replaced a tuned one before the build relies on it.
    gpu_tuned_audit_pinned pip "torch=${GPU_TUNED_VARIANT}" "vllm_flash_attn=${GPU_TUNED_VARIANT}" "flashinfer-python=${GPU_TUNED_VARIANT}"
    gpu_tuned_audit_stray pip flashinfer-cubin
    # Fatal (H15): every zbrad-published package in the build venv is zbrad's build, at its pin.
    gpu_tuned_check_zbrad_builds "${VENV_DIR}" "${GPU_TUNED_VARIANT}" "requirements/${GPU_TUNED_VARIANT}.txt" || exit 1

    echo "Validating installed build-info stamps carry provenance for this variant"
    # Fatal on purpose: a missing or wrong stamp means an unstamped producer wheel or a wrong install.
    TORCH_CUDA_SO="$(python3 -c 'import os, torch; print(os.path.join(os.path.dirname(torch.__file__), "lib", "libtorch_cuda-tuned.so"))')"
    gpu_tuned_verify_build_info_json "${TORCH_CUDA_SO}" "variant=${GPU_TUNED_VARIANT}" "package=torch" || exit 1
    FA2_SO="$(python3 -c 'import os, vllm_flash_attn; print(os.path.join(os.path.dirname(vllm_flash_attn.__file__), "_vllm_fa2_C.abi3.so"))')"
    # The flash-attention-vllm wheels from 20261028.0 on carry the JSON stamp (.tuned_build_info); the legacy section is emptied.
    gpu_tuned_verify_build_info_json "${FA2_SO}" "variant=${GPU_TUNED_VARIANT}" || exit 1
else
    echo "Installing build-time requirements (cmake, ninja, setuptools-rust, ...)"
    pip install -r requirements/build/cuda.txt
    echo "Installing runtime requirements (setup.py's install_requires)"
    pip install -r requirements/cuda.txt
fi
# The current setuptools, installed last (C8, tuned-common): requirements/build/cuda.txt above caps it at <81 and
# would otherwise leave the build venv on 80.x. wheel.sh builds with --no-isolation, so pyproject's cap is not enforced.
gpu_tuned_install_setuptools || exit 1

echo ""
bash "${REPO_ROOT}/tuned/wheel.sh" "${GPU_TUNED_VARIANT}"

echo ""
echo "=========================================="
echo "Build complete (${GPU_TUNED_HW_LABEL})."
echo "=========================================="
echo "Label:        $(cat "${GPU_TUNED_BUILD_ROOT}/release-label")"
echo "Build commit: $(cat "${GPU_TUNED_BUILD_ROOT}/build-commit")"
echo "Next: CUDA_TAG=${CUDA_TAG} bash tuned/pre_package_test.sh ${GPU_TUNED_VARIANT}"
