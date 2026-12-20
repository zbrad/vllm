#!/bin/bash
# tuned/triton_cache.sh record <variant> [recipe...] — the Triton kernel cache a TRITON_CACHE_ONLY wheel ships
# (vllm/ext/triton_gate.py, tuned/record_triton_cache.py). Only for a variant whose repo.env sets
# GPU_TUNED_TRITON_CACHE_ONLY="true". Stage order there:
#   build.sh -> pre_package_test.sh -> package.sh (no cache: recording only) -> triton_cache.sh record -> package.sh
#   (ships it) -> post_package_test.sh -> (review and commit the notes) -> release.sh -> publish.sh
#
#   CUDA_TAG=cu134 bash tuned/triton_cache.sh record gb10          # every recipe in tuned/triton_cache_recipes/
#
# record: installs the packaged wheel (package-info.txt must say triton_cache=none) into the build venv with --no-deps,
#   as post_package_test.sh does, serves each recipe with stock Triton into tuned/build/<cuda-tag>/triton_cache/recipes/, and
#   merges them into tuned/build/<cuda-tag>/triton_cache/cache/, which the next package.sh ships. Starts from an empty
#   triton_cache/ (an earlier recording is moved aside to triton_cache.<UTC time>).
# The shipped cache is verified by tuned/post_package_test.sh (was `triton_cache.sh verify` until 2026-12-20).
# Each server is stopped if MemAvailable drops below 16 GB. Recipes that load a ~70 GB model can trip a node's health
# watchdog while loading.
set -euo pipefail

USAGE="usage: tuned/triton_cache.sh record <variant> [recipe...]"
# Not ${1:?...}: the braces in USAGE would end that expansion early.
[[ $# -ge 2 ]] || { echo "${USAGE}" >&2; exit 2; }
MODE="$1"
# Before env.sh or anything else: verify moved to the post-package test.
[[ "${MODE}" != "verify" ]] || { echo "ERROR: triton_cache.sh verify is now part of tuned/post_package_test.sh: CUDA_TAG=${CUDA_TAG:-<toolkit>} bash tuned/post_package_test.sh $2" >&2; exit 2; }
[[ "${MODE}" == "record" ]] || { echo "${USAGE}" >&2; exit 2; }
GPU_TUNED_ARG_VARIANT="$2"
shift 2
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"

[[ "${GPU_TUNED_TRITON_CACHE_ONLY:-false}" == "true" ]] \
    || { echo "ERROR: ${GPU_TUNED_VARIANT} does not opt in to a shipped Triton cache (GPU_TUNED_TRITON_CACHE_ONLY in tuned/repo.env)." >&2; exit 1; }
INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
[[ -f "${INFO}" ]] || { echo "ERROR: ${INFO} not found; run tuned/package.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
info() { sed -n "s/^$1=//p" "${INFO}"; }
WHEEL="${GPU_TUNED_DIST_DIR}/$(info wheel)"
BUILT="${GPU_TUNED_WHEEL_DIR}/$(info wheel)"
PY="${GPU_TUNED_VENV_DIR}/bin/python"
[[ -x "${PY}" ]] || { echo "ERROR: ${PY} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
[[ "$(sha256sum "${WHEEL}" | awk '{print $1}')" == "$(info sha256)" ]] \
    || { echo "ERROR: ${WHEEL} does not match package-info.txt." >&2; exit 1; }
TOOL=("${PY}" -I "${REPO_ROOT}/tuned/record_triton_cache.py")

install_packaged() {
    "${PY}" -m pip install --quiet --no-deps --force-reinstall "${WHEEL}"
    local got
    got="$(cd / && "${PY}" -I -c 'import importlib.metadata as m; print(m.version("vllm"))')"
    [[ "${got}" == "$(info version)" ]] || { echo "ERROR: installed vllm is ${got}, not $(info version)." >&2; exit 1; }
}

case "${MODE}" in
record)
    [[ "$(info triton_cache)" == "none" ]] \
        || { echo "ERROR: package-info.txt says triton_cache=$(info triton_cache); record from a package made without a cache (move tuned/build/${CUDA_TAG}/triton_cache aside and run package.sh)." >&2; exit 1; }
    OUT="${GPU_TUNED_BUILD_ROOT}/triton_cache"
    if [[ -e "${OUT}" ]]; then
        aside="${OUT}.$(date -u +%Y%m%dT%H%M%SZ)"
        mv "${OUT}" "${aside}"
        echo "Moved the earlier recording to ${aside}"
    fi
    mkdir -p "${OUT}"
    RECIPES=("$@")
    if [[ ${#RECIPES[@]} -eq 0 ]]; then
        for f in "${REPO_ROOT}"/tuned/triton_cache_recipes/*.txt; do RECIPES+=("$(basename "${f}" .txt)"); done
    fi
    install_packaged
    echo "Recording ${#RECIPES[@]} recipes with $(info wheel) into ${OUT}"
    "${TOOL[@]}" record "${PY}" "${OUT}" "${RECIPES[@]}"
    "${TOOL[@]}" merge "${OUT}" "${BUILT}" "${PY}"
    echo "Next: CUDA_TAG=${CUDA_TAG} bash tuned/package.sh ${GPU_TUNED_VARIANT} (ships ${OUT}/cache)"
    ;;
*)
    echo "${USAGE}" >&2
    exit 2
    ;;
esac
