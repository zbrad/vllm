#!/bin/bash
# tuned/triton_cache.sh {record|verify} <variant> [recipe...] — the Triton kernel cache a TRITON_CACHE_ONLY wheel ships
# (vllm/ext/triton_gate.py, tuned/record_triton_cache.py). Only for a variant whose repo.env sets
# GPU_TUNED_TRITON_CACHE_ONLY="true". Stage order there:
#   build.sh -> full_test.sh -> package.sh (no cache: recording only) -> triton_cache.sh record -> package.sh (ships it)
#   -> smoke_test.sh -> triton_cache.sh verify -> (review and commit the notes) -> release.sh -> publish.sh
#
#   CUDA_TAG=cu134 bash tuned/triton_cache.sh record gb10          # every recipe in tuned/triton_cache_recipes/
#   CUDA_TAG=cu134 bash tuned/triton_cache.sh verify gb10
#
# record: installs the packaged wheel (package-info.txt must say triton_cache=none) into the build venv with --no-deps,
#   as smoke_test.sh does, serves each recipe with stock Triton into tuned/build/<cuda-tag>/triton_cache/recipes/, and
#   merges them into tuned/build/<cuda-tag>/triton_cache/cache/, which the next package.sh ships. Starts from an empty
#   triton_cache/ (an earlier recording is moved aside to triton_cache.<UTC time>).
# verify: installs the packaged wheel (triton_cache=shipped) the same way and serves every recipe it shipped with the
#   wheel's own defaults, gated, sending other requests than the recording. Writes
#   tuned/releases/TRITON_VERIFY_RESULTS_<variant>.log; release.sh requires a passing one for this wheel.
# Each server is stopped if MemAvailable drops below 16 GB. Recipes that load a ~70 GB model can trip a node's health
# watchdog while loading.
set -euo pipefail

MODE="${1:?usage: tuned/triton_cache.sh {record|verify} <variant> [recipe...]}"
GPU_TUNED_ARG_VARIANT="${2:?usage: tuned/triton_cache.sh {record|verify} <variant> [recipe...]}"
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
verify)
    [[ "$(info triton_cache)" == "shipped" ]] \
        || { echo "ERROR: package-info.txt says triton_cache=$(info triton_cache); verify a package that ships the cache." >&2; exit 1; }
    install_packaged
    mkdir -p "${GPU_TUNED_RELEASES_DIR}"
    LOG="${GPU_TUNED_RELEASES_DIR}/TRITON_VERIFY_RESULTS_${GPU_TUNED_VARIANT}.log"
    rm -f "${LOG}"
    mapfile -t RECIPES < <(cd / && "${PY}" -I -c '
import json, pathlib, vllm
manifest = pathlib.Path(vllm.__file__).parent / "tuned_triton_cache" / "manifest.json"
print("\n".join(r["recipe"] for r in json.loads(manifest.read_text())["recipes"]))')
    VERIFY_DIR="${GPU_TUNED_BUILD_ROOT}/triton_verify"
    rm -f "${VERIFY_DIR}"/results*
    mkdir -p "${VERIFY_DIR}"
    RESULTS="${VERIFY_DIR}/results.txt"
    rc=0
    "${TOOL[@]}" verify "${PY}" "${RESULTS}" "${RECIPES[@]}" || rc=$?
    {
        echo "vllm tuned Triton cache verify -- variant=${GPU_TUNED_VARIANT} (${CUDA_TAG})"
        echo "wheel:   $(info wheel) sha256 $(info sha256)"
        echo "packaged commit: $(info commit)"
        echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
        cat "${RESULTS}"
        if [[ ${rc} -eq 0 ]]; then
            echo "=== Triton cache verify summary: passed ==="
        else
            echo "=== Triton cache verify summary: FAILED ==="
        fi
    } | tee "${LOG}"
    echo "Server logs: ${VERIFY_DIR}/results.<recipe>.server.log"
    exit "${rc}"
    ;;
*)
    echo "usage: tuned/triton_cache.sh {record|verify} <variant> [recipe...]" >&2
    exit 2
    ;;
esac
