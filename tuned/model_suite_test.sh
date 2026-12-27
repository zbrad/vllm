#!/bin/bash
# tuned/model_suite_test.sh <variant> [small|medium|large] — serve the models in tuned/model_suite/ with the PACKAGED
# wheel and check their answers (tuned-common's models suite, tuned/common-py/tuned_common/model_suite.py).
# Stage order: build -> pre_package_test -> package -> post_package_test -> (this) -> release.
#
#   CUDA_TAG=cu134 bash tuned/model_suite_test.sh gb10          # every case (large and smaller): what release.sh needs
#   CUDA_TAG=cu134 bash tuned/model_suite_test.sh gb10 small    # a quick check: the small cases only
#
# The wheel tuned/package.sh made (package-info.txt) is checked against its sha256 and installed into the toolkit's
# build venv with --no-deps, as post_package_test.sh does; each case is then served by that venv's python
# (`python -I -m vllm.entrypoints.cli.main serve`, from /) under MemGuard at the variant's GPU_TUNED_MEM_FLOOR_GIB,
# one at a time, smallest first. TRITON_*, DG_* and TILELANG_* variables are dropped, as the Triton-cache recorder
# does, so the wheel's own defaults hold: a variant that ships its kernels (gb10) runs only those. A case serves with
# its recipe's arguments (tuned/triton_cache_recipes/), which is what the shipped kernels were recorded for.
#
# Writes tuned/build/<cuda-tag>/releases/MODEL_SUITE_RESULTS_<variant>.log (server logs in model_suite_logs/ beside it).
# tuned/release.sh requires a passing log of every case, for this wheel, newer than it.
set -uo pipefail
REPODIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/model_suite_test.sh <variant> [small|medium|large]}"
TIER="${2:-large}"
# shellcheck source=env.sh
source "${REPODIR}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1

INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
[[ -f "${INFO}" ]] || { echo "ERROR: ${INFO} not found. Run CUDA_TAG=${CUDA_TAG} bash tuned/package.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
info() { sed -n "s/^$1=//p" "${INFO}"; }
WHEEL="${GPU_TUNED_DIST_DIR}/$(info wheel)"
WANT_SHA="$(info sha256)"
[[ -f "${WHEEL}" ]] || { echo "ERROR: ${WHEEL} not found." >&2; exit 1; }
[[ "$(sha256sum "${WHEEL}" | awk '{print $1}')" == "${WANT_SHA}" ]] \
    || { echo "ERROR: ${WHEEL} does not match package-info.txt's sha256." >&2; exit 1; }
PY="${GPU_TUNED_VENV_DIR}/bin/python"
[[ -x "${PY}" ]] || { echo "ERROR: ${PY} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
"${PY}" -m pip install --quiet --no-deps --force-reinstall "${WHEEL}" \
    || { echo "ERROR: pip could not install ${WHEEL} into ${GPU_TUNED_VENV_DIR}." >&2; exit 1; }

while IFS= read -r name; do unset "${name}"; done < <(compgen -e | grep -E '^(TRITON_|DG_|TILELANG_)')

mkdir -p "${GPU_TUNED_RELEASES_DIR}"
RESULTS="${GPU_TUNED_RELEASES_DIR}/MODEL_SUITE_RESULTS_${GPU_TUNED_VARIANT}.log"
python3 -I "${REPODIR}/tuned/common-py/tuned_common/model_suite.py" \
    --backend vllm --server "${PY}" --variant "${GPU_TUNED_VARIANT}" \
    --data-dir "${REPODIR}/tuned/common-data" \
    --cases "${REPODIR}/tuned/model_suite" --tier "${TIER}" \
    --results "${RESULTS}" --log-dir "${GPU_TUNED_RELEASES_DIR}/model_suite_logs" \
    --header "release: $(info release_tag)" --header "wheel: $(basename "${WHEEL}")" \
    --header "sha256: ${WANT_SHA}" --header "tier: ${TIER}"
STATUS=$?
echo "Results written to ${RESULTS}"
exit "${STATUS}"
