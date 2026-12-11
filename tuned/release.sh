#!/bin/bash
# tuned/release.sh <variant> — run the release gates for the wheel tuned/package.sh made. Stage order:
#   build.sh -> full_test.sh -> package.sh -> smoke_test.sh -> (review and commit tuned/releases/RELEASE_NOTES_<version>.md) -> this -> publish.sh
# It never builds, tests, packages or publishes (docs/ARCHITECTURE.md B3, I5). If every gate passes it writes the
# ready-marker (gpu_tuned_release_ready, RELEASE_READY_<variant>); tuned/publish.sh <variant> publishes exactly what
# the gates saw. The gates are the common ones in tuned-common (gpu_tuned_release_gates), all reported together.
#
#   CUDA_TAG=cu134 bash tuned/release.sh gb10
#
# The release is named by the wheel's date label (v<version>, the version ending +<variant>.cu<cuda>.<YYYYMMDD>[.<seq>]),
# read from package-info.txt and never recomputed here: the notes commit moves HEAD and its date.
set -uo pipefail

REPODIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/release.sh <variant>}"

# shellcheck source=env.sh
source "${REPODIR}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1
cd "${REPODIR}" || exit 1

INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
TEST_LOG="${GPU_TUNED_RELEASES_DIR}/TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
SMOKE_LOG="${GPU_TUNED_RELEASES_DIR}/SMOKE_RESULTS_${GPU_TUNED_VARIANT}.log"
MARKER="${GPU_TUNED_RELEASES_DIR}/RELEASE_READY_${GPU_TUNED_VARIANT}"
gpu_tuned_release_marker_clear "${MARKER}"

if [[ ! -f "${INFO}" ]]; then
    echo "ERROR: ${INFO} not found -- run 'CUDA_TAG=${CUDA_TAG} bash tuned/package.sh ${GPU_TUNED_VARIANT}' at the commit being released first." >&2
    exit 1
fi
info() { sed -n "s/^$1=//p" "${INFO}"; }
RELEASE_TAG="$(info release_tag)"; WHEEL_NAME="$(info wheel)"; WHEEL="${GPU_TUNED_DIST_DIR}/${WHEEL_NAME}"
PACKAGED_COMMIT="$(info commit)"; BASE_VERSION="$(info upstream_version)"
# The compared build artifact is the unstamped wheel in wheel/, not the packaged copy in dist/: packaging writes
# dist/ on every run, so its mtime would move past the test log.
BUILT_WHEEL="${GPU_TUNED_WHEEL_DIR}/${WHEEL_NAME}"
RELEASE_NOTES_FILE="tuned/releases/RELEASE_NOTES_${RELEASE_TAG#v}.md"
RELEASE_TITLE="vLLM ${BASE_VERSION} — ${GPU_TUNED_VARIANT} ${CUDA_TAG} (${RELEASE_TAG#v}) — ${GPU_TUNED_HW_LABEL} wheel"

echo "Release ${RELEASE_TAG} (vLLM ${BASE_VERSION}, packaged at ${PACKAGED_COMMIT}):"

gpu_tuned_release_gates tag="${RELEASE_TAG}" variant="${GPU_TUNED_VARIANT}" cuda="${CUDA_TAG}" info="${INFO}" \
    built="${BUILT_WHEEL}" test_log="${TEST_LOG}" \
    test_pass='^=== Full test suite summary: acceptance \+ tuned tests passed ===$' \
    tarball="${WHEEL}" smoke_log="${SMOKE_LOG}" notes="${RELEASE_NOTES_FILE}" packaged="${PACKAGED_COMMIT}" \
    || { echo "" >&2; echo "ERROR: a release gate failed; nothing was published (and no ready-marker was written)." >&2; exit 1; }

# A variant that opts in to a shipped Triton cache (GPU_TUNED_TRITON_CACHE_ONLY) releases only a package that ships one
# (package.sh writes triton_cache=none into a package made for recording) and that tuned/triton_cache.sh verify passed:
# every recipe served gated with the wheel's own defaults, and the acceptance test run against it gated, for this
# exact wheel.
TRITON_VERIFY_LOG="${GPU_TUNED_RELEASES_DIR}/TRITON_VERIFY_RESULTS_${GPU_TUNED_VARIANT}.log"
TRITON_ASSETS=()
if [[ "${GPU_TUNED_TRITON_CACHE_ONLY:-false}" == "true" ]]; then
    [[ "$(info triton_cache)" == "shipped" ]] \
        || { echo "ERROR: the package does not ship a Triton cache (triton_cache=$(info triton_cache)); run tuned/triton_cache.sh record ${GPU_TUNED_VARIANT}, then package.sh." >&2; exit 1; }
    [[ -f "${TRITON_VERIFY_LOG}" ]] \
        || { echo "ERROR: ${TRITON_VERIFY_LOG} not found; run CUDA_TAG=${CUDA_TAG} bash tuned/triton_cache.sh verify ${GPU_TUNED_VARIANT}." >&2; exit 1; }
    grep -q '^=== Triton cache verify summary: passed ===$' "${TRITON_VERIFY_LOG}" \
        || { echo "ERROR: ${TRITON_VERIFY_LOG} does not show a passing run." >&2; exit 1; }
    grep -q '^=== Acceptance with the shipped cache: passed ===$' "${TRITON_VERIFY_LOG}" \
        || { echo "ERROR: ${TRITON_VERIFY_LOG} has no passing acceptance run with the shipped cache; verify again." >&2; exit 1; }
    grep -q "^wheel:   ${WHEEL_NAME} sha256 $(info sha256)\$" "${TRITON_VERIFY_LOG}" \
        || { echo "ERROR: ${TRITON_VERIFY_LOG} verified another wheel than ${WHEEL_NAME} ($(info sha256))." >&2; exit 1; }
    [[ "${TRITON_VERIFY_LOG}" -nt "${WHEEL}" ]] \
        || { echo "ERROR: ${WHEEL_NAME} is newer than ${TRITON_VERIFY_LOG}; verify again." >&2; exit 1; }
    echo "  ok: Triton cache shipped and verified (recipes and acceptance with the gate on)"
    TRITON_ASSETS=("${TRITON_VERIFY_LOG}#Triton cache verify results (${GPU_TUNED_VARIANT})")
fi

echo ""
# Every build here is of upstream main (a PEP 440 .devN version), never of an upstream v0.X.Y tag: the dev channel only
# (user, 2026-11-16: "dev-only for vllm, publish as pre-releases"). The marker records it, so publish.sh publishes a
# GitHub pre-release, which is never marked Latest.
GPU_TUNED_PRERELEASE=1 gpu_tuned_release_ready "${MARKER}" "zbrad/vllm" "${RELEASE_TAG}" "${RELEASE_TITLE}" \
    "${RELEASE_NOTES_FILE}" \
    "${WHEEL}#${WHEEL_NAME}" \
    "${WHEEL}.sha256#${WHEEL_NAME}.sha256" \
    "${TEST_LOG}#Test results (${GPU_TUNED_VARIANT})" \
    "${SMOKE_LOG}#Package smoke test results (${GPU_TUNED_VARIANT})" \
    "${TRITON_ASSETS[@]}" || exit 1

echo "Done."
