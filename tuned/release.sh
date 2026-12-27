#!/bin/bash
# tuned/release.sh <variant> — run the release gates for the wheel tuned/package.sh made. Stage order:
#   build.sh -> pre_package_test.sh -> package.sh -> post_package_test.sh -> model_suite_test.sh -> (review and commit tuned/releases/RELEASE_NOTES_<version>.md) -> this -> publish.sh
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
TEST_LOG="${GPU_TUNED_RELEASES_DIR}/PRE_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
POST_LOG="${GPU_TUNED_RELEASES_DIR}/POST_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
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
    test_pass='^=== Pre-package test summary: passed ===$' test_script=pre_package_test.sh \
    tarball="${WHEEL}" smoke_log="${POST_LOG}" smoke_script=post_package_test.sh \
    smoke_pass='=== Post-package test summary: passed ===' notes="${RELEASE_NOTES_FILE}" packaged="${PACKAGED_COMMIT}" \
    || { echo "" >&2; echo "ERROR: a release gate failed; nothing was published (and no ready-marker was written)." >&2; exit 1; }

# A variant that ships its kernels (GPU_TUNED_TRITON_CACHE_ONLY) releases only a package that ships them (package.sh
# writes triton_cache=none into a package made for recording), and only once post_package_test.sh ran its gated parts
# for this exact wheel: every shipped recipe and the acceptance stand-ins, with the wheel's own defaults.
if [[ "${GPU_TUNED_TRITON_CACHE_ONLY:-false}" == "true" ]]; then
    [[ "$(info triton_cache)" == "shipped" ]] \
        || { echo "ERROR: the package does not ship its kernels (triton_cache=$(info triton_cache)); run tuned/triton_cache.sh record ${GPU_TUNED_VARIANT}, then package.sh and post_package_test.sh." >&2; exit 1; }
    grep -q '^parts run: package checks, acceptance gated, recipes gated$' "${POST_LOG}" \
        || { echo "ERROR: ${POST_LOG} does not show the gated acceptance and recipe parts; run CUDA_TAG=${CUDA_TAG} bash tuned/post_package_test.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
    grep -q "^wheel:   ${WHEEL_NAME} sha256 $(info sha256)\$" "${POST_LOG}" \
        || { echo "ERROR: ${POST_LOG} tested another wheel than ${WHEEL_NAME} ($(info sha256))." >&2; exit 1; }
    echo "  ok: kernels shipped; recipes and acceptance passed with the gate on"
fi

# The models suite (tuned/model_suite_test.sh): at tier large, every case in tuned/model_suite/, on this wheel, passed,
# newer than the wheel.
MODEL_SUITE_LOG="${GPU_TUNED_RELEASES_DIR}/MODEL_SUITE_RESULTS_${GPU_TUNED_VARIANT}.log"
N_CASES="$(find "${REPODIR}/tuned/model_suite" -maxdepth 1 -name '*.toml' | wc -l)"
[[ -f "${MODEL_SUITE_LOG}" ]] \
    || { echo "ERROR: no ${MODEL_SUITE_LOG}; run CUDA_TAG=${CUDA_TAG} bash tuned/model_suite_test.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
grep -qxF "wheel: ${WHEEL_NAME}" "${MODEL_SUITE_LOG}" && grep -qxF "sha256: $(info sha256)" "${MODEL_SUITE_LOG}" \
    || { echo "ERROR: ${MODEL_SUITE_LOG} tested another wheel than ${WHEEL_NAME} ($(info sha256))." >&2; exit 1; }
grep -qxF "tier: large" "${MODEL_SUITE_LOG}" && grep -q "^cases: ${N_CASES} (" "${MODEL_SUITE_LOG}" \
    || { echo "ERROR: ${MODEL_SUITE_LOG} did not run all ${N_CASES} cases (tier large)." >&2; exit 1; }
grep -q '^=== Model suite summary: passed' "${MODEL_SUITE_LOG}" \
    || { echo "ERROR: the models suite did not pass: $(grep '^=== Model suite summary' "${MODEL_SUITE_LOG}" || echo 'no summary line')." >&2; exit 1; }
[[ "${MODEL_SUITE_LOG}" -nt "${WHEEL}" ]] \
    || { echo "ERROR: ${MODEL_SUITE_LOG} is older than ${WHEEL}; run tuned/model_suite_test.sh again." >&2; exit 1; }
echo "  ok: models suite passed: all ${N_CASES} cases, this wheel, newer than it"

echo ""
# The channel is the package's (package-info.txt channel=, from GPU_TUNED_UPSTREAM_RELEASE when it was packaged): dev
# (upstream main) and rc (an upstream release candidate) publish as GitHub pre-releases, never marked Latest; release
# (an upstream vX.Y.Z tag) as a full release (user, 2026-12-26; replaces 2026-11-16 "dev-only for vllm, publish as
# pre-releases"). The marker records it, and publish.sh follows the marker.
CHANNEL="$(info channel)"
case "${CHANNEL}" in
    dev|rc) PRERELEASE=1 ;;
    release) PRERELEASE= ;;
    *) echo "ERROR: ${INFO} has no channel= (dev, rc or release): packaged before channels were recorded; run tuned/package.sh again." >&2; exit 1 ;;
esac
echo "  channel: ${CHANNEL} ($([[ -n "${PRERELEASE}" ]] && echo "pre-release" || echo "full release"))"
GPU_TUNED_PRERELEASE="${PRERELEASE}" gpu_tuned_release_ready "${MARKER}" "zbrad/vllm" "${RELEASE_TAG}" "${RELEASE_TITLE}" \
    "${RELEASE_NOTES_FILE}" \
    "${WHEEL}#${WHEEL_NAME}" \
    "${WHEEL}.sha256#${WHEEL_NAME}.sha256" \
    "${TEST_LOG}#Pre-package test results (${GPU_TUNED_VARIANT})" \
    "${POST_LOG}#Post-package test results (${GPU_TUNED_VARIANT})" \
    "${MODEL_SUITE_LOG}#Models suite results (${GPU_TUNED_VARIANT})" || exit 1

echo "Done."
