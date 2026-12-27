#!/bin/bash
# tuned/package.sh <variant> — package the wheel tuned/build.sh made and tuned/pre_package_test.sh tested: stamp a
# STAGED copy of it with the JSON build info (docs/ARCHITECTURE.md H7), repack, write the sha256 sidecar,
# package-info.txt and, unless reviewed notes exist, a DRAFT release-notes file. It never builds, tests,
# tags or publishes (B3). Stage order:
#   build.sh -> pre_package_test.sh -> package.sh -> post_package_test.sh -> (review and commit the notes) -> release.sh -> publish.sh
#
#   CUDA_TAG=cu134 bash tuned/package.sh gb10
#
# Input:  tuned/build/<cuda-tag>/wheel/vllm-*.whl (unstamped; never modified here, H3), release-label and
#         build-commit from build.sh, and the passing test log from pre_package_test.sh.
# Output: tuned/build/<cuda-tag>/dist/{vllm-*.whl, vllm-*.whl.sha256, package-info.txt} and
#         tuned/releases/RELEASE_NOTES_<version>.md (DRAFT) unless reviewed notes exist. package-info.txt is
#         written last (H2): its presence means every check above it passed.
#
# Stamped (H7): vllm/_C_stable_libtorch.abi3.so and vllm/_moe_C_stable_libtorch.abi3.so, the two extensions this
# repo's CMake builds with device code (checked with cuobjdump). Other shared objects are not stamped.
set -euo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/package.sh <variant>}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

# shellcheck source=env.sh
source "${REPO_ROOT}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}"

[[ -d "${GPU_TUNED_VENV_DIR}" ]] || { echo "ERROR: ${GPU_TUNED_VENV_DIR} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
gpu_tuned_verify_venv "${GPU_TUNED_VENV_DIR}" "${REPO_ROOT}"
# The wheel was built in this venv: its setuptools must meet the common minimum (H10, tuned-common).
gpu_tuned_check_venv_setuptools "${GPU_TUNED_VENV_DIR}" || exit 1
# shellcheck source=/dev/null
source "${GPU_TUNED_VENV_DIR}/bin/activate"

BUILT="$(ls "${GPU_TUNED_WHEEL_DIR}"/vllm-*.whl 2>/dev/null | head -1)"
[[ -n "${BUILT}" ]] || { echo "ERROR: no wheel in ${GPU_TUNED_WHEEL_DIR}. Run CUDA_TAG=${CUDA_TAG} bash tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
LABEL="$(cat "${GPU_TUNED_BUILD_ROOT}/release-label" 2>/dev/null || true)"
BUILD_COMMIT="$(cat "${GPU_TUNED_BUILD_ROOT}/build-commit" 2>/dev/null || true)"
[[ -n "${LABEL}" && -n "${BUILD_COMMIT}" ]] || { echo "ERROR: release-label or build-commit missing in ${GPU_TUNED_BUILD_ROOT}: the last build did not finish." >&2; exit 1; }
[[ "${BUILD_COMMIT}" != *-dirty ]] || { echo "ERROR: the build was made from a dirty tree (${BUILD_COMMIT}); commit and rebuild." >&2; exit 1; }

# The label is the one build.sh allocated and baked in; it is never recomputed here (E4).
BUILT_NAME="$(basename "${BUILT}")"
VERSION="$(gpu_tuned_wheel_version "${BUILT}" vllm)"
[[ "${VERSION}" == *"+${GPU_TUNED_VARIANT}.cu${CUDA_VERSION_COMPACT}.${LABEL}" ]] || {
    echo "ERROR: ${BUILT_NAME} is version ${VERSION}, not carrying +${GPU_TUNED_VARIANT}.cu${CUDA_VERSION_COMPACT}.${LABEL} from release-label." >&2
    exit 1
}
gpu_tuned_check_wheel_label "${BUILT}"
BASE_VERSION="${VERSION%%+*}"
RELEASE_TAG="v${VERSION}"
gpu_tuned_check_release_tag "${RELEASE_TAG}"

# H6: refuse a build from other source than HEAD; HEAD may differ from the build only in tuned/.
git cat-file -e "${BUILD_COMMIT}^{commit}" 2>/dev/null || { echo "ERROR: build commit ${BUILD_COMMIT} is not in this checkout." >&2; exit 1; }
STALE_SRC="$(git diff --name-only "${BUILD_COMMIT}" HEAD -- . ':!tuned' | head -5)"
if [[ -n "${STALE_SRC}" ]]; then
    echo "ERROR: the wheel is from ${BUILD_COMMIT}, but source outside tuned/ changed since:" >&2
    echo "${STALE_SRC}" | sed 's/^/    /' >&2
    echo "  Rebuild and re-test before packaging." >&2
    exit 1
fi
TEST_LOG="${GPU_TUNED_RELEASES_DIR}/PRE_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
[[ -f "${TEST_LOG}" ]] || { echo "ERROR: ${TEST_LOG} not found; run CUDA_TAG=${CUDA_TAG} bash tuned/pre_package_test.sh ${GPU_TUNED_VARIANT} before packaging." >&2; exit 1; }
grep -q "^=== Pre-package test summary: passed ===\$" "${TEST_LOG}" \
    || { echo "ERROR: ${TEST_LOG} does not show a passing pre-package test." >&2; exit 1; }
[[ "${BUILT}" -nt "${TEST_LOG}" ]] && { echo "ERROR: ${BUILT_NAME} is newer than the test log; re-run tuned/pre_package_test.sh ${GPU_TUNED_VARIANT}." >&2; exit 1; }
TESTED_COMMIT="$(sed -n 's/^commit: *//p' "${TEST_LOG}" | head -1)"
TESTED_SHA="$(sed -n 's/^wheel:.*sha256 //p' "${TEST_LOG}" | head -1)"
[[ "${TESTED_SHA}" == "$(sha256sum "${BUILT}" | awk '{print $1}')" ]] || { echo "ERROR: the test log tested a different wheel (sha256 ${TESTED_SHA:-none}) than ${BUILT_NAME}." >&2; exit 1; }

echo "=========================================="
echo "Packaging vllm wheel (${GPU_TUNED_HW_LABEL})"
echo "=========================================="
echo "Version:      ${VERSION}"
echo "Release tag: ${RELEASE_TAG}"
echo "Built at:     ${BUILD_COMMIT}; tested at ${TESTED_COMMIT}; packaging at $(git rev-parse HEAD)"
echo ""

mkdir -p "${GPU_TUNED_DIST_DIR}"
# package-info.txt is removed first and written last: its presence means every check below passed.
rm -f "${GPU_TUNED_DIST_DIR}/package-info.txt" "${GPU_TUNED_DIST_DIR}"/vllm-*.whl "${GPU_TUNED_DIST_DIR}"/vllm-*.whl.sha256

command -v readelf >/dev/null && command -v objcopy >/dev/null && command -v cuobjdump >/dev/null \
    || { echo "ERROR: readelf, objcopy and cuobjdump are needed for the packaging checks (H4)." >&2; exit 1; }

echo "Stamping build info into a staged copy of the wheel"
UNPACK_DIR="$(mktemp -d)"
trap 'rm -rf "${UNPACK_DIR}"' EXIT
python3 -m wheel unpack "${BUILT}" --dest "${UNPACK_DIR}"
UNPACKED="$(find "${UNPACK_DIR}" -maxdepth 1 -mindepth 1 -type d)"
[[ -d "${UNPACKED}" ]] || { echo "ERROR: ${BUILT_NAME} did not unpack to one directory." >&2; exit 1; }

# No stock torch shared-library name in the wheel: vllm ships none, so a stock name would be a leak from elsewhere.
STOCK_RE='^lib(c10|c10_cuda|torch|torch_cpu|torch_cuda|torch_cuda_linalg|torch_python|torch_global_deps|caffe2_nvrtc|shm)\.so(\.[0-9]+)*$'
leaks="$(find "${UNPACKED}" -type f -name '*.so*' -exec basename {} \; | grep -E "${STOCK_RE}" || true)"
[[ -z "${leaks}" ]] || { echo "ERROR: the wheel ships shared objects under stock torch names: ${leaks}" >&2; exit 1; }

# Dependency audit of the wheel's resolved runtime deps (H9, tuned-common): a vulnerable version with a fix fails.
gpu_tuned_audit_deps "${BUILT}" "${GPU_TUNED_BUILD_ROOT}/dependency-audit.log" || { echo "ERROR: dependency audit failed (see above and ${GPU_TUNED_BUILD_ROOT}/dependency-audit.log)." >&2; exit 1; }

STAMP_LIBS=("${UNPACKED}/vllm/_C_stable_libtorch.abi3.so" "${UNPACKED}/vllm/_moe_C_stable_libtorch.abi3.so")
# vllm_flash_attn comes from the prebuilt zbrad/flash-attention-vllm wheel, not from this build, so it is checked here but
# not stamped. It gets the same arch and no-PTX checks as our own extensions; if it passes, the wheel asserts it below.
FA2_LIB="${UNPACKED}/vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so"
FA2_CHECKED=0
CHECK_LIBS=("${STAMP_LIBS[@]}")
if [[ -f "${FA2_LIB}" ]]; then
    CHECK_LIBS+=("${FA2_LIB}")
    FA2_CHECKED=1
else
    echo "NOTE: ${FA2_LIB#"${UNPACK_DIR}"/} is not in the wheel; FLASH_ATTN_FA2_NATIVE_ONLY stays False." >&2
fi
# Pre-built CuTe DSL kernels: the units listed in tuned/cutedsl_units/ (skinny GEMM units, SkinnyGemmPrebuiltExt, and
# VllmCuTeDSLJitKernel units, CutedslJitPrebuiltExt) are compiled once here, on this GPU, by the unpacked wheel's own code
# (PYTHONPATH, -P, cwd /: not the checkout), and shipped, so a start loads them instead of compiling. cuobjdump cannot
# read these files, so the export tool checks each holds SASS for the variant's arch and no PTX. gb10 only: the lists
# are recorded on gb10 (the skinny GEMM has plans for sm_121 only, cute_dsl/skinny_gemm_plans.py).
CUTEDSL_PREBUILT=0
if [[ "${GPU_TUNED_VARIANT}" == "gb10" ]]; then
    PREBUILT_DIRS=("${UNPACKED}/vllm/ext/model_executor/kernels/linear/skinny_gemm_prebuilt"
                   "${UNPACKED}/vllm/ext/model_executor/warmup/cutedsl_jit_prebuilt")
    UNIT_LISTS=("${REPO_ROOT}"/tuned/cutedsl_units/*.txt)
    [[ -f "${UNIT_LISTS[0]}" ]] || { echo "ERROR: no unit lists in tuned/cutedsl_units/." >&2; exit 1; }
    for d in "${PREBUILT_DIRS[@]}"; do
        [[ ! -e "${d}" ]] || { echo "ERROR: ${d#"${UNPACK_DIR}"/} is already in ${BUILT_NAME}." >&2; exit 1; }
    done
    (cd / && PYTHONPATH="${UNPACKED}" python -P "${REPO_ROOT}/tuned/export_cutedsl_kernels.py" \
        "${GPU_TUNED_CUDA_ARCH}" "${UNPACKED}" "${UNIT_LISTS[@]}") \
        || { echo "ERROR: exporting the pre-built CuTe DSL kernels failed." >&2; exit 1; }
    CUTEDSL_PREBUILT=1
    echo "OK: $(find "${PREBUILT_DIRS[@]}" -name '*.so' 2>/dev/null | wc -l) pre-built CuTe DSL kernels shipped (sm_${GPU_TUNED_CUDA_ARCH} SASS, no PTX)"
fi
# Pre-built Triton kernels (TunedFlags.TRITON_CACHE_ONLY), where repo.env opts in (GPU_TUNED_TRITON_CACHE_ONLY): the cache
# tuned/triton_cache.sh record made by serving each recipe of tuned/triton_cache_recipes/ with this build's first package,
# shipped as vllm/tuned_triton_cache/. A package made without one is for recording only: package-info.txt says
# triton_cache=none and release.sh refuses it. The recording must be of this exact build (the manifest names the
# unstamped wheel's sha256) and of the pinned triton, which keys every kernel.
TRITON_CACHE_SHIPPED=0
TRITON_CACHE_STATE="not opted in"
if [[ "${GPU_TUNED_TRITON_CACHE_ONLY:-false}" == "true" ]]; then
    TRITON_CACHE_SRC="${GPU_TUNED_BUILD_ROOT}/triton_cache/cache"
    manifest() { python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "${TRITON_CACHE_SRC}/manifest.json" "$1"; }
    # A recording of another build (an earlier one left in place) counts as none: package for recording again.
    if [[ -d "${TRITON_CACHE_SRC}" && -f "${TRITON_CACHE_SRC}/manifest.json" ]] \
        && [[ "$(manifest built_wheel_sha256)" != "$(sha256sum "${BUILT}" | awk '{print $1}')" ]]; then
        echo "NOTE: ${TRITON_CACHE_SRC} was recorded from another build than ${BUILT_NAME}; not shipped." >&2
        TRITON_CACHE_SRC_STALE=1
    else
        TRITON_CACHE_SRC_STALE=0
    fi
    if [[ ! -d "${TRITON_CACHE_SRC}" || "${TRITON_CACHE_SRC_STALE}" -eq 1 ]]; then
        TRITON_CACHE_STATE="none"
        echo "NOTE: no Triton cache recorded from this build: packaging for recording only (not releasable)." >&2
        echo "      Next: CUDA_TAG=${CUDA_TAG} bash tuned/triton_cache.sh record ${GPU_TUNED_VARIANT}, then package again." >&2
    else
        python3 "${REPO_ROOT}/tuned/record_triton_cache.py" check "${TRITON_CACHE_SRC}" \
            || { echo "ERROR: the recorded Triton cache ${TRITON_CACHE_SRC} failed its check." >&2; exit 1; }
        [[ "$(manifest built_wheel_sha256)" == "$(sha256sum "${BUILT}" | awk '{print $1}')" ]] \
            || { echo "ERROR: ${TRITON_CACHE_SRC} was recorded from another build than ${BUILT_NAME}; record it again." >&2; exit 1; }
        TRITON_PIN="$(sed -nE 's/^triton==([^ #]+).*/\1/p' "requirements/${GPU_TUNED_VARIANT}.txt")"
        [[ -n "${TRITON_PIN}" && "$(manifest triton)" == "${TRITON_PIN}" ]] \
            || { echo "ERROR: the Triton cache was recorded with triton $(manifest triton), not the pinned ${TRITON_PIN:-<no pin in requirements/${GPU_TUNED_VARIANT}.txt>}." >&2; exit 1; }
        TILELANG_PIN="$(sed -nE 's/^tilelang==([^ #]+).*/\1/p' "requirements/${GPU_TUNED_VARIANT}.txt")"
        TILELANG_RECORDED="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["tilelang"]["version"])' "${TRITON_CACHE_SRC}/manifest.json")"
        TILELANG_KERNELS="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["tilelang"]["kernels"])' "${TRITON_CACHE_SRC}/manifest.json")"
        # Shipped TileLang kernels are keyed by the tilelang version, so they need its pin; none recorded needs none.
        [[ "${TILELANG_KERNELS}" == "0" || ( -n "${TILELANG_PIN}" && "${TILELANG_RECORDED}" == "${TILELANG_PIN}" ) ]] \
            || { echo "ERROR: ${TILELANG_KERNELS} TileLang kernels were recorded with tilelang ${TILELANG_RECORDED}, but requirements/${GPU_TUNED_VARIANT}.txt pins ${TILELANG_PIN:-no tilelang (a tilelang==X.Y.Z line is required to ship them)}." >&2; exit 1; }
        TRITON_CACHE_DEST="${UNPACKED}/vllm/tuned_triton_cache"
        [[ ! -e "${TRITON_CACHE_DEST}" ]] || { echo "ERROR: vllm/tuned_triton_cache is already in ${BUILT_NAME}." >&2; exit 1; }
        cp -r "${TRITON_CACHE_SRC}" "${TRITON_CACHE_DEST}"
        echo "OK: DeepGEMM and TileLang kernels shipped with it: $(python3 -c 'import json, sys; m = json.load(open(sys.argv[1])); print(m["deepgemm"]["kernels"], "DeepGEMM,", m["tilelang"]["kernels"], "TileLang, tilelang", m["tilelang"]["version"])' "${TRITON_CACHE_SRC}/manifest.json")"
        TRITON_CACHE_SHIPPED=1
        TRITON_CACHE_STATE="shipped"
        echo "OK: Triton cache shipped: $(find "${TRITON_CACHE_DEST}" -name '*.cubin' | wc -l) kernels, $(du -sh "${TRITON_CACHE_DEST}" | awk '{print $1}'), triton ${TRITON_PIN}, recipes: $(python3 -c 'import json, sys; print(" ".join(r["recipe"] for r in json.load(open(sys.argv[1]))["recipes"]))' "${TRITON_CACHE_SRC}/manifest.json")"
    fi
fi
for so in "${CHECK_LIBS[@]}"; do
    [[ -f "${so}" ]] || { echo "ERROR: ${so#"${UNPACK_DIR}"/} not found inside ${BUILT_NAME}." >&2; exit 1; }
    gpu_tuned_so_has_device_code "${so}" || { echo "ERROR: ${so#"${UNPACK_DIR}"/} has no device code: the stamp would not describe a GPU build." >&2; exit 1; }
    gpu_tuned_verify_arch "${so}" "${GPU_TUNED_TORCH_ARCH}" || exit 1
    # Pre-compiled only: PTX would be JIT-compiled by the driver at first use. A cuobjdump that cannot run or read the file
    # is a failure, not "no PTX" (H4): it exits 0 for a built extension with no PTX and non-zero otherwise.
    PTX_OUT="$(cuobjdump --list-ptx "${so}" 2>&1)" \
        || { echo "ERROR: cuobjdump --list-ptx failed on ${so#"${UNPACK_DIR}"/}; the PTX check cannot run: ${PTX_OUT}" >&2; exit 1; }
    PTX_FOUND="$(printf '%s\n' "${PTX_OUT}" | grep -oE 'sm_[0-9]+[a-z]?' | sort -u | tr '\n' ' ' || true)"
    if [[ -n "${PTX_FOUND// /}" ]]; then
        echo "ERROR: ${so#"${UNPACK_DIR}"/} embeds PTX (${PTX_FOUND}): the driver would JIT-compile it at runtime." >&2
        exit 1
    fi
done
for so in "${STAMP_LIBS[@]}"; do
    # fork.commit is the commit the wheel was built from, not HEAD at packaging (package-info.txt has both).
    gpu_tuned_stamp_lib_json "${so}" vllm "${VERSION}" "" \
        "upstream.declared_version=${BASE_VERSION}" "fork.commit=${BUILD_COMMIT}" "fork.dirty:bool=false" \
        || { echo "ERROR: could not stamp ${so#"${UNPACK_DIR}"/}." >&2; exit 1; }
done
echo "OK: ${#STAMP_LIBS[@]} extensions stamped and read back (release, variant, cuda.tag)"

# Bake the flags the wheel carries (vllm/ext/tuned_flags.py): decided here, from what was just checked, and read by the
# code at run time instead of environment variables only run_gb10.sh used to set. The sed patterns are the exact lines of
# the tracked stub; tuned/tests/test_tuned_flags.py fails if the two drift, and each edit is read back.
FLAGS_PY="${UNPACKED}/vllm/ext/tuned_flags.py"
[[ -f "${FLAGS_PY}" ]] || { echo "ERROR: vllm/ext/tuned_flags.py is not in ${BUILT_NAME}." >&2; exit 1; }
if [[ "${FA2_CHECKED}" -eq 1 ]]; then
    sed -i 's/^    FLASH_ATTN_FA2_NATIVE_ONLY: bool = False$/    FLASH_ATTN_FA2_NATIVE_ONLY: bool = True/' "${FLAGS_PY}"
    grep -q '^    FLASH_ATTN_FA2_NATIVE_ONLY: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set FLASH_ATTN_FA2_NATIVE_ONLY in tuned_flags.py." >&2; exit 1; }
fi
if [[ "${GPU_TUNED_VARIANT}" == "gb10" ]]; then
    sed -i 's/^    FLASHINFER_DISABLE_JIT: bool = False$/    FLASHINFER_DISABLE_JIT: bool = True/' "${FLAGS_PY}"
    grep -q '^    FLASHINFER_DISABLE_JIT: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set FLASHINFER_DISABLE_JIT in tuned_flags.py." >&2; exit 1; }
    sed -i 's/^    TORCH_COMPILE_OFF_BY_DEFAULT: bool = False$/    TORCH_COMPILE_OFF_BY_DEFAULT: bool = True/' "${FLAGS_PY}"
    grep -q '^    TORCH_COMPILE_OFF_BY_DEFAULT: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set TORCH_COMPILE_OFF_BY_DEFAULT in tuned_flags.py." >&2; exit 1; }
fi
# Block run-time CuTe DSL compiles only in a wheel that ships the pre-built units just checked, and only where repo.env
# opts in (GPU_TUNED_CUTEDSL_COMPILE_BLOCKED): with the flag, a model whose units are not listed fails to start.
if [[ "${CUTEDSL_PREBUILT}" -eq 1 && "${GPU_TUNED_CUTEDSL_COMPILE_BLOCKED:-false}" == "true" ]]; then
    sed -i 's/^    CUTEDSL_COMPILE_BLOCKED: bool = False$/    CUTEDSL_COMPILE_BLOCKED: bool = True/' "${FLAGS_PY}"
    grep -q '^    CUTEDSL_COMPILE_BLOCKED: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set CUTEDSL_COMPILE_BLOCKED in tuned_flags.py." >&2; exit 1; }
fi
# Triton from the shipped cache only, gated: only in a package that ships the cache just checked.
if [[ "${TRITON_CACHE_SHIPPED}" -eq 1 ]]; then
    sed -i 's/^    TRITON_CACHE_ONLY: bool = False$/    TRITON_CACHE_ONLY: bool = True/' "${FLAGS_PY}"
    grep -q '^    TRITON_CACHE_ONLY: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set TRITON_CACHE_ONLY in tuned_flags.py." >&2; exit 1; }
    # The same recording holds DeepGEMM's and TileLang's kernels (record_triton_cache.py check, above).
    sed -i 's/^    DEEPGEMM_TILELANG_CACHE_ONLY: bool = False$/    DEEPGEMM_TILELANG_CACHE_ONLY: bool = True/' "${FLAGS_PY}"
    grep -q '^    DEEPGEMM_TILELANG_CACHE_ONLY: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set DEEPGEMM_TILELANG_CACHE_ONLY in tuned_flags.py." >&2; exit 1; }
fi
if [[ "${GPU_TUNED_VARIANT}" == "rtx40" ]]; then
    # Single-GPU consumer card: vLLM's single-rank NCCL groups cost about 3 GiB of 24 GiB with NCCL's default channels.
    sed -i 's/^    NCCL_SINGLE_RANK_FEW_CHANNELS: bool = False$/    NCCL_SINGLE_RANK_FEW_CHANNELS: bool = True/' "${FLAGS_PY}"
    grep -q '^    NCCL_SINGLE_RANK_FEW_CHANNELS: bool = True$' "${FLAGS_PY}" \
        || { echo "ERROR: could not set NCCL_SINGLE_RANK_FEW_CHANNELS in tuned_flags.py." >&2; exit 1; }
fi
echo "OK: tuned_flags.py written: $(grep -E '^    (CUTEDSL_COMPILE_BLOCKED|DEEPGEMM_TILELANG_CACHE_ONLY|FLASH_ATTN_FA2_NATIVE_ONLY|FLASHINFER_DISABLE_JIT|NCCL_SINGLE_RANK_FEW_CHANNELS|TORCH_COMPILE_OFF_BY_DEFAULT|TRITON_CACHE_ONLY):' "${FLAGS_PY}" | sed 's/^ *//' | paste -sd' ' -)"

python3 -m wheel pack "${UNPACKED}" --dest-dir "${GPU_TUNED_DIST_DIR}"
WHEEL="${GPU_TUNED_DIST_DIR}/${BUILT_NAME}"
[[ -f "${WHEEL}" ]] || { echo "ERROR: repacked wheel is not ${BUILT_NAME}." >&2; exit 1; }
gpu_tuned_check_wheel_label "${WHEEL}"
gpu_tuned_write_sha256_sidecar "${WHEEL}"
WHEEL_SHA="$(awk '{print $1}' "${WHEEL}.sha256")"
echo "Wheel:  ${BUILT_NAME} ($(du -sh "${WHEEL}" | awk '{print $1}'))"
echo "SHA256: ${WHEEL_SHA}"

# The release channel, from the upstream release this branch builds (GPU_TUNED_UPSTREAM_RELEASE, tuned/repo.env):
# none is a dev build of upstream main and vX.Y.ZrcN a release candidate, both published as pre-releases; vX.Y.Z is a
# release, published as a full release (user, 2026-12-26). Recorded in package-info.txt, which release.sh reads.
UPSTREAM_RELEASE="${GPU_TUNED_UPSTREAM_RELEASE:-}"
if [[ -z "${UPSTREAM_RELEASE}" ]]; then
    CHANNEL="dev"
    CHANNEL_LINE="dev (a build of upstream main, not of an upstream release tag; published as a pre-release)"
    UPSTREAM_BASE="${GPU_TUNED_UPSTREAM_REF} merge-base $(git merge-base HEAD "${GPU_TUNED_UPSTREAM_REF}" 2>/dev/null || echo unknown)"
elif [[ "${UPSTREAM_RELEASE}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+rc[0-9]+$ ]]; then
    CHANNEL="rc"
    CHANNEL_LINE="release candidate (a build of upstream pre-release tag ${UPSTREAM_RELEASE}; published as a pre-release)"
elif [[ "${UPSTREAM_RELEASE}" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    CHANNEL="release"
    CHANNEL_LINE="release (a build of upstream release tag ${UPSTREAM_RELEASE}; published as a full release)"
else
    echo "ERROR: GPU_TUNED_UPSTREAM_RELEASE=${UPSTREAM_RELEASE} (tuned/repo.env) is not vX.Y.Z or vX.Y.ZrcN." >&2
    exit 1
fi
if [[ -n "${UPSTREAM_RELEASE}" ]]; then
    TAG_SHA="$(git rev-parse --short=12 "${UPSTREAM_RELEASE}^{commit}" 2>/dev/null)" \
        || { echo "ERROR: upstream tag ${UPSTREAM_RELEASE} is not in this checkout (git fetch upstream --tags)." >&2; exit 1; }
    git merge-base --is-ancestor "${UPSTREAM_RELEASE}" HEAD \
        || { echo "ERROR: upstream tag ${UPSTREAM_RELEASE} is not merged into HEAD." >&2; exit 1; }
    UPSTREAM_BASE="tag ${UPSTREAM_RELEASE} (${TAG_SHA})"
fi

# H5: a DRAFT notes file if none exists yet or the existing one is still a draft; release.sh refuses it until a
# person has reviewed it and removed the banner. The numbers come from the attached test log (G4).
NOTES="tuned/releases/RELEASE_NOTES_${RELEASE_TAG#v}.md"
# A notes file that still opens with the DRAFT banner is this script's own and is rewritten: the Triton-cache
# flow runs package.sh twice, and the second wheel (cache shipped) has another sha256 than the first.
if [[ ! -f "${NOTES}" ]] || head -1 "${NOTES}" | grep -q '^<!-- DRAFT'; then
    mkdir -p tuned/releases
    {
        echo "<!-- DRAFT — not yet published: review every line, then delete this banner and commit. -->"
        echo "# vLLM ${BASE_VERSION} — ${GPU_TUNED_VARIANT} ${CUDA_TAG} (${RELEASE_TAG#v})"
        echo ""
        echo "Single-arch vllm wheel for ${GPU_TUNED_HW_LABEL} (TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST}), CUDA ${CUDA_VER}."
        echo ""
        echo "- Channel: ${CHANNEL_LINE}"
        echo "- Release label: ${LABEL} (UTC build time, YYYYMMDDhhmm)"
        echo "- Built from commit ${BUILD_COMMIT}; tested at ${TESTED_COMMIT}"
        echo "- Upstream base: ${UPSTREAM_BASE}"
        if [[ -n "${GPU_TUNED_FLASH_ATTN_WHEEL_URL}" ]]; then
            # The URL-pinned names in the requirements file, so the list follows it (gb10 added torchvision).
            prebuilt="$(sed -nE 's/^([A-Za-z0-9_.-]+) @ .*/\1/p' "requirements/${GPU_TUNED_VARIANT}.txt" | paste -sd, - | sed 's/,/, /g')"
            echo "- Prebuilt dependencies: requirements/${GPU_TUNED_VARIANT}.txt (${prebuilt}) and ${GPU_TUNED_FLASH_ATTN_WHEEL_URL}"
        fi
        echo "- Wheel sha256: ${WHEEL_SHA}"
        echo ""
        echo "## Tests"
        echo ""
        echo "Scope (from the attached test log): $(sed -n 's/^scope: *//p' "${TEST_LOG}" | head -1)"
        echo "Skips by design: $(sed -n 's/^skips by design: *//p' "${TEST_LOG}" | head -1)"
        echo "Result: $(grep '^=== Pre-package test summary' "${TEST_LOG}" | tail -1)"
        echo ""
        echo "## Install"
        echo ""
        echo '```'
        echo "pip install \"vllm @ https://github.com/zbrad/vllm/releases/download/$(echo "${RELEASE_TAG}" | sed 's/+/%2B/g')/${BUILT_NAME}\""
        echo '```'
    } > "${NOTES}"
    echo "Wrote DRAFT release notes: ${NOTES}"
fi

# Written last.
cat > "${GPU_TUNED_DIST_DIR}/package-info.txt" <<INFO
release_tag=${RELEASE_TAG}
wheel=${BUILT_NAME}
version=${VERSION}
upstream_version=${BASE_VERSION}
label=${LABEL}
commit=$(git rev-parse HEAD)
built_commit=${BUILD_COMMIT}
tested_commit=${TESTED_COMMIT}
cuda_tag=${CUDA_TAG}
variant=${GPU_TUNED_VARIANT}
sha256=${WHEEL_SHA}
triton_cache=${TRITON_CACHE_STATE}
channel=${CHANNEL}
INFO

echo ""
echo "Packaged (not published): ${WHEEL} (${RELEASE_TAG})"
echo "Next: CUDA_TAG=${CUDA_TAG} bash tuned/post_package_test.sh ${GPU_TUNED_VARIANT}, review and commit ${NOTES}, then CUDA_TAG=${CUDA_TAG} bash tuned/release.sh ${GPU_TUNED_VARIANT}"
