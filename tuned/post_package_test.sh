#!/bin/bash
# tuned/post_package_test.sh <variant> — the post-package test: prove the PACKAGED wheel works, before it is released.
# Was smoke_test.sh plus `triton_cache.sh verify` until 2026-12-20; the stages are named by when they run (user):
# pre_package_test.sh before package.sh, this after it. It installs the stamped wheel tuned/package.sh made (named in
# package-info.txt) into the toolkit's build venv with --no-deps. Smallest first, each part skipped once one failed:
#
#   CUDA_TAG=cu134 bash tuned/post_package_test.sh gb10
#
# Part 1, the package checks:
#   1. the wheel's sha256 matches package-info.txt and its .sha256 sidecar;
#   2. the installed _C_stable_libtorch.abi3.so and _moe_C_stable_libtorch.abi3.so are byte-identical to the
#      packaged wheel's copies, so the bits in the package are the bits that run;
#   3. the installed distribution and vllm.__version__ are exactly the packaged version, vllm loads from the
#      venv, and each stamped extension's build-info JSON reads back as this release, variant and toolkit (H7);
#   4. the libtorch and c10 libraries a process maps are the venv's, and the toolkit libraries resolve (G2);
#   5. three real tests from this repo pass against the package. They run from an empty directory with the repo
#      appended to sys.path AFTER site-packages, so `import vllm` is the package's and `tests` is the repo's.
# A variant that ships its kernels (GPU_TUNED_TRITON_CACHE_ONLY in repo.env: gb10) also runs, with the wheel's own
# defaults, so Triton, DeepGEMM and TileLang run only shipped kernels and any other kernel fails by name:
# Part 2, tuned/gb10_acceptance_test.sh, the stand-ins, gated (pre_package_test.sh ran it with the gate off, which is
#   how 0.34.1.dev241 shipped without its acceptance settings recorded);
# Part 3, every recipe the wheel shipped (tuned/record_triton_cache.py verify), served gated with other requests than
#   the recording, smallest tier first (tuned/test_tier.py --order), stopping at the first failure ("big").
# Such a variant refuses a package made for recording (triton_cache=none) before anything runs.
# Writes POST_PACKAGE_TEST_RESULTS_<variant>.log beside PRE_PACKAGE_TEST_RESULTS; release.sh requires a passing log
# newer than the packaged wheel. The pass line "=== Post-package test summary: passed ===" is written only when every
# part that applies ran and passed, so an abort or a skipped part cannot pass.
set -uo pipefail

GPU_TUNED_ARG_VARIANT="${1:?usage: tuned/post_package_test.sh <variant>}"
REPODIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPODIR}" || exit 1
# shellcheck source=env.sh
source "${REPODIR}/tuned/env.sh" "${GPU_TUNED_ARG_VARIANT}" || exit 1

INFO="${GPU_TUNED_DIST_DIR}/package-info.txt"
[[ -f "${INFO}" ]] || { echo "ERROR: ${INFO} not found. Run CUDA_TAG=${CUDA_TAG} bash tuned/package.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
info() { sed -n "s/^$1=//p" "${INFO}"; }
WHEEL="${GPU_TUNED_DIST_DIR}/$(info wheel)"; WANT_SHA="$(info sha256)"; VERSION="$(info version)"
[[ -f "${WHEEL}" ]] || { echo "ERROR: ${WHEEL} not found." >&2; exit 1; }
SHIPS_KERNELS=0
if [[ "${GPU_TUNED_TRITON_CACHE_ONLY:-false}" == "true" ]]; then
    SHIPS_KERNELS=1
    [[ "$(info triton_cache)" == "shipped" ]] || { echo "ERROR: $(basename "${WHEEL}") is a package made for recording (triton_cache=$(info triton_cache)); ${GPU_TUNED_VARIANT} releases only a wheel that ships its kernels. Run CUDA_TAG=${CUDA_TAG} bash tuned/triton_cache.sh record ${GPU_TUNED_VARIANT}, then tuned/package.sh ${GPU_TUNED_VARIANT}, then this." >&2; exit 1; }
fi
mkdir -p "${GPU_TUNED_RELEASES_DIR}"
LOG="${GPU_TUNED_RELEASES_DIR}/POST_PACKAGE_TEST_RESULTS_${GPU_TUNED_VARIANT}.log"
rm -f "${LOG}"

PY="${GPU_TUNED_VENV_DIR}/bin/python"
[[ -x "${PY}" ]] || { echo "ERROR: ${PY} not found. Run tuned/build.sh ${GPU_TUNED_VARIANT} first." >&2; exit 1; }
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
FAILS=0
fail() { echo "  FAIL: $*"; FAILS=$((FAILS + 1)); }
ok() { echo "  ok:   $*"; }
STAMPED=(vllm/_C_stable_libtorch.abi3.so vllm/_moe_C_stable_libtorch.abi3.so)

{
    echo "vllm tuned post-package test -- variant=${GPU_TUNED_VARIANT} cuda=${CUDA_VER} (${CUDA_TAG})"
    echo "started: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "wheel:   $(basename "${WHEEL}") sha256 ${WANT_SHA}"
    echo "packaged commit: $(info commit)"
    echo ""
    echo "=== part 1: package checks and three tests from the repo ==="

    got="$(sha256sum "${WHEEL}" | awk '{print $1}')"
    [[ "${got}" == "${WANT_SHA}" ]] && ok "wheel sha256 matches package-info.txt" || fail "wheel sha256 ${got} does not match package-info.txt (${WANT_SHA})"
    gpu_tuned_verify_sha256_sidecar "${WHEEL}" && ok "sidecar .sha256 verifies" || fail "sidecar .sha256 does not verify"

    # Install the packaged wheel over the unstamped one the test run used. --no-deps: the venv holds the dependency
    # set build.sh pinned.
    if "${PY}" -m pip install --quiet --no-deps --force-reinstall "${WHEEL}"; then
        ok "packaged wheel installed into ${GPU_TUNED_VENV_DIR} (--no-deps)"
    else
        fail "pip could not install the packaged wheel"
    fi
    SITE_DIR="$(cd "${WORK}" && "${PY}" -I -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

    # Byte identity of the stamped extensions with the packaged wheel's copies.
    bytes_ok=1
    for so in "${STAMPED[@]}"; do
        same="$("${PY}" -I - "${WHEEL}" "${so}" "${SITE_DIR}/${so}" <<'PY'
import hashlib, sys, zipfile
wheel, member, installed = sys.argv[1:4]
with zipfile.ZipFile(wheel) as z:
    packed = hashlib.sha256(z.read(member)).hexdigest()
with open(installed, "rb") as f:
    here = hashlib.sha256(f.read()).hexdigest()
print("same" if packed == here else "differs")
PY
)"
        [[ "${same}" == same ]] || { fail "${so} installed differs from the packaged wheel's copy"; bytes_ok=0; }
    done
    [[ ${bytes_ok} -eq 1 ]] && ok "installed ${STAMPED[*]} are byte-identical to the packaged wheel's copies"

    # The distribution version and where vllm loads from (an empty directory, so the source tree is not on the path).
    meta="$(cd "${WORK}" && "${PY}" -I -c 'import importlib.metadata as md, vllm; print("dist=" + md.version("vllm")); print("module=" + vllm.__version__); print("file=" + vllm.__file__)' 2>&1)"
    echo "${meta}" | sed 's/^/  | /'
    [[ "$(sed -n 's/^dist=//p' <<< "${meta}")" == "${VERSION}" ]] && ok "installed vllm is exactly ${VERSION}" || fail "installed vllm is not ${VERSION}"
    [[ "$(sed -n 's/^module=//p' <<< "${meta}")" == "${VERSION}" ]] && ok "vllm.__version__ is ${VERSION}" || fail "vllm.__version__ is not ${VERSION}"
    [[ "$(sed -n 's/^file=//p' <<< "${meta}")" == "${SITE_DIR}/"* ]] && ok "vllm loads from the venv" || fail "vllm loads from outside ${SITE_DIR}"

    for so in "${STAMPED[@]}"; do
        if gpu_tuned_verify_build_info_json "${SITE_DIR}/${so}" "release=${VERSION}" "variant=${GPU_TUNED_VARIANT}" "cuda.tag=${CUDA_TAG}" \
            && gpu_tuned_verify_build_info_json "${SITE_DIR}/${so}" "fork.commit=$(info built_commit)" >/dev/null 2>&1; then
            ok "${so}: build-info stamp reads back as release ${VERSION}, ${GPU_TUNED_VARIANT}, ${CUDA_TAG} and the build commit"
        else
            fail "${so}: build-info stamp does not read back as this release"
        fi
    done

    # Mapped libraries: a process that imports the extension maps the venv's libtorch/libc10/_C_stable, and each library
    # from one file (gpu_tuned_check_mapped_libs in tuned-common; allow-identical is this repo's rule: byte-identical
    # copies such as the pip and toolkit libcudart pass, python extension modules are not compared).
    if maps="$(gpu_tuned_check_mapped_libs "${PY}" allow-identical libtorch,libc10,_C_stable \
        'import torch; import vllm._C_stable_libtorch; torch.zeros(1, device="cuda")')"; then
        ok "every mapped libtorch/libc10/_C_stable library is the venv's, and no library name maps from two different files ${maps#clean}"
    else
        fail "library identity: ${maps}"
    fi
    gpu_tuned_verify_toolkit_libs "${SITE_DIR}/vllm/_C_stable_libtorch.abi3.so" && ok "toolkit libraries resolve under ${CUDA_HOME}" \
        || fail "toolkit libraries do not resolve under ${CUDA_HOME}"

    "${PY}" -m pip install --quiet -r tuned/requirements-test.txt || fail "test tooling did not install"

    # Three real tests from this repo, against the installed package. Pytest runs in the empty directory with
    # the repo appended after site-packages; --import-mode=importlib keeps the repo root off sys.path[0].
    # Kernel tests cover kernels no supported model uses (test_act_and_mul's swiglustep), so with
    # TunedFlags.TRITON_CACHE_ONLY they run with stock Triton and a cache in WORK: the shipped cache is
    # checked by parts 2 and 3, and these tests check the kernels.
    mkdir -p "${WORK}/triton"
    run_one() {
        local node="$1" out rc passed
        out="$(cd "${WORK}" && env -u PYTHONPATH TRITON_CACHE_MANAGER=triton.runtime.cache:FileCacheManager \
            TRITON_CACHE_DIR="${WORK}/triton" "${PY}" -I -c '
import sys
sys.path.append(sys.argv[1])
import pytest
raise SystemExit(pytest.main(sys.argv[2:]))
' "${REPODIR}" --import-mode=importlib -q -p no:cacheprovider "${REPODIR}/tests/${node}" 2>&1)"; rc=$?
        printf '%s\n' "${out}" | tail -4 | sed 's/^/  | /'
        passed="$(printf '%s\n' "${out}" | grep -oE '[0-9]+ passed' | tail -1 | grep -oE '[0-9]+' || true)"
        if [[ ${rc} -eq 0 && "${passed:-0}" -gt 0 ]] && ! printf '%s\n' "${out}" | grep -qE '[0-9]+ (failed|error)'; then
            ok "tests/${node}: ${passed} passed"
        else
            fail "tests/${node} (exit ${rc}, passed ${passed:-0})"
        fi
    }
    run_one kernels/core/test_layernorm.py::test_rms_norm
    run_one kernels/core/test_activation.py::test_act_and_mul
    run_one kernels/core/test_rotary_embedding.py::test_rotary_embedding_opcheck

    PARTS="package checks"
    if [[ ${SHIPS_KERNELS} -eq 1 ]]; then
        # No TRITON_*, DG_* or TILELANG_* variable may reach parts 2 and 3: each would override a default the wheel
        # sets at import (vllm/env_override.py), as the recipe servers' environment is stripped.
        mapfile -t kernel_vars < <(compgen -e | grep -E '^(TRITON|DG|TILELANG)_' || true)
        BLOCKED='TritonBuildBlocked|TilelangCompileBlocked|a DeepGEMM kernel would be compiled'
        VERIFY_DIR="${GPU_TUNED_BUILD_ROOT}/post_package"
        rm -rf "${VERIFY_DIR}"
        mkdir -p "${VERIFY_DIR}"

        echo ""
        echo "=== part 2: tuned/gb10_acceptance_test.sh, packaged wheel, gated ==="
        if [[ ${FAILS} -eq 0 ]]; then
            ACCEPT_LOG="${VERIFY_DIR}/acceptance.log"
            accept_rc=0
            env "${kernel_vars[@]/#/--unset=}" TUNED_PYTHON="${PY}" bash "${REPODIR}/tuned/gb10_acceptance_test.sh" \
                > "${ACCEPT_LOG}" 2>&1 || accept_rc=$?
            blocked="$(grep -cE "${BLOCKED}" "${ACCEPT_LOG}" || true)"
            grep -E '^(PASS|FAIL|SKIP) ' "${ACCEPT_LOG}" || echo "(no results: see ${ACCEPT_LOG})"
            echo "kernel builds blocked: ${blocked}"
            if [[ ${accept_rc} -eq 0 && ${blocked} -eq 0 ]]; then
                ok "acceptance with the shipped kernels passed"
            else
                fail "acceptance with the shipped kernels (exit ${accept_rc}, ${blocked} blocked; log ${ACCEPT_LOG})"
            fi
        else
            echo "  SKIPPED: part 1 failed"
        fi

        echo ""
        echo "=== part 3: every shipped recipe, gated, smallest tier first (tuned/record_triton_cache.py verify) ==="
        if [[ ${FAILS} -eq 0 ]]; then
            mapfile -t RECIPES < <(cd / && "${PY}" -I -c '
import json, pathlib, vllm
manifest = pathlib.Path(vllm.__file__).parent / "tuned_triton_cache" / "manifest.json"
print("\n".join(r["recipe"] for r in json.loads(manifest.read_text())["recipes"]))')
            ORDERED=""
            if [[ ${#RECIPES[@]} -gt 0 && -n "${RECIPES[0]}" ]]; then
                ORDERED="$(python3 "${REPODIR}/tuned/test_tier.py" --order "${RECIPES[@]}")" || ORDERED=""
            fi
            if [[ -z "${ORDERED}" ]]; then
                fail "the installed wheel's tuned_triton_cache/manifest.json names no recipes tuned/triton_cache_recipes has"
            else
                mapfile -t RECIPES <<< "${ORDERED}"
                RESULTS="${VERIFY_DIR}/results.txt"
                env "${kernel_vars[@]/#/--unset=}" "${PY}" -I "${REPODIR}/tuned/record_triton_cache.py" verify "${PY}" \
                    "${RESULTS}" "${RECIPES[@]}" > "${VERIFY_DIR}/verify.log" 2>&1
                verify_rc=$?
                cat "${RESULTS}" 2>/dev/null || echo "(no results: see ${VERIFY_DIR}/verify.log)"
                if [[ ${verify_rc} -eq 0 ]]; then
                    ok "${#RECIPES[@]} recipes served with the shipped kernels"
                else
                    fail "recipes with the shipped kernels (exit ${verify_rc}; server logs ${VERIFY_DIR}/results.<recipe>.server.log)"
                fi
            fi
        else
            echo "  SKIPPED: an earlier part failed"
        fi
        PARTS="package checks, acceptance gated, recipes gated"
    fi

    echo ""
    echo "parts run: ${PARTS}"
    if [[ ${FAILS} -eq 0 ]]; then
        echo "=== Post-package test summary: passed ==="
    else
        echo "=== Post-package test summary: FAILED (${FAILS}) ==="
    fi
    echo "finished: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
} 2>&1 | tee "${LOG}"
grep -q '^=== Post-package test summary: passed ===$' "${LOG}"
