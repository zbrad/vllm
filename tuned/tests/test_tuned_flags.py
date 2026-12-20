"""Tests that vllm/ext/tuned_flags.py and tuned/package.sh stay in step.

package.sh bakes the flags into a wheel with sed on the stub's exact lines. If either
side is edited alone the wheel would silently carry the source defaults, so these
tests compare them.

Run from the repo root:
    python -m pytest tuned/tests/test_tuned_flags.py
"""

import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
STUB = REPO_ROOT / "vllm" / "ext" / "tuned_flags.py"
PACKAGE_SH = REPO_ROOT / "tuned" / "package.sh"
FLAG_NAMES = (
    "CUTEDSL_COMPILE_BLOCKED",
    "DEEPGEMM_TILELANG_CACHE_ONLY",
    "FLASH_ATTN_FA2_NATIVE_ONLY",
    "FLASHINFER_DISABLE_JIT",
    "NCCL_SINGLE_RANK_FEW_CHANNELS",
    "TORCH_COMPILE_OFF_BY_DEFAULT",
    "TRITON_CACHE_ONLY",
)


def test_stub_defaults_assert_nothing() -> None:
    text = STUB.read_text()
    for name in FLAG_NAMES:
        assert f"    {name}: bool = False\n" in text


def test_package_sh_edits_each_stub_line_and_reads_it_back() -> None:
    script = PACKAGE_SH.read_text()
    for name in FLAG_NAMES:
        sed = f"s/^    {name}: bool = False$/    {name}: bool = True/"
        assert sed in script, f"package.sh does not set {name}"
        assert f"'^    {name}: bool = True$'" in script, f"{name} is not read back"


def test_package_sh_checks_the_fa2_library_before_asserting_it() -> None:
    script = PACKAGE_SH.read_text()
    check = script.index('CHECK_LIBS+=("${FA2_LIB}")')
    loop = script.index('for so in "${CHECK_LIBS[@]}"')
    assert re.search(r"cuobjdump --list-ptx", script[loop:])
    assert check < loop < script.index("FLASH_ATTN_FA2_NATIVE_ONLY: bool = True")


def test_package_sh_blocks_cutedsl_only_after_shipping_prebuilt_units() -> None:
    script = PACKAGE_SH.read_text()
    shipped = script.index("    CUTEDSL_PREBUILT=1\n")
    export = script.index("tuned/export_cutedsl_kernels.py")
    gate = script.index('if [[ "${CUTEDSL_PREBUILT}" -eq 1 && "${GPU_TUNED_CUTEDSL_COMPILE_BLOCKED:-false}" == "true" ]]')
    assert export < shipped < gate < script.index("CUTEDSL_COMPILE_BLOCKED: bool = True")


def test_package_sh_gates_triton_only_after_shipping_a_checked_cache() -> None:
    script = PACKAGE_SH.read_text()
    check = script.index('record_triton_cache.py" check "${TRITON_CACHE_SRC}"')
    sha = script.index("manifest built_wheel_sha256", check)
    pin = script.index("manifest triton", check)
    shipped = script.index("    TRITON_CACHE_SHIPPED=1\n")
    gate = script.index('if [[ "${TRITON_CACHE_SHIPPED}" -eq 1 ]]; then')
    assert check < sha < pin < shipped < gate < script.index("TRITON_CACHE_ONLY: bool = True")
    assert gate < script.index("DEEPGEMM_TILELANG_CACHE_ONLY: bool = True")
    assert check < script.index('"${TILELANG_RECORDED}" == "${TILELANG_PIN}"') < shipped
    assert "triton_cache=${TRITON_CACHE_STATE}" in script


def test_release_sh_reads_the_post_package_log_post_package_test_sh_writes() -> None:
    release = (REPO_ROOT / "tuned" / "release.sh").read_text()
    post = (REPO_ROOT / "tuned" / "post_package_test.sh").read_text()
    marker = "=== Post-package test summary: passed ==="
    assert f'echo "{marker}"' in post
    assert f"smoke_pass='{marker}'" in release
    parts = "package checks, acceptance gated, recipes gated"
    assert f'PARTS="{parts}"' in post
    assert f"'^parts run: {parts}$'" in release
    assert 'echo "wheel:   $(basename "${WHEEL}") sha256 ${WANT_SHA}"' in post
    assert '"^wheel:   ${WHEEL_NAME} sha256 $(info sha256)\\$"' in release
    assert '[[ "$(info triton_cache)" == "shipped" ]]' in release
    pre = (REPO_ROOT / "tuned" / "pre_package_test.sh").read_text()
    assert 'echo "=== Pre-package test summary: passed ==="' in pre
    assert "test_pass='^=== Pre-package test summary: passed ===$'" in release


def test_triton_cache_sh_arguments_reach_env_sh_unchanged(tmp_path: Path) -> None:
    """The variant triton_cache.sh passes on is exactly its second argument (a ${2:?...} message holding "}"
    once appended text to it), and too few arguments print the usage."""
    script = (REPO_ROOT / "tuned" / "triton_cache.sh").read_text()
    head = script[: script.index("source ")]
    probe = tmp_path / "probe.sh"
    probe.write_text(head + 'printf "%s|%s|%s\\n" "${MODE}" "${GPU_TUNED_ARG_VARIANT}" "$*"\n')
    out = subprocess.run(["bash", str(probe), "record", "gb10", "r1", "r2"], capture_output=True, text=True)
    assert out.returncode == 0 and out.stdout == "record|gb10|r1 r2\n"
    out = subprocess.run(["bash", str(probe), "record"], capture_output=True, text=True)
    assert out.returncode == 2 and "usage:" in out.stderr
