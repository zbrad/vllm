"""requirements/gb10.txt, rtx40.txt and the native-Windows rtx50win.txt and rtx40win.txt must not drift from upstream's
requirements/cuda.txt.

Each is cuda.txt with the variant's substitutions applied (torch, flashinfer, and the packages that have no build for
the tuned torch). An upstream merge moves the cuda.txt pins; a pin left behind in gb10.txt broke the worker at start-up
once (humming-kernels 0.1.12 against a vllm that needs 0.1.17). These tests fail on any pin that differs or is missing
without being named below.

Run from the repo root:
    python -m pytest tuned/tests/test_gb10_requirements.py
"""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Substituted on purpose: each file points these at the zbrad wheels for its variant (see the file's header). The
# native-Windows files also take another apache-tvm-ffi: xgrammar's Windows wheel needs 0.1.13 or later, and rtx40win
# matches the tvm_ffi.dll its flashinfer kernels link (each file gives the reason).
SUBSTITUTED = {
    "gb10": {"torch", "flashinfer-python"},
    "rtx40": {"torch", "flashinfer-python"},
    "rtx50win": {"torch", "apache-tvm-ffi"},
    "rtx40win": {"torch", "flashinfer-python", "apache-tvm-ffi"},
}
# Omitted on purpose: no build against the tuned torch exists for these, so a pin would not match it. Add one here only
# with the reason in the requirements file.
OMITTED_ALL = {"torchaudio", "torchvision", "torchcodec", "pynvvideocodec", "instanttensor"}
# On Windows also: tilelang caps apache-tvm-ffi below the 0.1.13 xgrammar needs there, and cuda.txt installs
# tokenspeed-mla on Linux only. rtx50win has no flashinfer until it is ported.
OMITTED_WINDOWS = OMITTED_ALL | {"tilelang", "tokenspeed-mla"}
OMITTED = {
    "gb10": OMITTED_ALL,
    "rtx40": OMITTED_ALL,
    "rtx50win": OMITTED_WINDOWS | {"flashinfer-python"},
    "rtx40win": OMITTED_WINDOWS,
}
# The pip CUDA components, pinned to the cu134 toolkit in every file (humming-kernels[cu13] leaves them unversioned).
CUDA_COMPONENTS = {"nvidia-cuda-runtime", "nvidia-cuda-nvcc", "nvidia-cuda-nvrtc", "nvidia-nvvm", "nvidia-cuda-crt"}
# Re-pinned in the native-Windows files from common.txt, whose markers drop them there (platform_machine is AMD64),
# plus the zbrad/pyzmq +ipc wheel and Triton for Windows. test_windows_repins_match_common_pins checks the first two.
WINDOWS_REPINS = {"xgrammar", "llguidance"}
WINDOWS_EXTRA = WINDOWS_REPINS | {"pyzmq", "triton-windows"} | CUDA_COMPONENTS
# Only in the variant's file on purpose.
EXTRA = {
    "gb10": {"flashinfer-jit-cache", "flashinfer-jit-cache-sm121a"} | CUDA_COMPONENTS,
    "rtx40": set(CUDA_COMPONENTS),
    "rtx50win": WINDOWS_EXTRA,
    "rtx40win": WINDOWS_EXTRA | {"flashinfer-jit-cache", "flashinfer-jit-cache-sm89"},
}
VARIANTS = sorted(EXTRA)
WINDOWS_VARIANTS = ["rtx40win", "rtx50win"]

PIN = re.compile(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(.*)$")


class Gb10Requirements:
    """Reader for the pinned requirements files."""

    @staticmethod
    def read_pins(path: Path) -> dict[str, str]:
        """Map normalised package name to its extras and specifier, ignoring comments and -r lines."""
        pins: dict[str, str] = {}
        for raw in path.read_text().splitlines():
            line = raw.split("#")[0].strip()
            if not line or line.startswith(("-r", "--")):
                continue
            match = PIN.match(line)
            if match:
                name = match.group(1).lower().replace("_", "-")
                pins[name] = (match.group(2) or "") + match.group(3)
        return pins


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_pins_match_cuda_pins_except_the_declared_ones(variant: str) -> None:
    cuda = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / "cuda.txt")
    pins = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / f"{variant}.txt")
    drifted = sorted(
        f"{name}: cuda.txt {cuda[name]!r} vs {variant}.txt {pins[name]!r}"
        for name in cuda
        if name in pins and name not in SUBSTITUTED[variant] and cuda[name] != pins[name]
    )
    assert not drifted, f"{variant}.txt pins differ from cuda.txt:\n  " + "\n  ".join(drifted)


@pytest.mark.parametrize("variant", VARIANTS)
def test_every_cuda_requirement_is_in_the_variant_or_declared_omitted(variant: str) -> None:
    cuda = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / "cuda.txt")
    pins = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / f"{variant}.txt")
    missing = sorted(name for name in cuda if name not in pins and name not in OMITTED[variant])
    assert not missing, f"cuda.txt requires {missing}, which {variant}.txt neither pins nor declares omitted"


@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_only_requirements_are_declared(variant: str) -> None:
    cuda = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / "cuda.txt")
    pins = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / f"{variant}.txt")
    extra = sorted(name for name in pins if name not in cuda and name not in EXTRA[variant])
    assert not extra, f"{variant}.txt has {extra}, which cuda.txt does not and this test does not declare"


@pytest.mark.parametrize("variant", [v for v in VARIANTS if v != "gb10"])
def test_variant_pins_the_same_cuda_component_versions_as_gb10(variant: str) -> None:
    gb10 = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / "gb10.txt")
    pins = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / f"{variant}.txt")
    differ = sorted(name for name in CUDA_COMPONENTS if gb10.get(name) != pins.get(name) or not gb10.get(name))
    assert not differ, f"the CUDA component pins differ between gb10.txt and {variant}.txt (or are missing): {differ}"


@pytest.mark.parametrize("variant", WINDOWS_VARIANTS)
def test_windows_repins_match_common_pins(variant: str) -> None:
    # The same version as common.txt; only the marker differs (sys_platform == "win32").
    common = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / "common.txt")
    pins = Gb10Requirements.read_pins(REPO_ROOT / "requirements" / f"{variant}.txt")
    drifted = sorted(
        f"{name}: common.txt {common.get(name)!r} vs {variant}.txt {pins.get(name)!r}"
        for name in WINDOWS_REPINS
        if common.get(name, "").split(";")[0].strip() != pins.get(name, "").split(";")[0].strip()
        or not common.get(name)
    )
    assert not drifted, f"{variant}.txt re-pins differ from common.txt:\n  " + "\n  ".join(drifted)


# tuned/requirements-test.txt takes upstream's test pins (requirements/test/cuda.txt), except these, each with its
# reason in that file. Its huggingface-hub 1.31.0 was left behind once, and full_test then reinstalled it over the
# version build.sh installed, so the gate tested a huggingface-hub that common.txt (>=2.0.0) refuses.
TEST_PIN_EXCEPTIONS = {"numpy"}
UPSTREAM_TEST_PIN = re.compile(r"^([A-Za-z0-9_.-]+)==([^\s\;]+)")


def test_tuned_test_pins_match_upstream_test_pins() -> None:
    upstream = {}
    for line in (REPO_ROOT / "requirements" / "test" / "cuda.txt").read_text().splitlines():
        match = UPSTREAM_TEST_PIN.match(line)
        if match:
            upstream[match.group(1).lower().replace("_", "-")] = match.group(2)
    tuned = Gb10Requirements.read_pins(REPO_ROOT / "tuned" / "requirements-test.txt")
    drifted = sorted(
        f"{name}: upstream =={upstream.get(name)} vs tuned {spec}"
        for name, spec in tuned.items()
        if name not in TEST_PIN_EXCEPTIONS and spec != f"=={upstream.get(name)}"
    )
    assert not drifted, "tuned/requirements-test.txt drifted from requirements/test/cuda.txt:\n  " + "\n  ".join(drifted)
