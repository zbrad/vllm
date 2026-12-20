"""Tests for tuned/record_triton_cache.py merge and check (no GPU, no server).

Each test writes recipe caches the way a recording run leaves them (Triton's FileCacheManager: absolute paths in group
indexes, extern_libs and the .source IR), merges them and checks the result.

Run from the repo root:
    python -m pytest tuned/tests/test_record_triton_cache.py
"""

import ctypes
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("record_triton_cache", REPO_ROOT / "tuned" / "record_triton_cache.py")
record_triton_cache = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(record_triton_cache)
LAUNCHER = "cuda_utils.cpython-314-aarch64-linux-gnu.so"
WHEEL = "vllm-0.35.0+gb10.cu134.202612200119-cp314-cp314-linux_aarch64.whl"


class recorded_recipe:
    """One recipe's cache with one kernel and a launcher, as stock Triton writes them."""

    def __init__(self, out: Path, name: str, key: str, venv: Path) -> None:
        cache = out / "recipes" / name
        kdir = cache / key
        kdir.mkdir(parents=True)
        (kdir / "k.cubin").write_bytes(b"\x7fELF" + name.encode())
        (kdir / "k.source").write_text(f'#loc = loc("{venv}/site-packages/vllm/x.py":1:0)')
        (kdir / "k.json").write_text(json.dumps(
            {"name": "k", "extern_libs": [["libdevice", f"{venv}/triton/lib/libdevice.10.bc"]]}))
        (kdir / "__grp__k.json").write_text(json.dumps({"child_paths": {
            c: str(kdir / c) for c in ("k.source", "k.cubin", "k.json")}}))
        ldir = cache / "LAUNCHERKEY"
        ldir.mkdir()
        # A real shared object whose symbol table names a C file under the recording venv, as Triton's does.
        src = venv / "triton" / "driver.c"
        src.parent.mkdir(parents=True, exist_ok=True)
        src.write_text(f'const char *launcher_file(void) {{ return "{src}"; }}\nint launcher_probe(void) {{ return 1; }}\n')
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", str(ldir / LAUNCHER), str(src)], check=True)
        python = venv / "bin" / "python"
        if not python.exists():
            # Stands in for the venv's python: merge asks it for the triton version and triton's bin directory.
            python.parent.mkdir(parents=True)
            bin_dir = venv / "triton-bin"
            bin_dir.mkdir()
            ptxas = bin_dir / "ptxas-blackwell"
            ptxas.write_text("#!/bin/sh\necho 'Build cuda_13.3.r13.3/compiler.0_0'\n")
            ptxas.chmod(0o755)
            python.write_text(f'#!/bin/sh\ncase "$*" in *find_spec*) echo "{bin_dir}";; *) echo 3.8.0;; esac\n')
            python.chmod(0o755)
        (out / f"{name}.json").write_text(json.dumps({"recipe": name, "ok": 1, "failed": {}}))


pytestmark = pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("strip") is None,
                                reason="needs gcc and strip")


@pytest.fixture
def tool() -> object:
    return record_triton_cache.triton_cache_tool(REPO_ROOT)


def test_merge_strips_recording_paths_and_passes_check(tmp_path: Path, tool: object) -> None:
    out = tmp_path / "rec"
    venv = tmp_path / "venv"
    recorded_recipe(out, "a", "KEYA", venv)
    recorded_recipe(out, "b", "KEYB", venv)
    built = tmp_path / WHEEL
    built.write_bytes(b"wheel")
    assert tool.merge(out, built, venv / "bin" / "python") == 0
    cache = out / "cache"
    assert sorted(p.name for p in (cache / "KEYA").iterdir()) == ["__grp__k.json", "k.cubin", "k.json"]
    assert json.loads((cache / "KEYA" / "__grp__k.json").read_text()) == {
        "child_paths": {"k.cubin": "k.cubin", "k.json": "k.json"}}
    assert json.loads((cache / "KEYB" / "k.json").read_text())["extern_libs"] == [["libdevice", "libdevice.10.bc"]]
    lib = ctypes.CDLL(str(cache / "_launchers" / LAUNCHER))
    assert lib.launcher_probe() == 1
    lib.launcher_file.restype = ctypes.c_char_p
    assert lib.launcher_file() == b"triton/driver.c"
    assert not (cache / "LAUNCHERKEY").exists()
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["built_wheel"] == built.name
    assert manifest["triton"] == "3.8.0"
    assert manifest["ptxas_blackwell"] == ["Build cuda_13.3.r13.3/compiler.0_0"]
    assert [r["recipe"] for r in manifest["recipes"]] == ["a", "b"]
    assert not tool.find_paths(cache, [str(tmp_path)])


def test_merge_same_key_different_bytes_keeps_first(tmp_path: Path, tool: object) -> None:
    out = tmp_path / "rec"
    recorded_recipe(out, "a", "SAME", tmp_path / "venv")
    recorded_recipe(out, "b", "SAME", tmp_path / "venv")
    built = tmp_path / WHEEL
    built.write_bytes(b"w")
    assert tool.merge(out, built, Path(sys.executable)) == 0
    assert (out / "cache" / "SAME" / "k.cubin").read_bytes() == b"\x7fELFa"
    assert json.loads((out / "cache" / "manifest.json").read_text())["autotune_conflicts_first_kept"] == 1


def test_check_missing_child_fails(tmp_path: Path, tool: object) -> None:
    out = tmp_path / "rec"
    recorded_recipe(out, "a", "KEYA", tmp_path / "venv")
    built = tmp_path / WHEEL
    built.write_bytes(b"w")
    assert tool.merge(out, built, Path(sys.executable)) == 0
    (out / "cache" / "KEYA" / "k.cubin").unlink()
    assert tool.check(out / "cache") == 1


def test_check_absolute_path_fails(tmp_path: Path, tool: object) -> None:
    out = tmp_path / "rec"
    recorded_recipe(out, "a", "KEYA", tmp_path / "venv")
    built = tmp_path / WHEEL
    built.write_bytes(b"w")
    assert tool.merge(out, built, Path(sys.executable)) == 0
    (out / "cache" / "KEYA" / "k.json").write_text(json.dumps({"extern_libs": [["libdevice", "/abs/libdevice.bc"]]}))
    assert tool.check(out / "cache") == 1


def test_recipe_files_parse() -> None:
    names = sorted(p.stem for p in (REPO_ROOT / "tuned" / "triton_cache_recipes").glob("*.txt"))
    assert names
    for name in names:
        r = record_triton_cache.recipe(REPO_ROOT / "tuned" / "triton_cache_recipes" / f"{name}.txt")
        assert r.model and r.args


NVCC_134 = "Cuda compilation tools, release 13.4, V13.4.48\nBuild cuda_13.4.r13.4/compiler.0_0\n"
NVCC_135 = "Cuda compilation tools, release 13.5, V13.5.37\nBuild cuda_13.5.r13.5/compiler.0_0\n"


class recorded_jit_kernels:
    """One recipe's DeepGEMM and TileLang kernels, as their caches write them."""

    def __init__(self, out: Path, name: str, venv: Path, nvcc_version: str) -> None:
        entry = out / "deepgemm" / name / "cache" / "sm120_gemm.0123abcd"
        entry.mkdir(parents=True)
        (entry / ".committed").write_bytes(b"")
        (entry / "kernel.cubin").write_bytes(b"\x7fELFdg")
        (entry / "kernel.cu").write_text("gemm<128>")
        (entry / "meta.json").write_text(json.dumps(
            {"command": f"nvcc --include-path {venv}/deep_gemm/include",
             "compiler_info": {"path": "/usr/local/cuda/bin/nvcc", "version": nvcc_version}}))
        (out / "deepgemm" / name / "tmp" / "123-uuid").mkdir(parents=True)
        tl = out / "tilelang" / name / "0.1.12"
        kdir = tl / "linux-aarch64" / "kernels" / "KEY"
        kdir.mkdir(parents=True)
        for f in ("device_kernel.cu", "host_kernel.cu"):
            (kdir / f).write_text("// kernel")
        (kdir / "params.pkl").write_bytes(b"pickle")
        so = kdir / "executable.so"
        so.write_bytes(b"\x7fELF\0/tmp/tmpx\0" + f"{venv}/tilelang/src/tl_templates/cuda".encode() + b"\0end")
        so.chmod(0o755)
        (tl / "cuda-binaries").mkdir()
        (tl / "cuda-binaries" / "abc.cubin").write_bytes(b"\x7fELFtl")
        (tl / "linux-aarch64" / ".staging" / "partial").mkdir(parents=True)
        (out / "tilelang" / name / "tmp").mkdir()
        (out / "tilelang" / name / "tmp" / "scratch.cu").write_text("x")


def merged_with_jit_kernels(tmp_path: Path, tool: object, versions: tuple[str, str]) -> tuple[int, Path]:
    out = tmp_path / "rec"
    venv = tmp_path / "venv"
    recorded_recipe(out, "a", "KEYA", venv)
    recorded_jit_kernels(out, "a", venv, versions[0])
    recorded_jit_kernels(out, "b", venv, versions[1])
    (out / "deepgemm" / "b" / "cache" / "sm120_gemm.0123abcd").rename(
        out / "deepgemm" / "b" / "cache" / "sm120_gemm.4567ef01")
    built = tmp_path / WHEEL
    built.write_bytes(b"w")
    return tool.merge(out, built, venv / "bin" / "python"), out / "cache"


def test_merge_ships_deepgemm_and_tilelang_kernels_without_paths(tmp_path: Path, tool: object) -> None:
    rc, cache = merged_with_jit_kernels(tmp_path, tool, (NVCC_134, NVCC_134))
    assert rc == 0
    dg = cache / "_deepgemm"
    assert sorted(p.name for p in (dg / "cache").iterdir()) == ["sm120_gemm.0123abcd", "sm120_gemm.4567ef01"]
    assert sorted(p.name for p in (dg / "cache" / "sm120_gemm.0123abcd").iterdir()) == [".committed", "kernel.cubin"]
    assert (dg / "nvcc_version.txt").read_text() == NVCC_134
    assert (dg / "nvcc").stat().st_mode & 0o111
    tl = cache / "_tilelang" / "0.1.12"
    so = tl / "linux-aarch64" / "kernels" / "KEY" / "executable.so"
    assert b"tilelang/src/tl_templates/cuda" in so.read_bytes()
    assert so.stat().st_mode & 0o111
    assert (tl / "cuda-binaries" / "abc.cubin").is_file()
    assert not (cache / "_tilelang" / "tmp").exists()
    assert not (tl / "linux-aarch64" / ".staging").exists()
    manifest = json.loads((cache / "manifest.json").read_text())
    assert manifest["deepgemm"] == {"kernels": 2, "nvcc_version": NVCC_134}
    assert manifest["tilelang"]["kernels"] == 1
    assert not tool.find_paths(cache, [str(tmp_path)])


def test_merge_refuses_deepgemm_kernels_from_two_nvcc_versions(tmp_path: Path, tool: object) -> None:
    rc, _ = merged_with_jit_kernels(tmp_path, tool, (NVCC_134, NVCC_135))
    assert rc == 1


def test_check_deepgemm_entry_without_commit_marker_fails(tmp_path: Path, tool: object) -> None:
    rc, cache = merged_with_jit_kernels(tmp_path, tool, (NVCC_134, NVCC_134))
    assert rc == 0
    (cache / "_deepgemm" / "cache" / "sm120_gemm.0123abcd" / ".committed").unlink()
    assert tool.check(cache) == 1


def test_check_incomplete_tilelang_kernel_fails(tmp_path: Path, tool: object) -> None:
    rc, cache = merged_with_jit_kernels(tmp_path, tool, (NVCC_134, NVCC_134))
    assert rc == 0
    next((cache / "_tilelang").rglob("params.pkl")).unlink()
    assert tool.check(cache) == 1


def test_base_env_drops_deepgemm_and_tilelang_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("TRITON_CACHE_DIR", "DG_JIT_CACHE_DIR", "TILELANG_CACHE_DIR"):
        monkeypatch.setenv(name, "/x")
    env = record_triton_cache.triton_cache_tool.base_env()
    assert not {"TRITON_CACHE_DIR", "DG_JIT_CACHE_DIR", "TILELANG_CACHE_DIR"} & set(env)


def test_merge_refuses_deepgemm_kernels_from_another_toolkit_than_the_wheel(tmp_path: Path, tool: object) -> None:
    # A recording run without tuned/env.sh: DeepGEMM found /usr/local/cuda (13.5) for a cu134 wheel.
    rc, _ = merged_with_jit_kernels(tmp_path, tool, (NVCC_135, NVCC_135))
    assert rc == 1


def test_wheel_nvcc_release_comes_from_the_toolkit_definition(tool: object) -> None:
    read = tool.wheel_nvcc_release
    assert read("vllm-0.35.0+gb10.cu134.202612200119-cp314-cp314-linux_aarch64.whl") == "13.4"
    assert read("vllm-0.35.0+rtx40.cu135.1-cp314-cp314-linux_x86_64.whl") == "13.5"
    assert read("vllm-0.35.0+gb10.cu999.1-cp314-cp314-linux_aarch64.whl") is None
    assert read("w.whl") is None


@pytest.mark.parametrize("name", ["w.whl", "vllm-0.35.0+gb10.cu999.1-cp314-cp314-linux_aarch64.whl"])
def test_merge_fails_before_copying_without_a_known_variant_and_toolkit(
        tmp_path: Path, tool: object, name: str, caplog: pytest.LogCaptureFixture) -> None:
    out = tmp_path / "rec"
    recorded_recipe(out, "a", "KEYA", tmp_path / "venv")
    built = tmp_path / name
    built.write_bytes(b"w")
    assert tool.merge(out, built, Path(sys.executable)) == 1
    assert not (out / "cache").exists()
    assert name in caplog.text
