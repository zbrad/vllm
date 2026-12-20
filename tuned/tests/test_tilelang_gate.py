"""Tests for vllm/ext/tilelang_gate.py and tuned/deepgemm_nvcc_stub.py (DeepGEMM and
TileLang run only the kernels a tuned wheel ships).

The last TileLang test compiles a real kernel on the GPU into one cache directory,
then loads it with the gate from that directory and fails it from an empty one.

Run from the repo root:
    python -m pytest tuned/tests/test_tilelang_gate.py
"""

from pathlib import Path
from shutil import copyfile, which
from subprocess import run
from sys import executable, modules
from types import ModuleType

import pytest

from vllm.ext.tilelang_gate import TilelangCompileBlocked, TilelangGate

REPO_ROOT = Path(__file__).resolve().parents[2]
STUB = REPO_ROOT / "tuned" / "deepgemm_nvcc_stub.py"


class FakeJITKernel:
    """Stands in for tilelang.jit.kernel.JITKernel: records how it was built."""

    def __init__(
        self,
        func: object = None,
        out_idx: object = None,
        execution_backend: str = "tvm_ffi",
        target: str = "auto",
        target_host: object = None,
        verbose: bool = False,
        pass_configs: object = None,
        from_database: bool = False,
        compile_flags: object = None,
    ) -> None:
        self.from_database = from_database


class FakePrimFunc:
    """A PrimFunc with a global_symbol attribute."""

    attrs = {"global_symbol": "mhc_post_tilelang"}


@pytest.fixture
def fake_tilelang(monkeypatch: pytest.MonkeyPatch) -> type:
    cls = type("JITKernel", (FakeJITKernel,), {})
    module = ModuleType("tilelang.jit.kernel")
    module.JITKernel = cls
    for name in ("tilelang", "tilelang.jit"):
        monkeypatch.setitem(modules, name, ModuleType(name))
    monkeypatch.setitem(modules, "tilelang.jit.kernel", module)
    monkeypatch.setattr(TilelangGate, "installed", False)
    return cls


def test_gate_blocks_a_compile_naming_the_kernel(fake_tilelang: type) -> None:
    assert TilelangGate.install()
    with pytest.raises(TilelangCompileBlocked, match="mhc_post_tilelang"):
        fake_tilelang(FakePrimFunc(), None, "tvm_ffi")


def test_gate_lets_disk_cache_loads_through(fake_tilelang: type) -> None:
    assert TilelangGate.install()
    positional = fake_tilelang(FakePrimFunc(), None, "tvm_ffi", "auto", None, False, None, True)
    assert positional.from_database
    assert fake_tilelang(FakePrimFunc(), from_database=True).from_database


def test_gate_installs_once(fake_tilelang: type) -> None:
    assert TilelangGate.install()
    wrapped = fake_tilelang.__init__
    assert TilelangGate.install()
    assert fake_tilelang.__init__ is wrapped


def test_stub_answers_the_recorded_version(tmp_path: Path) -> None:
    stub = tmp_path / "nvcc"
    copyfile(STUB, stub)
    stub.chmod(0o755)
    assert run([str(stub), "--version"], capture_output=True).returncode == 1
    version = "nvcc: NVIDIA\nCuda compilation tools, release 13.5, V13.5.37\n"
    (tmp_path / "nvcc_version.txt").write_text(version)
    done = run([str(stub), "--version"], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout == version


def test_stub_refuses_a_compile_naming_the_source(tmp_path: Path) -> None:
    stub = tmp_path / "nvcc"
    copyfile(STUB, stub)
    stub.chmod(0o755)
    source = tmp_path / "kernel.cu"
    source.write_text("sm120_fp8_fp4_gemm_1d1d_impl<128, 64>")
    done = run([str(stub), str(source), "--cubin", "-O3"], capture_output=True, text=True)
    assert done.returncode == 1
    assert "sm120_fp8_fp4_gemm_1d1d_impl<128, 64>" in done.stderr
    assert "DEEPGEMM_TILELANG_CACHE_ONLY" in done.stderr


TILELANG_PROGRAM = """
import sys
import torch
import tilelang
import tilelang.language as T
if sys.argv[1] == "gate":
    import importlib.util
    spec = importlib.util.spec_from_file_location("tilelang_gate", sys.argv[2])
    gate = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate)
    assert gate.TilelangGate.install()

@tilelang.jit
def add_one(n: int):
    @T.prim_func
    def kernel(x: T.Tensor((n,), "float32"), y: T.Tensor((n,), "float32")):
        with T.Kernel(T.ceildiv(n, 128), threads=128) as bx:
            for i in T.Parallel(128):
                y[bx * 128 + i] = x[bx * 128 + i] + 1.0
    return kernel

x = torch.arange(256, dtype=torch.float32, device="cuda")
y = torch.empty_like(x)
add_one(256)(x, y)
assert torch.equal(y, x + 1)
print("ran")
"""


def tilelang_run(cache: Path, mode: str) -> tuple[int, str]:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(cache.parent), "TILELANG_CACHE_DIR": str(cache),
           "TILELANG_TMP_DIR": str(cache.parent / "tmp")}
    gate = REPO_ROOT / "vllm" / "ext" / "tilelang_gate.py"
    done = run([executable, "-c", TILELANG_PROGRAM, mode, str(gate)], capture_output=True, text=True, env=env,
               cwd="/", timeout=600)
    return done.returncode, done.stdout + done.stderr


@pytest.mark.skipif(which("nvidia-smi") is None, reason="needs a GPU")
def test_gate_runs_a_cached_kernel_and_blocks_a_new_one(tmp_path: Path) -> None:
    pytest.importorskip("tilelang")
    rc, output = tilelang_run(tmp_path / "cache", "record")
    assert rc == 0 and "ran" in output, output
    rc, output = tilelang_run(tmp_path / "cache", "gate")
    assert rc == 0 and "ran" in output, output
    rc, output = tilelang_run(tmp_path / "empty", "gate")
    assert rc != 0 and "TilelangCompileBlocked" in output, output
