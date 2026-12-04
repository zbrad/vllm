"""Tests for vllm/ext/triton_gate.py (Triton runs only from the shipped cache).

The cache tests write a cache with Triton's own FileCacheManager, the way a
recording run does, then read it through TritonCacheOnlyManager. The last test
compiles a real kernel on the GPU: recorded in one directory, moved, then run
with the gate from the new place and from an empty one.

Run from the repo root:
    python -m pytest tuned/tests/test_triton_gate.py
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from triton.runtime.cache import FileCacheManager

from vllm.ext.triton_gate import (
    LAUNCHER_DIR_NAME,
    TritonBuildBlocked,
    TritonCacheOnlyManager,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
KEY = "TESTKEY"


class recorded_cache:
    """A cache written by Triton's own manager under `root`, one kernel group."""

    def __init__(self, root: Path) -> None:
        self.root = root
        os.environ["TRITON_CACHE_DIR"] = str(root)
        stock = FileCacheManager(KEY)
        group = {
            "k.cubin": stock.put(b"\x7fELF", "k.cubin"),
            "k.json": stock.put(json.dumps({"name": "k"}), "k.json", binary=False),
        }
        stock.put_group("k.json", group)


@pytest.fixture
def cache_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Restore TRITON_CACHE_DIR after each test."""
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)


def test_get_group_moved_cache_reads_children_from_new_place(
    tmp_path: Path, cache_env: None
) -> None:
    recorded_cache(tmp_path / "recorded")
    moved = tmp_path / "shipped"
    shutil.move(tmp_path / "recorded", moved)
    os.environ["TRITON_CACHE_DIR"] = str(moved)
    group = TritonCacheOnlyManager(KEY).get_group("k.json")
    assert group == {
        "k.cubin": str(moved / KEY / "k.cubin"),
        "k.json": str(moved / KEY / "k.json"),
    }


def test_get_group_recording_dir_still_present_is_not_used(
    tmp_path: Path, cache_env: None
) -> None:
    recorded_cache(tmp_path / "recorded")
    shutil.copytree(tmp_path / "recorded", tmp_path / "shipped")
    os.environ["TRITON_CACHE_DIR"] = str(tmp_path / "shipped")
    group = TritonCacheOnlyManager(KEY).get_group("k.json")
    assert group is not None
    assert all(p.startswith(str(tmp_path / "shipped")) for p in group.values())


def test_get_group_missing_child_is_a_miss(tmp_path: Path, cache_env: None) -> None:
    recorded_cache(tmp_path)
    (tmp_path / KEY / "k.cubin").unlink()
    assert TritonCacheOnlyManager(KEY).get_group("k.json") is None


def test_miss_creates_nothing_on_disk(tmp_path: Path, cache_env: None) -> None:
    os.environ["TRITON_CACHE_DIR"] = str(tmp_path)
    manager = TritonCacheOnlyManager("NOSUCHKEY")
    assert manager.get_group("k.json") is None
    assert manager.get_file("k.cubin") is None
    assert list(tmp_path.iterdir()) == []


def test_put_raises_naming_the_artifact(tmp_path: Path, cache_env: None) -> None:
    os.environ["TRITON_CACHE_DIR"] = str(tmp_path)
    manager = TritonCacheOnlyManager("NOSUCHKEY")
    with pytest.raises(TritonBuildBlocked, match="k.cubin"):
        manager.put(b"\x7fELF", "k.cubin")
    with pytest.raises(TritonBuildBlocked, match="__grp__k.json"):
        manager.put_group("k.json", {})
    assert list(tmp_path.iterdir()) == []


def test_get_file_launcher_falls_back_to_shipped_copy(
    tmp_path: Path, cache_env: None
) -> None:
    os.environ["TRITON_CACHE_DIR"] = str(tmp_path)
    name = "cuda_utils.cpython-314-aarch64-linux-gnu.so"
    (tmp_path / LAUNCHER_DIR_NAME).mkdir()
    (tmp_path / LAUNCHER_DIR_NAME / name).write_bytes(b"\x7fELF")
    manager = TritonCacheOnlyManager("OTHERVENVKEY")
    assert manager.get_file(name) == str(tmp_path / LAUNCHER_DIR_NAME / name)
    assert manager.get_file("other.so") is None


def test_env_override_sets_both_variables_only_by_default() -> None:
    text = (REPO_ROOT / "vllm" / "env_override.py").read_text()
    block = text[text.index("if _TunedFlags.TRITON_CACHE_ONLY:") :]
    assert 'os.environ.setdefault(\n        "TRITON_CACHE_DIR",' in block
    assert '"tuned_triton_cache"' in block
    assert (
        '"TRITON_CACHE_MANAGER", "vllm.ext.triton_gate:TritonCacheOnlyManager"'
        in block
    )
    assert 'os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")' in block
    assert '"TRITON_PTXAS_BLACKWELL_PATH", os.path.join(_triton_bin, "ptxas-blackwell")' in block
    assert 'os.environ.setdefault("TRITON_PTXAS_PATH", os.path.join(_triton_bin, "ptxas"))' in block


_KERNEL_SCRIPT = """
import torch, triton, triton.language as tl

@triton.jit
def add_one(x_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    tl.store(x_ptr + offs, tl.load(x_ptr + offs, mask=mask) + 1, mask=mask)

x = torch.zeros(100, device="cuda")
add_one[(1,)](x, 100, BLOCK=128)
torch.cuda.synchronize()
assert float(x.sum()) == 100.0
print("ran")
"""


def _run_kernel(cache_dir: Path, manager: str, tmp_path: Path) -> subprocess.CompletedProcess:
    script = tmp_path / "kernel.py"
    script.write_text(_KERNEL_SCRIPT)
    env = dict(
        os.environ,
        TRITON_CACHE_DIR=str(cache_dir),
        TRITON_CACHE_MANAGER=manager,
        PYTHONPATH=str(REPO_ROOT),
    )
    return subprocess.run(
        [sys.executable, str(script)],
        env=env,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )


@pytest.mark.skipif(
    subprocess.run(
        [sys.executable, "-c", "import torch,sys; sys.exit(not torch.cuda.is_available())"],
        capture_output=True,
    ).returncode
    != 0,
    reason="needs a CUDA GPU",
)
def test_real_kernel_moved_cache_runs_and_empty_cache_fails(tmp_path: Path) -> None:
    recorded = tmp_path / "recorded"
    stock = "triton.runtime.cache:FileCacheManager"
    gate = "vllm.ext.triton_gate:TritonCacheOnlyManager"
    first = _run_kernel(recorded, stock, tmp_path)
    assert first.returncode == 0, first.stderr
    launchers = recorded / LAUNCHER_DIR_NAME
    launchers.mkdir()
    # Only the unkeyed copy is left, as in a venv at another path.
    for so in recorded.glob("*/cuda_utils.*"):
        shutil.move(so, launchers / so.name)
    assert list(launchers.iterdir()), "the recording built no cuda_utils launcher"
    shipped = tmp_path / "shipped"
    shutil.move(recorded, shipped)
    files_before = sorted(p.relative_to(shipped) for p in shipped.rglob("*"))

    moved = _run_kernel(shipped, gate, tmp_path)
    assert moved.returncode == 0, moved.stderr
    assert "ran" in moved.stdout
    assert sorted(p.relative_to(shipped) for p in shipped.rglob("*")) == files_before

    empty = tmp_path / "empty"
    empty.mkdir()
    blocked = _run_kernel(empty, gate, tmp_path)
    assert blocked.returncode != 0
    assert "TritonBuildBlocked" in blocked.stderr
    assert list(empty.iterdir()) == []
