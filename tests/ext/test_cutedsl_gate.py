# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The CuTe DSL compile block (CutedslGate) and the pre-built loader under the flag.

A stand-in ``cutlass.cute`` module is used, so neither CuTe DSL nor a GPU is needed.
"""

import sys
import types
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from vllm.ext import cutedsl_gate
from vllm.ext.cutedsl_gate import CutedslCompileBlocked, CutedslGate
from vllm.ext.model_executor.kernels.linear.skinny_gemm_prebuilt_ext import (
    SkinnyGemmPrebuiltExt,
)
from vllm.ext.tuned_flags import TunedFlags
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
)


class _Compile:
    """Records calls; supports the ``compile[options]`` form."""

    def __init__(self) -> None:
        self.calls = 0

    def __getitem__(self, options: object) -> "_Compile":
        return self

    def __call__(self, *args: object, **kwargs: object) -> str:
        self.calls += 1
        return "compiled"


class MyKernel:
    """A kernel object, named in the error."""


@pytest.fixture
def fake_cute(monkeypatch: pytest.MonkeyPatch) -> Iterator[types.ModuleType]:
    cutlass = types.ModuleType("cutlass")
    cute = types.ModuleType("cutlass.cute")
    cute.compile = _Compile()
    cutlass.cute = cute
    monkeypatch.setitem(sys.modules, "cutlass", cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute)
    monkeypatch.setattr(CutedslGate, "installed", False)
    yield cute


def test_install_blocks_compile_naming_the_kernel(fake_cute: types.ModuleType) -> None:
    inner = fake_cute.compile
    assert CutedslGate.install()
    with pytest.raises(CutedslCompileBlocked, match="CuTe DSL kernel MyKernel"):
        fake_cute.compile(MyKernel(), 1, 2)
    with pytest.raises(CutedslCompileBlocked):
        fake_cute.compile["--opt"](MyKernel())
    assert inner.calls == 0


def test_install_is_idempotent(fake_cute: types.ModuleType) -> None:
    assert CutedslGate.install()
    wrapped = fake_cute.compile
    assert CutedslGate.install()
    assert fake_cute.compile is wrapped


def test_install_without_cutedsl_returns_false(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "cutlass", None)
    monkeypatch.setattr(CutedslGate, "installed", False)
    assert not CutedslGate.install()


def test_stub_does_not_block() -> None:
    assert TunedFlags.CUTEDSL_COMPILE_BLOCKED is False
    assert cutedsl_gate.CutedslGate.installed is False


def test_load_missing_unit_raises_under_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(SkinnyGemmPrebuiltExt, "PREBUILT_DIR", tmp_path)
    monkeypatch.setattr(TunedFlags, "CUTEDSL_COMPILE_BLOCKED", True)
    config = SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=4096)
    name = SkinnyGemmPrebuiltExt.unit_name(torch.bfloat16, config, False, True)
    with pytest.raises(CutedslCompileBlocked, match=name):
        SkinnyGemmPrebuiltExt.load(torch.bfloat16, config, False, True)
