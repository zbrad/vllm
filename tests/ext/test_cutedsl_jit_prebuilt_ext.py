# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-built VllmCuTeDSLJitKernel units (CutedslJitPrebuiltExt): key lines and the load path."""

import enum
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from vllm.ext.cutedsl_gate import CutedslCompileBlocked
from vllm.ext.model_executor.warmup.cutedsl_jit_prebuilt_ext import (
    CutedslJitPrebuiltExt,
)
from vllm.ext.tuned_flags import TunedFlags

cutlass = pytest.importorskip("cutlass")


class Mode(enum.Enum):
    FAST = 1
    EXACT = 2


@dataclass(frozen=True)
class Inner:
    block: tuple[int, ...]
    mode: Mode


class FakeKernel:
    """Stands in for a VllmCuTeDSLJitKernel subclass."""

    @dataclass(frozen=True)
    class CompileKey:
        head_dim: int
        scale: float
        overlap: bool
        name: str | None
        dtype: torch.dtype
        cos_sin_dtype: type
        inner: Inner


KEY = FakeKernel.CompileKey(
    head_dim=128,
    scale=448.0,
    overlap=True,
    name=None,
    dtype=torch.bfloat16,
    cos_sin_dtype=cutlass.Float32,
    inner=Inner(block=(64, 2), mode=Mode.EXACT),
)


def test_unit_line_round_trips() -> None:
    init = {"prefetch": True}
    line = CutedslJitPrebuiltExt.unit_line(FakeKernel, KEY, "_compile_fast", init)
    assert line.startswith("jit {")
    assert CutedslJitPrebuiltExt.parse_line(line) == (FakeKernel, "_compile_fast", init, KEY)
    assert CutedslJitPrebuiltExt.unit_line(FakeKernel, KEY, "_compile_fast", init) == line
    assert line != CutedslJitPrebuiltExt.unit_line(FakeKernel, KEY)


def test_unit_name_is_identifier_and_differs_per_key() -> None:
    line = CutedslJitPrebuiltExt.unit_line(FakeKernel, KEY)
    other = CutedslJitPrebuiltExt.unit_line(
        FakeKernel,
        FakeKernel.CompileKey(**{**KEY.__dict__, "head_dim": 64}),
    )
    name = CutedslJitPrebuiltExt.unit_name(line)
    assert name.isidentifier() and name.startswith("jit_FakeKernel_")
    assert name != CutedslJitPrebuiltExt.unit_name(other)


def test_unit_line_rejects_unencodable_field() -> None:
    with pytest.raises(TypeError):
        CutedslJitPrebuiltExt.unit_line(FakeKernel, (object(),))


def test_load_returns_none_when_not_shipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(CutedslJitPrebuiltExt, "PREBUILT_DIR", tmp_path)
    assert CutedslJitPrebuiltExt.load(FakeKernel(), KEY) is None
    assert CutedslJitPrebuiltExt.load(FakeKernel(), (object(),)) is None


def test_load_missing_unit_raises_under_flag(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(CutedslJitPrebuiltExt, "PREBUILT_DIR", tmp_path)
    monkeypatch.setattr(TunedFlags, "CUTEDSL_COMPILE_BLOCKED", True)
    line = CutedslJitPrebuiltExt.unit_line(FakeKernel, KEY)
    with pytest.raises(CutedslCompileBlocked, match="add this line") as info:
        CutedslJitPrebuiltExt.load(FakeKernel(), KEY)
    assert line in str(info.value)
    with pytest.raises(CutedslCompileBlocked, match="cannot be pre-built"):
        CutedslJitPrebuiltExt.load(FakeKernel(), (object(),))
