# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pre-built skinny GEMM units (SkinnyGemmPrebuiltExt): names and the load path."""

from pathlib import Path

import pytest
import torch

from vllm.ext.model_executor.kernels.linear.skinny_gemm_prebuilt_ext import (
    SkinnyGemmPrebuiltExt,
)
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
)

UNITS = [
    (torch.bfloat16, SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=4096), False),
    (torch.bfloat16, SkinnyGemmConfig(4, 256, 1, k_unroll=2), True),
    (torch.float16, SkinnyGemmConfig(2, 32, 2, k_unroll=4, vector_width=4), False),
]


@pytest.mark.parametrize("dtype,config,has_residual", UNITS)
@pytest.mark.parametrize("use_pdl", [False, True])
def test_unit_name_round_trips(
    dtype: torch.dtype, config: SkinnyGemmConfig, has_residual: bool, use_pdl: bool
) -> None:
    name = SkinnyGemmPrebuiltExt.unit_name(dtype, config, has_residual, use_pdl)
    assert name.isidentifier()
    assert SkinnyGemmPrebuiltExt.parse_unit_name(name) == (
        dtype,
        config,
        has_residual,
        use_pdl,
    )


def test_unit_name_matches_recorded_form() -> None:
    config = SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=4096)
    name = SkinnyGemmPrebuiltExt.unit_name(torch.bfloat16, config, False, True)
    assert name == "skinny_bfloat16_r1_b128_o1_u1_v2_k4096_res0_pdl1"


def test_parse_unit_name_rejects_other_names() -> None:
    with pytest.raises(ValueError):
        SkinnyGemmPrebuiltExt.parse_unit_name("skinny_bfloat16_r1_b128")


def test_unit_name_rejects_unsupported_dtype() -> None:
    with pytest.raises(ValueError):
        SkinnyGemmPrebuiltExt.unit_name(
            torch.float32, SkinnyGemmConfig(1, 32, 1), False, False
        )


def test_load_returns_none_when_not_shipped(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(SkinnyGemmPrebuiltExt, "PREBUILT_DIR", tmp_path)
    config = SkinnyGemmConfig(1, 32, 1)
    assert SkinnyGemmPrebuiltExt.load(torch.bfloat16, config, False, False) is None
