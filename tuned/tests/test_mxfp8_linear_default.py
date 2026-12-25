"""MXFP8 linears default to Marlin when the tuned wheel blocks CuTe DSL compiles.

FlashInfer's MXFP8 linears quantize activations with a CuTe DSL kernel compiled at first use, which the CuTe DSL gate
blocks (vllm/model_executor/kernels/linear/__init__.py _get_linear_backend). Run from the repo root:
    python -m pytest tuned/tests/test_mxfp8_linear_default.py
"""

from pytest import MonkeyPatch, mark

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.ext.tuned_flags import TunedFlags
from vllm.model_executor.kernels.linear import _get_linear_backend


@mark.parametrize(
    ("blocked", "kernel_config", "quantization", "expected"),
    [
        (True, {}, "mxfp8", "marlin"),
        (False, {}, "mxfp8", "auto"),
        (True, {}, "nvfp4_w4a4", "auto"),
        (True, {"linear_backend": "flashinfer_cutlass"}, "mxfp8", "flashinfer_cutlass"),
        (True, {"linear_backend_per_quant": {"mxfp8": "emulation"}}, "mxfp8", "emulation"),
    ],
)
def test_mxfp8_linear_default_follows_cutedsl_gate(
    monkeypatch: MonkeyPatch, blocked: bool, kernel_config: dict, quantization: str, expected: str
) -> None:
    monkeypatch.setattr(TunedFlags, "CUTEDSL_COMPILE_BLOCKED", blocked)
    with set_current_vllm_config(VllmConfig(kernel_config=KernelConfig(**kernel_config))):
        assert _get_linear_backend(quantization=quantization) == expected
