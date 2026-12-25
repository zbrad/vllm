"""MXFP8 linears default to Marlin when the tuned wheel blocks CuTe DSL compiles.

FlashInfer's MXFP8 linears quantize activations with a CuTe DSL kernel compiled at first use, which the CuTe DSL gate
blocks (vllm/model_executor/kernels/linear/__init__.py _get_linear_backend). Needs the installed build: the check runs
in a child process started from / with -I (the repo root on sys.path would import the source tree, which has no
compiled extensions), as tuned/tests/test_reshape_and_cache_flash.py does. Run from the repo root with the build
venv's python:
    python -m pytest tuned/tests/test_mxfp8_linear_default.py
"""

from json import dumps, loads
from subprocess import run
from sys import executable

from pytest import mark

CHILD = r"""
import json, sys
from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.ext.tuned_flags import TunedFlags
from vllm.model_executor.kernels.linear import _get_linear_backend

out = []
for blocked, kernel_config, quantization in json.loads(sys.argv[1]):
    TunedFlags.CUTEDSL_COMPILE_BLOCKED = blocked
    with set_current_vllm_config(VllmConfig(kernel_config=KernelConfig(**kernel_config))):
        out.append(_get_linear_backend(quantization=quantization))
print(json.dumps(out))
"""

CASES = [
    (True, {}, "mxfp8", "marlin"),
    (False, {}, "mxfp8", "auto"),
    (True, {}, "nvfp4_w4a4", "auto"),
    (True, {"linear_backend": "flashinfer_cutlass"}, "mxfp8", "flashinfer_cutlass"),
    (True, {"linear_backend_per_quant": {"mxfp8": "emulation"}}, "mxfp8", "emulation"),
]


class mxfp8_child:
    """The child's answers for CASES, computed once."""

    answers: list[str] | None = None

    @classmethod
    def get(cls) -> list[str]:
        if cls.answers is None:
            arg = dumps([[b, k, q] for b, k, q, _ in CASES])
            done = run([executable, "-I", "-c", CHILD, arg], capture_output=True, text=True, cwd="/", timeout=300)
            assert done.returncode == 0, done.stderr[-4000:]
            cls.answers = loads(done.stdout.strip().splitlines()[-1])
        return cls.answers


@mark.parametrize("index", range(len(CASES)))
def test_mxfp8_linear_default_follows_cutedsl_gate(index: int) -> None:
    blocked, kernel_config, quantization, expected = CASES[index]
    assert mxfp8_child.get()[index] == expected, (blocked, kernel_config, quantization)
