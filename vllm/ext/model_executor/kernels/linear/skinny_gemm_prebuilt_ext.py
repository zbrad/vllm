# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tuned-builds extension for cute_dsl/skinny_gemm.py: load the skinny GEMM's
CuTe DSL kernels pre-built instead of compiling them in every process.

Upstream compiles each ``(dtype, config, has_residual)`` unit with
``cute.compile`` during warmup. The result lives in memory only, so every start
runs the CuTe DSL compiler and ptxas again: 14 units and about 3.4 s on a
Nemotron-3-Super NVFP4 start on gb10. ``tuned/package.sh`` exports the units
listed in ``tuned/cutedsl_units/`` with ``export_to_c``, links each into a
shared object in ``PREBUILT_DIR`` and checks it holds SASS only, no PTX. This
class names a unit and loads its shared object with
``cute.runtime.load_module``. A unit that is not shipped is compiled as before.

Measured on gb10 (2026-11-23, Nemotron-3-Super NVFP4, median time per output
token at 1, 2 and 4 requests; three compiled-kernel control runs gave
58.86-59.12, 69.40-71.12 and 86.03-86.87 ms): two runs with loaded units gave
58.87/70.63/88.11 and 58.72/70.71/84.50 ms, so no difference beyond run-to-run
noise; engine init was about 3 s shorter. Kept out of the upstream file so merges stay
conflict-free; skinny_gemm.py only calls ``SkinnyGemmPrebuiltExt.load``.
"""

import logging
import re
import subprocess
from pathlib import Path
from typing import Any

from torch import bfloat16 as torch_bfloat16
from torch import dtype as torch_dtype
from torch import float16 as torch_float16

from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
)

logger = logging.getLogger(__name__)


class SkinnyGemmPrebuiltExt:
    """Names, exports and loads pre-built skinny GEMM compile units."""

    # Shipped shared objects, one per unit, named <unit name>.so.
    PREBUILT_DIR: Path = Path(__file__).with_name("skinny_gemm_prebuilt")

    _DTYPES: dict[str, torch_dtype] = {
        "bfloat16": torch_bfloat16,
        "float16": torch_float16,
    }
    _NAME_RE: re.Pattern[str] = re.compile(
        r"skinny_(bfloat16|float16)_r(\d+)_b(\d+)_o(\d+)_u(\d+)_v(\d+)_k(\d+)"
        r"_res([01])_pdl([01])"
    )

    @classmethod
    def unit_name(
        cls,
        dtype: torch_dtype,
        config: SkinnyGemmConfig,
        has_residual: bool,
        use_pdl: bool,
    ) -> str:
        """C identifier for one compile unit; also its file name without .so.

        Encodes every input of ``ShapeDynamicSkinnyGemm._compile`` that changes
        the kernel. A dynamic K is written as k0.
        """
        dtype_name = str(dtype).removeprefix("torch.")
        if dtype_name not in cls._DTYPES:
            raise ValueError(f"skinny GEMM has no {dtype} kernel")
        static_k = config.static_k if config.static_k is not None else 0
        return (
            f"skinny_{dtype_name}_r{config.num_rows}_b{config.block_size}"
            f"_o{config.outputs_per_block}_u{config.k_unroll}"
            f"_v{config.vector_width}_k{static_k}"
            f"_res{int(has_residual)}_pdl{int(use_pdl)}"
        )

    @classmethod
    def parse_unit_name(
        cls, name: str
    ) -> tuple[torch_dtype, SkinnyGemmConfig, bool, bool]:
        """Inverse of ``unit_name``: (dtype, config, has_residual, use_pdl)."""
        match = cls._NAME_RE.fullmatch(name)
        if match is None:
            raise ValueError(f"not a skinny GEMM unit name: {name!r}")
        dtype, rows, block, outputs, unroll, vector, k, res, pdl = match.groups()
        config = SkinnyGemmConfig(
            int(rows),
            int(block),
            int(outputs),
            k_unroll=int(unroll),
            vector_width=int(vector),
            static_k=int(k) or None,
        )
        return cls._DTYPES[dtype], config, res == "1", pdl == "1"

    @classmethod
    def load(
        cls,
        dtype: torch_dtype,
        config: SkinnyGemmConfig,
        has_residual: bool,
        use_pdl: bool,
    ) -> Any | None:
        """Return the shipped kernel for this unit, or None if it is not shipped.

        A unit that is not shipped is logged with its name, which is the line
        to add to a ``tuned/cutedsl_units/`` list. Under
        ``TunedFlags.CUTEDSL_COMPILE_BLOCKED`` it raises instead, naming it.
        """
        name = cls.unit_name(dtype, config, has_residual, use_pdl)
        path = cls.PREBUILT_DIR / f"{name}.so"
        if not path.is_file():
            from vllm.ext.tuned_flags import TunedFlags

            if TunedFlags.CUTEDSL_COMPILE_BLOCKED:
                from vllm.ext.cutedsl_gate import CutedslCompileBlocked

                raise CutedslCompileBlocked(
                    f"tuned build: skinny GEMM unit {name} is not pre-built in this "
                    "wheel and would be compiled at run time "
                    "(TunedFlags.CUTEDSL_COMPILE_BLOCKED); add it to a "
                    "tuned/cutedsl_units/ list and repackage"
                )
            logger.info("Skinny GEMM unit %s is not pre-built; compiling it.", name)
            return None
        import cutlass.cute as cute

        module = cute.runtime.load_module(str(path), enable_tvm_ffi=True)
        return getattr(module, name)

    @classmethod
    def export(cls, compiled: Any, name: str, out_dir: Path) -> Path:
        """Write a compiled unit to ``out_dir/<name>.so``; returns that path.

        ``compiled`` is what ``cute.compile`` returned for the unit (compiled
        with ``--enable-tvm-ffi``). Its object file is linked with gcc against
        the CuTe DSL and TVM-FFI runtime libraries, then removed.
        """
        import cutlass.cute as cute

        out_dir.mkdir(parents=True, exist_ok=True)
        obj = out_dir / f"{name}.o"
        lib = out_dir / f"{name}.so"
        compiled.export_to_c(str(obj), function_name=name)
        runtime_libs = cute.runtime.find_runtime_libraries(enable_tvm_ffi=True)
        subprocess.run(
            ["gcc", "-shared", "-o", str(lib), str(obj), *runtime_libs], check=True
        )
        obj.unlink()
        return lib
