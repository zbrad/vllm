# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""tuned-builds extension: load keyed CuTe DSL executors pre-built instead of
compiling them in every process.

Several kernels compile one CuTe DSL executor per compile key, with
``cute.compile`` (and ptxas), and keep it in memory only: every
``VllmCuTeDSLJitKernel`` (model_executor/warmup/jit_warmup_cutedsl_helper.py;
DeepSeek-V4's indexer and sparse-attention kernels among them) and the
low-latency bf16 router GEMM (``LLBf16Gemm``, cute_dsl/ll_bf16.py). Each such
compile method calls ``load`` first. A unit is written as a list line,
``jit {"init": ..., "kernel": "<module>:<qualname>", "key": ..., "method": ...}``
(the kernel's constructor arguments, its class, the compile key and the compile
method), which ``tuned/export_cutedsl_kernels.py`` turns back into a call at
package time, capturing what ``cute.compile`` returns and exporting it to
``PREBUILT_DIR/<unit>.so``. At run time ``load`` returns that shared object's
function. A unit that is not shipped is compiled as before and logged with its
list line; under ``TunedFlags.CUTEDSL_COMPILE_BLOCKED`` it raises instead.
Compile sites without the hook are not covered (the CuTe DSL gate still blocks
them under the flag).

Values the JSON form covers: None, bool, int, float, str, torch.dtype, cutlass
numeric types, Enum members, tuples and lists, and dataclasses of these. A key
with any other field cannot be pre-built and is logged as such. Kept out of the
upstream files so merges stay conflict-free; they only call ``load``.
"""

import dataclasses
import enum
import hashlib
import importlib
import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class CutedslJitPrebuiltExt:
    """Encodes, names, exports and loads pre-built CuTe DSL JIT executors."""

    # Shipped shared objects, one per unit, named <unit name>.so.
    PREBUILT_DIR: Path = Path(__file__).with_name("cutedsl_jit_prebuilt")
    LINE_PREFIX: str = "jit "

    @classmethod
    def _encode(cls, value: Any) -> Any:
        """JSON form of one key field; raises TypeError if it has none."""
        import torch

        if value is None or isinstance(value, (bool, int, float, str)):
            return value
        if isinstance(value, torch.dtype):
            return {"torch.dtype": str(value).removeprefix("torch.")}
        if isinstance(value, enum.Enum):
            return {"enum": cls._path(type(value)), "name": value.name}
        if isinstance(value, (tuple, list)):
            return {type(value).__name__: [cls._encode(v) for v in value]}
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return {
                "dataclass": cls._path(type(value)),
                "fields": {
                    f.name: cls._encode(getattr(value, f.name))
                    for f in dataclasses.fields(value)
                },
            }
        if isinstance(value, type):
            import cutlass

            if issubclass(value, cutlass.Numeric):
                if getattr(cutlass, value.__name__, None) is not value:
                    raise TypeError(f"cutlass type {value!r} is not cutlass.{value.__name__}")
                return {"cutlass": value.__name__}
        raise TypeError(f"no JSON form for {type(value).__name__} {value!r}")

    @classmethod
    def _decode(cls, value: Any) -> Any:
        """Inverse of ``_encode``."""
        if not isinstance(value, dict):
            return value
        if "torch.dtype" in value:
            import torch

            return getattr(torch, value["torch.dtype"])
        if "cutlass" in value:
            import cutlass

            return getattr(cutlass, value["cutlass"])
        if "enum" in value:
            return cls._resolve(value["enum"])[value["name"]]
        if "tuple" in value:
            return tuple(cls._decode(v) for v in value["tuple"])
        if "list" in value:
            return [cls._decode(v) for v in value["list"]]
        if "dataclass" in value:
            fields = {k: cls._decode(v) for k, v in value["fields"].items()}
            return cls._resolve(value["dataclass"])(**fields)
        raise ValueError(f"unknown encoded value {value!r}")

    @staticmethod
    def _path(obj: type) -> str:
        return f"{obj.__module__}:{obj.__qualname__}"

    @staticmethod
    def _resolve(path: str) -> Any:
        module, _, qualname = path.partition(":")
        obj: Any = importlib.import_module(module)
        for part in qualname.split("."):
            obj = getattr(obj, part)
        return obj

    @classmethod
    def unit_line(
        cls,
        kernel_type: type,
        compile_key: Any,
        method: str = "compile",
        init: dict[str, Any] | None = None,
    ) -> str:
        """List line for one unit; raises TypeError if a value has no JSON form."""
        record = {
            "init": {k: cls._encode(v) for k, v in (init or {}).items()},
            "kernel": cls._path(kernel_type),
            "key": cls._encode(compile_key),
            "method": method,
        }
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
        return cls.LINE_PREFIX + encoded

    @classmethod
    def unit_name(cls, line: str) -> str:
        """C identifier for the unit a list line describes; also its file name without .so."""
        record = json.loads(line.removeprefix(cls.LINE_PREFIX))
        short = re.sub(r"\W", "_", record["kernel"].rsplit(":", 1)[-1])
        digest = hashlib.sha256(line.encode()).hexdigest()[:16]
        return f"jit_{short}_{digest}"

    @classmethod
    def parse_line(cls, line: str) -> tuple[type, str, dict[str, Any], Any]:
        """(kernel type, compile method, constructor arguments, compile key)."""
        if not line.startswith(cls.LINE_PREFIX):
            raise ValueError(f"not a CuTe DSL JIT unit line: {line!r}")
        record = json.loads(line.removeprefix(cls.LINE_PREFIX))
        init = {k: cls._decode(v) for k, v in record["init"].items()}
        return (
            cls._resolve(record["kernel"]),
            record["method"],
            init,
            cls._decode(record["key"]),
        )

    @classmethod
    def load(
        cls,
        kernel: Any,
        compile_key: Any,
        method: str = "compile",
        init: dict[str, Any] | None = None,
    ) -> Any | None:
        """Return the shipped executor for this unit, or None if it is not shipped.

        ``kernel`` is the object whose ``method(compile_key)`` compiles the unit;
        ``init`` holds the constructor arguments that change what it compiles.
        A unit that is not shipped is logged with its list line, the line to add
        to a ``tuned/cutedsl_units/`` list. Under
        ``TunedFlags.CUTEDSL_COMPILE_BLOCKED`` it raises instead, naming it.
        """
        try:
            line = cls.unit_line(type(kernel), compile_key, method, init)
        except TypeError as exc:
            line, reason = None, str(exc)
        if line is not None:
            name = cls.unit_name(line)
            path = cls.PREBUILT_DIR / f"{name}.so"
            if path.is_file():
                import cutlass.cute as cute

                module = cute.runtime.load_module(str(path), enable_tvm_ffi=True)
                return getattr(module, name)
        from vllm.ext.tuned_flags import TunedFlags

        what = f"CuTe DSL unit {type(kernel).__qualname__}.{method}({compile_key!r})"
        if TunedFlags.CUTEDSL_COMPILE_BLOCKED:
            from vllm.ext.cutedsl_gate import CutedslCompileBlocked

            hint = (
                f"add this line to a tuned/cutedsl_units/ list and repackage: {line}"
                if line is not None
                else f"it cannot be pre-built ({reason})"
            )
            raise CutedslCompileBlocked(
                f"tuned build: {what} is not pre-built in this wheel and would be "
                f"compiled at run time (TunedFlags.CUTEDSL_COMPILE_BLOCKED); {hint}"
            )
        if line is None:
            logger.info("%s cannot be pre-built (%s); compiling it.", what, reason)
        else:
            logger.info("%s is not pre-built; compiling it. List line: %s", what, line)
        return None

    @classmethod
    def export(cls, compiled: Any, name: str, out_dir: Path) -> Path:
        """Write a compiled executor to ``out_dir/<name>.so``; returns that path.

        ``compiled`` is what ``cute.compile`` returned (compiled with
        ``--enable-tvm-ffi``). Its object file is linked with gcc against the
        CuTe DSL and TVM-FFI runtime libraries, then removed.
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
