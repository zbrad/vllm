# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail any CuTe DSL kernel compile in this process (zbrad/vllm tuned-builds; no
upstream counterpart).

CuTe DSL (``cutlass.cute.compile``) compiles to PTX and runs ptxas inside the
process, and its result lives only in memory, so every start compiles again. A
tuned build that runs pre-built kernels only treats such a compile as an error:
with ``TunedFlags.CUTEDSL_COMPILE_BLOCKED`` the worker calls
``CutedslGate.install()`` before the model loads, which wraps
``cutlass.cute.compile`` so a call raises ``CutedslCompileBlocked`` naming the
kernel. The ``cute.compile[options]`` form keeps working, as in
vllm/utils/jit_monitor.py. Code that bound ``compile`` before install
(``from cutlass.cute import compile``) is not covered.

This blocks every CuTe DSL caller, not only the skinny GEMM: a model that
reaches any other CuTe DSL kernel fails to start under the flag. The skinny
GEMM's shipped units load without compiling (SkinnyGemmPrebuiltExt).
"""

import logging

logger = logging.getLogger(__name__)


class CutedslCompileBlocked(RuntimeError):
    """A CuTe DSL kernel would have been compiled at run time."""


class _BlockedCuteCompile:
    """Stands in for ``cutlass.cute.compile``; every call raises."""

    def __init__(self, inner: object) -> None:
        self._inner = inner

    def __getitem__(self, options: object) -> "_BlockedCuteCompile":
        return _BlockedCuteCompile(self._inner[options])  # type: ignore[index]

    def __call__(self, *args: object, **kwargs: object) -> object:
        kernel = args[0] if args else kwargs.get("function")
        name = getattr(kernel, "__name__", None) or type(kernel).__name__
        raise CutedslCompileBlocked(
            f"tuned build: CuTe DSL kernel {name} would be compiled at run time; "
            "this build runs pre-built kernels only "
            "(TunedFlags.CUTEDSL_COMPILE_BLOCKED)"
        )


class CutedslGate:
    """Installs the CuTe DSL compile block once per process."""

    installed: bool = False

    @classmethod
    def install(cls) -> bool:
        """Wrap ``cutlass.cute.compile``. Returns False when CuTe DSL is not
        installed (nothing could compile)."""
        if cls.installed:
            return True
        try:
            import cutlass.cute as cute
        except ImportError:
            return False
        cute.compile = _BlockedCuteCompile(cute.compile)
        cls.installed = True
        logger.info("Tuned build: CuTe DSL kernel compiles are blocked in this process.")
        return True
