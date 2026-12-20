# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fail any TileLang kernel compile in this process (zbrad/vllm tuned-builds; no
upstream counterpart).

TileLang lowers a kernel and compiles it with nvcc on a cache miss. With
``TunedFlags.DEEPGEMM_TILELANG_CACHE_ONLY`` the wheel points TILELANG_CACHE_DIR at
the kernels it ships (vllm/tuned_triton_cache/_tilelang, recorded with
tuned/record_triton_cache.py), and the worker calls ``TilelangGate.install()``
before the model loads. Every TileLang compile, whether through ``@tilelang.jit``
or ``tilelang.compile``, ends in ``JITKernel(...)``; a disk-cache hit builds it with
``from_database=True`` (tilelang/cache/kernel_cache.py), a compile without. The
gate wraps ``JITKernel.__init__`` so the second raises ``TilelangCompileBlocked``
naming the kernel, at the same point vllm/utils/jit_monitor.py watches.
"""

import functools
import logging

logger = logging.getLogger(__name__)

# JITKernel.__init__(self, func, out_idx, execution_backend, target, target_host,
# verbose, pass_configs, from_database, ...) in tilelang 0.1.12: index 7 after self.
_FROM_DATABASE_INDEX = 7


class TilelangCompileBlocked(RuntimeError):
    """A TileLang kernel would have been compiled at run time."""


class TilelangGate:
    """Installs the TileLang compile block once per process."""

    installed: bool = False

    @staticmethod
    def kernel_name(func: object) -> str:
        """The PrimFunc's global symbol, else its type name."""
        attrs = getattr(func, "attrs", None)
        try:
            name = attrs["global_symbol"] if attrs is not None else None
        except (KeyError, TypeError):
            name = None
        return str(name) if name else type(func).__name__

    @classmethod
    def install(cls) -> bool:
        """Wrap ``tilelang.jit.kernel.JITKernel.__init__``. Returns False when
        TileLang is not installed (nothing could compile)."""
        if cls.installed:
            return True
        try:
            from tilelang.jit.kernel import JITKernel
        except ImportError:
            return False
        original = JITKernel.__init__

        @functools.wraps(original)
        def init(self: object, *args: object, **kwargs: object) -> None:
            if len(args) > _FROM_DATABASE_INDEX:
                from_database = args[_FROM_DATABASE_INDEX]
            else:
                from_database = kwargs.get("from_database", False)
            if not from_database:
                func = args[0] if args else kwargs.get("func")
                raise TilelangCompileBlocked(
                    f"tuned build: TileLang kernel {cls.kernel_name(func)} would be "
                    "compiled at run time; this build runs the TileLang kernels it "
                    "ships only (TunedFlags.DEEPGEMM_TILELANG_CACHE_ONLY)"
                )
            original(self, *args, **kwargs)

        JITKernel.__init__ = init
        cls.installed = True
        logger.info(
            "Tuned build: TileLang kernel compiles are blocked in this process."
        )
        return True
