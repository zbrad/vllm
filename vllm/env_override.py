# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E402
import importlib.util
import os
import tempfile


def _get_torch_root():
    """Locate the installed torch package without importing it."""
    spec = importlib.util.find_spec("torch")
    if not spec:
        return None
    if spec.origin:
        return os.path.dirname(spec.origin)
    if spec.submodule_search_locations:
        return spec.submodule_search_locations[0]
    return None


def _get_torch_version_attr(attr):
    """Read an attribute of torch.version without importing torch.

    PyTorch version must not be determined by importing directly
    because it will trigger the CUDA initialization, losing the
    chance to set the LD_LIBRARY_PATH beforehand.
    """
    try:
        torch_root = _get_torch_root()
        if not torch_root:
            return None
        version_path = os.path.join(torch_root, "version.py")
        if not os.path.exists(version_path):
            return None
        # Load the version module without importing torch
        ver_spec = importlib.util.spec_from_file_location("torch.version", version_path)
        if not ver_spec or not ver_spec.loader:
            return None
        module = importlib.util.module_from_spec(ver_spec)
        # Avoid registering in sys.modules to not confuse future imports
        ver_spec.loader.exec_module(module)
        return getattr(module, attr, None)
    except Exception:
        return None


def _get_torch_cuda_version():
    """Peripheral function to _maybe_set_cuda_compatibility_path()."""
    return _get_torch_version_attr("cuda")


def _maybe_set_cuda_compatibility_path():
    """Set LD_LIBRARY_PATH for CUDA forward compatibility if enabled.

    Must run before 'import torch' since torch loads CUDA shared libraries
    at import time and the dynamic linker only consults LD_LIBRARY_PATH when
    a library is first loaded.

    CUDA forward compatibility is only supported on select professional and
    datacenter NVIDIA GPUs. Consumer GPUs (GeForce, RTX) do not support it
    and will get Error 803 if compat libs are loaded.
    """
    enable = os.environ.get("VLLM_ENABLE_CUDA_COMPATIBILITY", "0").strip().lower() in (
        "1",
        "true",
    )
    if not enable:
        return

    cuda_compat_path = os.environ.get("VLLM_CUDA_COMPATIBILITY_PATH", "")
    if not cuda_compat_path or not os.path.isdir(cuda_compat_path):
        conda_prefix = os.environ.get("CONDA_PREFIX", "")
        conda_compat = os.path.join(conda_prefix, "cuda-compat")
        if conda_prefix and os.path.isdir(conda_compat):
            cuda_compat_path = conda_compat
    if not cuda_compat_path or not os.path.isdir(cuda_compat_path):
        torch_cuda_version = _get_torch_cuda_version()
        if torch_cuda_version:
            default_path = f"/usr/local/cuda-{torch_cuda_version}/compat"
            if os.path.isdir(default_path):
                cuda_compat_path = default_path
    if not cuda_compat_path or not os.path.isdir(cuda_compat_path):
        return

    norm_path = os.path.normpath(cuda_compat_path)
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    ld_paths = existing.split(os.pathsep) if existing else []

    if ld_paths and ld_paths[0] and os.path.normpath(ld_paths[0]) == norm_path:
        return  # Already at the front

    new_paths = [norm_path] + [
        p for p in ld_paths if not p or os.path.normpath(p) != norm_path
    ]
    os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(new_paths)


def _maybe_promote_torch_symbols_for_rocm():
    """Put libtorch_cpu.so in the global symbol scope on ROCm, for GPU profiling.

    Must run before 'import torch'. libkineto advertises itself to
    rocprofiler-sdk by exporting rocprofiler_configure from libtorch_cpu.so,
    and rocprofiler-sdk looks for that symbol exactly once, from a lazy
    initializer that runs *during* 'import torch'. CPython loads extension
    modules RTLD_LOCAL, so unless something has already placed the symbol in
    the global scope the lookup misses and no client is ever registered.

    The failure is silent and total: no queue interception, so roctracer
    yields no GPU records, while torch.profiler still writes a complete
    CPU-only trace and reports success.

    Best effort. If the library cannot be loaded early we leave the process
    exactly as it would have been, losing only GPU tracing.

    Skipped when HSA_TOOLS_LIB is set (an external HSA profiling tool is
    active).  Loading libtorch_cpu.so with RTLD_GLOBAL pulls
    libhsa-runtime64 into the global symbol scope, which prevents the
    external tool's OnLoad callback from firing — resulting in zero GPU
    kernel records captured.
    """
    if _get_torch_version_attr("hip") is None:
        return
    if os.environ.get("HSA_TOOLS_LIB"):
        return
    try:
        import ctypes
        import glob

        torch_root = _get_torch_root()
        if not torch_root:
            return
        lib = os.path.join(torch_root, "lib", "libtorch_cpu.so")
        if not os.path.exists(lib):
            return
        try:
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
        except OSError:
            # Some ROCm wheel layouts leave a stale RUNPATH in libtorch_cpu.so,
            # so a dependency that resolves once torch has set things up does
            # not resolve for a standalone load. Satisfy it by search, then
            # retry; give up quietly if it is not where we expect.
            site_root = os.path.dirname(torch_root)
            deps = glob.glob(
                os.path.join(
                    site_root, "_rocm_sdk_*", "lib", "*", "lib", "librocm-openblas.so.*"
                )
            )
            if not deps:
                return
            ctypes.CDLL(deps[0], mode=ctypes.RTLD_LOCAL)
            ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
    except Exception:
        return


_maybe_set_cuda_compatibility_path()
_maybe_promote_torch_symbols_for_rocm()

import torch

from vllm.logger import init_logger
from vllm.utils.torch_version import is_torch_equal_or_newer

logger = init_logger(__name__)

# set some common config/environment variables that should be set
# for all processes created by vllm and all processes
# that interact with vllm workers.
# they are executed whenever `import vllm` is called.

# see https://github.com/vllm-project/vllm/pull/15951
# it avoids unintentional cuda initialization from torch.cuda.is_available()
os.environ["PYTORCH_NVML_BASED_CUDA_CHECK"] = "1"

# see https://github.com/vllm-project/vllm/issues/10480 and
# https://github.com/vllm-project/vllm/issues/10619.
os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "1"

# Enable Triton autotuning result caching to disk by default.
# Without this, Triton re-runs autotuning on every process restart,
# adding significant latency to the first inference request.
# This writes autotuning results to TRITON_CACHE_DIR.
# It can still be overridden by setting TRITON_CACHE_AUTOTUNING=0
# in the environment.
os.environ.setdefault("TRITON_CACHE_AUTOTUNING", "1")

# When unset, TileLang routes JIT temp dirs through a world-shared
# /tmp/tvm-debug-mode-tempdirs/ whose ownership is pinned to whichever
# user compiled first, breaking every other user on a shared host.
# Opt into per-process tempdirs unless the user explicitly chose the
# debug layout (see https://github.com/vllm-project/vllm/issues/41410).
os.environ.setdefault("TILELANG_CLEANUP_TEMP_FILES", "1")

# ===================================================
# torch < 2.13 Inductor implicit-fallback log message
# ===================================================
# Before torch 2.13, GraphLowering.call_function builds
#   log.info("Creating implicit fallback for:\n%s",
#            error.operator_str(target, args, kwargs))
# eagerly, even when INFO logging is off. operator_str stringifies every IR
# argument and IRNode.__str__ has no depth or cycle protection, so deep IR
# with shared nodes can effectively hang compilation (see #42129, #43111).
# Only print the target for vllm ops. Remove once every platform pins
# torch >= 2.13.

_VLLM_FALLBACK_NAMESPACE_PREFIXES = ("vllm::", "vllm_aiter::")


def _apply_inductor_operator_str_patch() -> None:
    from torch._inductor.exc import OperatorIssue

    original = OperatorIssue.operator_str

    def operator_str(target, args, kwargs) -> str:
        name = target.name() if hasattr(target, "name") else str(target)
        if name.startswith(_VLLM_FALLBACK_NAMESPACE_PREFIXES):
            return f"  target: {target}"
        return original(target, args, kwargs)

    OperatorIssue.operator_str = staticmethod(operator_str)


def _patch_inductor_operator_str_if_needed():
    """Shorten the implicit-fallback message for vllm ops on torch < 2.13.

    Defers application until torch._inductor.exc is imported, so that
    importing vllm does not import torch._inductor.
    """
    if is_torch_equal_or_newer("2.13.0.dev"):
        return

    import sys

    target_name = "torch._inductor.exc"
    if target_name in sys.modules:
        _apply_inductor_operator_str_patch()
        return

    import importlib.abc

    class _OperatorStrPatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return None
            original_exec = spec.loader.exec_module

            def _exec_then_patch(module):
                original_exec(module)
                _apply_inductor_operator_str_patch()

            spec.loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _OperatorStrPatchFinder())


_patch_inductor_operator_str_if_needed()


def _apply_inductor_pattern_matcher_patch() -> None:
    """Allow custom ops and functionalization wrappers with unsupported dtypes."""
    from torch._inductor import pattern_matcher
    from torch._inductor.lowering import fallback_node_due_to_unsupported_type

    def fallback_for_builtin(node, allow_cpu_inputs=True):
        return (
            isinstance(node.target, torch._ops.OpOverload)
            and torch._library.utils.is_builtin(node.target)
            and fallback_node_due_to_unsupported_type(node, allow_cpu_inputs)
        )

    pattern_matcher.fallback_node_due_to_unsupported_type = fallback_for_builtin


def _patch_inductor_pattern_matcher() -> None:
    """Apply the backport when Inductor imports its pattern matcher."""
    import sys

    target_name = "torch._inductor.pattern_matcher"
    if target_name in sys.modules:
        _apply_inductor_pattern_matcher_patch()
        return

    import importlib.abc

    class _PatternMatcherPatchFinder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path, target=None):
            if fullname != target_name:
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(fullname)
            if spec is None or spec.loader is None:
                return None
            original_exec = spec.loader.exec_module

            def _exec_then_patch(module):
                original_exec(module)
                _apply_inductor_pattern_matcher_patch()

            spec.loader.exec_module = _exec_then_patch  # type: ignore[method-assign]
            return spec

    sys.meta_path.insert(0, _PatternMatcherPatchFinder())


# Remove once the minimum supported torch includes
# https://github.com/pytorch/pytorch/pull/196013.
if not is_torch_equal_or_newer("2.16.0.dev"):
    _patch_inductor_pattern_matcher()

# ============================================================
# Tuned-build defaults (zbrad/vllm tuned-builds; no upstream counterpart)
# ============================================================
# Flags the wheel carries, written by tuned/package.sh (vllm/ext/tuned_flags.py).
# setdefault: an explicit value, even an empty one, still wins.
from vllm.ext.tuned_flags import TunedFlags as _TunedFlags

# A library from another variant or toolkit fails here, by name, instead of later
# with a missing symbol (vllm/ext/tuned_build_check.py). torch is loaded above;
# vllm's own extension modules are not yet.
from vllm.ext.tuned_build_check import TunedBuildCheck as _TunedBuildCheck

_TunedBuildCheck.run()

if _TunedFlags.FLASHINFER_DISABLE_JIT:
    os.environ.setdefault("FLASHINFER_DISABLE_JIT", "1")
    # No run-time downloads either: a kernel artifact missing from the install fails
    # by name (flashinfer/jit/cubin_loader.py) instead of being fetched from NVIDIA.
    os.environ.setdefault("FLASHINFER_NO_DOWNLOAD", "1")

if _TunedFlags.CUTEDSL_COMPILE_BLOCKED:
    # FlashInfer's norms default to CuTe DSL kernels compiled in-process at first use
    # (flashinfer/norm/kernels, plain cute.compile), which the CuTe DSL gate blocks: a
    # model calling gemma_fused_add_rmsnorm (Qwen3.5-family) failed to start with
    # CutedslCompileBlocked (FusedAddRMSNormKernel). Its CUDA norm module ships
    # pre-built in flashinfer-jit-cache (jit_cache/norm/norm.so), and FlashInfer calls
    # the two functionally equivalent (flashinfer/norm/__init__.py _use_cuda_norm).
    # Read once when flashinfer.norm is imported, so it must be set before that.
    os.environ.setdefault("FLASHINFER_USE_CUDA_NORM", "1")

if _TunedFlags.TRITON_CACHE_ONLY:
    # Triton imports the manager itself when it first needs one, so importing vllm
    # does not import triton here.
    os.environ.setdefault(
        "TRITON_CACHE_DIR",
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "tuned_triton_cache"),
    )
    os.environ.setdefault(
        "TRITON_CACHE_MANAGER", "vllm.ext.triton_gate:TritonCacheOnlyManager"
    )
    # The shipped kernels were recorded without line info (it embeds the recording's
    # source paths), and the setting is part of every kernel's cache key.
    os.environ.setdefault("TRITON_DISABLE_LINE_INFO", "1")
    # Every kernel's cache key holds `ptxas --version`. Triton uses the ptxas bundled
    # in its wheel unless TRITON_PTXAS_*PATH is set, but importing flashinfer.triton
    # sets TRITON_PTXAS_BLACKWELL_PATH to whatever CUDA 13+ ptxas is on PATH, so the
    # keys would follow the machine's toolkit. Name the bundled ptxas (pinned with
    # triton, as the cache was recorded) so flashinfer leaves it alone.
    _triton_spec = importlib.util.find_spec("triton")
    if _triton_spec is not None and _triton_spec.submodule_search_locations:
        _triton_bin = os.path.join(
            list(_triton_spec.submodule_search_locations)[0], "backends", "nvidia", "bin"
        )
        os.environ.setdefault("TRITON_PTXAS_PATH", os.path.join(_triton_bin, "ptxas"))
        os.environ.setdefault(
            "TRITON_PTXAS_BLACKWELL_PATH", os.path.join(_triton_bin, "ptxas-blackwell")
        )

if _TunedFlags.DEEPGEMM_TILELANG_CACHE_ONLY:
    _shipped = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "tuned_triton_cache"
    )
    # DeepGEMM's first root is the writable one: a miss makes its build directory
    # there before the stub nvcc refuses the compile. A per-process path, created
    # only on a miss, so no earlier run's kernels can stand in for shipped ones.
    os.environ.setdefault(
        "DG_JIT_CACHE_DIR",
        os.path.join(tempfile.gettempdir(), f"vllm-deepgemm-blocked-{os.getpid()}")
        + ":"
        + os.path.join(_shipped, "_deepgemm"),
    )
    os.environ.setdefault(
        "DG_JIT_NVCC_COMPILER", os.path.join(_shipped, "_deepgemm", "nvcc")
    )
    os.environ.setdefault("TILELANG_CACHE_DIR", os.path.join(_shipped, "_tilelang"))
    os.environ.setdefault(
        "TILELANG_TMP_DIR",
        os.path.join(tempfile.gettempdir(), f"vllm-tilelang-tmp-{os.getuid()}"),
    )
