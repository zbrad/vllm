# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run Triton kernels only from a shipped cache (zbrad/vllm tuned-builds; no
upstream counterpart).

Triton compiles a kernel the first time it is called with a new specialization
and stores everything it builds (cubin and metadata, autotune results, its
``cuda_utils`` C launcher) through its cache manager. A tuned wheel that runs
pre-built kernels only ships that cache, recorded by running each supported
model, under vllm/tuned_triton_cache/. With ``TunedFlags.TRITON_CACHE_ONLY``,
vllm/env_override.py defaults ``TRITON_CACHE_DIR`` to it and
``TRITON_CACHE_MANAGER`` to ``TritonCacheOnlyManager``; every process that
compiles inherits both (engine core, workers, Inductor compile workers). Triton
imports this module itself, the first time it needs a cache manager.

``TritonCacheOnlyManager`` reads like Triton's ``FileCacheManager`` and differs in
three ways:

* any store raises ``TritonBuildBlocked`` naming the artifact: a kernel that is
  not in the shipped cache fails, at startup or while serving (user, 2026-12-04:
  strict at all times);
* group index files hold the absolute paths of the run that recorded them, so
  their children are always looked up in this key's own directory instead,
  which lets the cache move with the wheel;
* nothing is created on disk, so a read-only install works.

Triton keys its ``cuda_utils`` launcher on the include and library directories
of the Triton install, so the recorded copy cannot match another venv's key. The
shipped cache keeps one copy per file name under ``_launchers/``, used when the
keyed lookup misses. It is built from the C source of the Triton release the
wheel pins.

env_override also defaults ``TRITON_PTXAS_PATH`` and ``TRITON_PTXAS_BLACKWELL_PATH`` to
the ptxas bundled in the triton wheel: every key holds ``ptxas --version``, and
importing flashinfer.triton would otherwise point Triton at the machine's toolkit
ptxas. It also defaults ``TRITON_DISABLE_LINE_INFO=1``: line info embeds the
recording's source paths in every cubin, and the variable is part of each
kernel's cache key, so recording and serving must agree (an explicit
``TRITON_DISABLE_LINE_INFO=0`` makes every kernel miss).

To record, set both variables explicitly; ``setdefault`` then leaves them alone:
``TRITON_CACHE_MANAGER=triton.runtime.cache:FileCacheManager`` and
``TRITON_CACHE_DIR=<empty directory>``, with ``TRITON_DISABLE_LINE_INFO=1``.
"""

import json
import logging
import os

from triton import knobs
from triton.runtime.cache import FileCacheManager

logger = logging.getLogger(__name__)

LAUNCHER_DIR_NAME = "_launchers"
LAUNCHER_PREFIX = "cuda_utils."


class TritonBuildBlocked(RuntimeError):
    """A Triton artifact was not in the shipped cache and would have been built."""


class TritonCacheOnlyManager(FileCacheManager):
    """Triton cache manager that loads from the shipped cache and never stores."""

    def __init__(self, key: str, override: bool = False, dump: bool = False) -> None:
        if override or dump:
            # Debug dumps and IR overrides keep Triton's own behavior.
            super().__init__(key, override, dump)
            self.gated = False
            return
        root = knobs.cache.dir
        if not root:
            raise TritonBuildBlocked("tuned build: no Triton cache directory is set")
        self.gated = True
        self.key = key
        self.lock_path = None
        self.root = root
        self.cache_dir = os.path.join(root, key)

    def get_file(self, filename: str) -> str | None:
        path = super().get_file(filename)
        if path is not None or not self.gated:
            return path
        if filename.startswith(LAUNCHER_PREFIX):
            launcher = os.path.join(self.root, LAUNCHER_DIR_NAME, filename)
            if os.path.exists(launcher):
                return launcher
        return None

    def get_group(self, filename: str) -> dict[str, str] | None:
        if not self.gated:
            return super().get_group(filename)
        grp_path = self._make_path(f"__grp__{filename}")
        try:
            with open(grp_path) as f:
                child_paths = json.load(f).get("child_paths")
        except (OSError, ValueError):
            return None
        if not isinstance(child_paths, dict):
            return None
        # The recorded index names the recording's directory; the children are
        # always beside it, under the same key.
        result = {}
        for child in child_paths:
            path = self._make_path(child)
            if not os.path.exists(path):
                return None
            result[child] = path
        return result

    def put(self, data: bytes | str, filename: str, binary: bool = True) -> str:
        if not self.gated:
            return super().put(data, filename, binary)
        msg = (
            f"tuned build: Triton artifact {filename} (cache key {self.key}) is not "
            f"in the shipped cache {self.root}; this build runs pre-built kernels "
            "only (TunedFlags.TRITON_CACHE_ONLY)"
        )
        logger.error(msg)
        raise TritonBuildBlocked(msg)
