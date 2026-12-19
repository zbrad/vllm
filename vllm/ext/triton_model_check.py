# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Refuse, before any weights load, a model the shipped Triton cache cannot serve
(zbrad/vllm tuned-builds; no upstream counterpart).

With ``TunedFlags.TRITON_CACHE_ONLY`` a kernel missing from the shipped cache fails
when it is first called (vllm/ext/triton_gate.py), which can be late in startup or
while serving. ``ModelConfig`` calls ``TritonModelCheck.check`` once the model's
architectures are known, and only while the shipped cache is the active one: setting
``TRITON_CACHE_MANAGER`` yourself turns the check off along with the gate.

* An architecture in ``UNSUPPORTED`` raises ``TritonModelUnsupported``. These models
  pick Triton specializations from the batch size, so no recording covers them.
* Any other architecture missing from the shipped cache's manifest (the recipes
  tuned/record_triton_cache.py recorded) logs a warning: it was not verified with
  this wheel and may stop at a blocked kernel.
"""

from json import load
from logging import getLogger
from os import environ
from os.path import join

logger = getLogger(__name__)

GATED_MANAGER = "vllm.ext.triton_gate:TritonCacheOnlyManager"
MANIFEST = "manifest.json"
OVERRIDE = (
    "TRITON_CACHE_MANAGER=triton.runtime.cache:FileCacheManager and "
    "TRITON_CACHE_DIR=<a writable directory>"
)


class TritonModelUnsupported(RuntimeError):
    """The model needs Triton kernels the shipped cache cannot hold."""


class TritonModelCheck:
    """Early check of a model's architectures against the shipped Triton cache."""

    # Architecture -> the kernel that blocks it, and why.
    UNSUPPORTED: dict[str, str] = {
        "MiniCPM5MoEForCausalLM": (
            "_attention_gate_kernel (vllm/models/minicpm5_moe) takes the token "
            "count as a constexpr, so every batch size is a new kernel"
        ),
        "Inkling2ForConditionalGeneration": (
            "_route_tokens_kernel (vllm/models/inkling2) picks SORT, tile, "
            "max_ctas and num_warps from the token count"
        ),
        "Inkling2LoopForConditionalGeneration": (
            "_route_tokens_kernel (vllm/models/inkling2) picks SORT, tile, "
            "max_ctas and num_warps from the token count"
        ),
    }

    @staticmethod
    def active() -> bool:
        return environ.get("TRITON_CACHE_MANAGER") == GATED_MANAGER

    @staticmethod
    def verified_architectures(cache_dir: str) -> set[str] | None:
        """Architectures the manifest's recipes recorded; None if it does not say."""
        try:
            with open(join(cache_dir, MANIFEST)) as f:
                recipes = load(f).get("recipes", [])
        except (OSError, ValueError):
            return None
        found: set[str] = set()
        for recipe in recipes:
            archs = recipe.get("architectures")
            if not isinstance(archs, list):
                return None
            found.update(archs)
        return found

    @classmethod
    def check(cls, model: str, architectures: list[str]) -> None:
        if not cls.active():
            return
        for arch in architectures:
            reason = cls.UNSUPPORTED.get(arch)
            if reason is not None:
                raise TritonModelUnsupported(
                    f"tuned build: {model} ({arch}) is not supported with the "
                    f"shipped Triton cache (TunedFlags.TRITON_CACHE_ONLY): {reason}. "
                    f"To compile Triton kernels at run time instead, set {OVERRIDE}."
                )
        verified = cls.verified_architectures(environ.get("TRITON_CACHE_DIR", ""))
        if verified is None or verified.intersection(architectures):
            return
        logger.warning(
            "tuned build: %s (%s) was not verified with this wheel's shipped Triton "
            "cache; it may stop at a blocked kernel. Verified: %s. To compile Triton "
            "kernels at run time instead, set %s.",
            model,
            ", ".join(architectures),
            ", ".join(sorted(verified)),
            OVERRIDE,
        )
