"""Tests for vllm/ext/triton_model_check.py (refuse models the shipped Triton cache
cannot serve, before any weights load).

Run from the repo root:
    python -m pytest tuned/tests/test_triton_model_check.py
"""

from json import dumps
from logging import WARNING
from pathlib import Path

from pytest import LogCaptureFixture, MonkeyPatch, fixture, raises

from vllm.ext.triton_model_check import (
    GATED_MANAGER,
    TritonModelCheck,
    TritonModelUnsupported,
)


class shipped_cache:
    """A cache directory whose manifest lists recipes with the given architectures."""

    @staticmethod
    def write(root: Path, recipes: list[dict]) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        (root / "manifest.json").write_text(dumps({"recipes": recipes}))
        return root


@fixture
def gated(monkeypatch: MonkeyPatch, tmp_path: Path) -> Path:
    cache = shipped_cache.write(
        tmp_path / "cache",
        [
            {"recipe": "a", "architectures": ["Qwen3ForCausalLM"]},
            {"recipe": "b", "architectures": ["DeepseekV2ForCausalLM"]},
        ],
    )
    monkeypatch.setenv("TRITON_CACHE_MANAGER", GATED_MANAGER)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    return cache


def test_check_unsupported_arch_raises(gated: Path) -> None:
    with raises(TritonModelUnsupported, match="MiniCPM5MoEForCausalLM"):
        TritonModelCheck.check("openbmb/MiniCPM5-15B-A2.5B", ["MiniCPM5MoEForCausalLM"])


def test_check_inkling2_loop_raises(gated: Path) -> None:
    with raises(TritonModelUnsupported, match="_route_tokens_kernel"):
        TritonModelCheck.check(
            "thinkingmachines/Inkling-2-Mini", ["Inkling2LoopForConditionalGeneration"]
        )


def test_check_verified_arch_is_silent(
    gated: Path, caplog: LogCaptureFixture
) -> None:
    with caplog.at_level(WARNING):
        TritonModelCheck.check("Qwen/Qwen3-8B", ["Qwen3ForCausalLM"])
    assert caplog.records == []


def test_check_unverified_arch_warns(gated: Path, caplog: LogCaptureFixture) -> None:
    with caplog.at_level(WARNING):
        TritonModelCheck.check("x/y", ["LlamaForCausalLM"])
    assert "not verified" in caplog.text
    assert "DeepseekV2ForCausalLM, Qwen3ForCausalLM" in caplog.text


def test_check_manifest_without_architectures_is_silent(
    monkeypatch: MonkeyPatch, tmp_path: Path, caplog: LogCaptureFixture
) -> None:
    cache = shipped_cache.write(tmp_path / "old", [{"recipe": "a"}])
    monkeypatch.setenv("TRITON_CACHE_MANAGER", GATED_MANAGER)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    with caplog.at_level(WARNING):
        TritonModelCheck.check("x/y", ["LlamaForCausalLM"])
    assert caplog.records == []


def test_check_override_manager_turns_check_off(
    gated: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "TRITON_CACHE_MANAGER", "triton.runtime.cache:FileCacheManager"
    )
    TritonModelCheck.check("openbmb/MiniCPM5-15B-A2.5B", ["MiniCPM5MoEForCausalLM"])
