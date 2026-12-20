"""Tests for tuned/test_tier.py (the tiers name real recipes, nest, and big is every recipe).

Run from the repo root:
    python -m pytest tuned/tests/test_test_tier.py
"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = spec_from_file_location("test_tier_tool", REPO_ROOT / "tuned" / "test_tier.py")
tool = module_from_spec(_spec)
_spec.loader.exec_module(tool)
_rspec = spec_from_file_location("record_triton_cache_t", REPO_ROOT / "tuned" / "record_triton_cache.py")
record = module_from_spec(_rspec)
_rspec.loader.exec_module(record)
TIERS = tool.test_tier


def test_tiers_name_existing_recipes() -> None:
    known = set(TIERS.all_recipes())
    for tier in TIERS.ORDER:
        assert set(TIERS.recipes(tier)) <= known, tier


def test_tiers_are_cumulative_and_big_is_every_recipe() -> None:
    sets = [set(TIERS.recipes(t)) for t in TIERS.ORDER]
    assert all(a < b for a, b in zip(sets, sets[1:]))
    assert sets[-1] == set(TIERS.all_recipes())


def test_only_big_sends_every_random_burst() -> None:
    assert TIERS.random_bursts("big") == record.VERIFY_RANDOM_BURSTS
    assert all(TIERS.random_bursts(t) < record.VERIFY_RANDOM_BURSTS for t in TIERS.ORDER[:-1])


def test_unknown_tier_is_an_error() -> None:
    with pytest.raises(ValueError):
        TIERS.recipes("under3")


def test_short_verify_is_a_prefix_of_the_full_one() -> None:
    # A matrix without a server: verify_bursts reads only max_len and the token ids.
    matrix = record.request_matrix.__new__(record.request_matrix)
    matrix.max_len = 512
    matrix.tokens = list(range(1000))
    full = matrix.verify_bursts(False)
    short = matrix.verify_bursts(False, 25)
    assert short[:25] == full[:25]
    assert short[25:] == full[record.VERIFY_RANDOM_BURSTS:]
