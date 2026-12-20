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


def test_big_runs_smallest_tiers_first() -> None:
    big = TIERS.recipes("big")
    for tier in TIERS.ORDER[:-1]:
        assert big[: len(TIERS.recipes(tier))] == TIERS.recipes(tier), tier


def test_order_ranks_any_subset_and_refuses_unknown_names() -> None:
    names = ["nemotron-3-super-120b-a12b-nvfp4", "lfm2.5-24b-a2b", "qwen2-vl-tiny-random"]
    assert TIERS.ordered(names) == ["qwen2-vl-tiny-random", "lfm2.5-24b-a2b", "nemotron-3-super-120b-a12b-nvfp4"]
    with pytest.raises(ValueError):
        TIERS.ordered(["no-such-recipe"])


class _Server:
    def __init__(self, command: list[str], env: dict[str, str], log: Path) -> None:
        self.log = log

    @staticmethod
    def free_port() -> int:
        return 1

    def wait_ready(self, timeout: int) -> bool:
        self.log.write_text("")
        return True

    def alive(self) -> bool:
        return True

    def stop(self) -> None:
        pass


class _Run:
    def __init__(self, server: _Server) -> None:
        # The second recipe served fails.
        self.ok, self.rejections = 3, {}
        self.failed = 1 if "results." + SECOND in server.log.name else 0

    def send(self, bursts: list) -> None:
        pass


class _Matrix:
    def __init__(self, server: _Server) -> None:
        pass

    def verify_bursts(self, image: bool, random_bursts: int) -> list:
        return []


SECOND = TIERS.recipes("under5")[1]


@pytest.fixture
def fake_serving(monkeypatch: pytest.MonkeyPatch) -> object:
    monkeypatch.setattr(record, "served_model", _Server)
    monkeypatch.setattr(record, "matrix_run", _Run)
    monkeypatch.setattr(record, "request_matrix", _Matrix)
    monkeypatch.setattr(record.recipe, "serve_command", lambda self, python, port: ["--port", str(port)])
    return record.triton_cache_tool(REPO_ROOT)


def test_verify_stops_at_the_first_failing_recipe(
        tmp_path: Path, fake_serving: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record.triton_cache_tool, "gate_default", staticmethod(lambda python: True))
    names = TIERS.recipes("under10")
    log = tmp_path / "results.txt"
    assert fake_serving.verify(Path("python"), log, names, 1) == 1
    lines = log.read_text().splitlines()
    assert [line.split()[0] for line in lines] == ["PASS", "FAIL", "SKIP"]
    assert lines[2].startswith(f"SKIP {names[2]}: not run, {SECOND} failed first")


def test_verify_refuses_an_ungated_wheel_before_serving_unless_asked(
        tmp_path: Path, fake_serving: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(record.triton_cache_tool, "gate_default", staticmethod(lambda python: False))
    names = TIERS.recipes("under5")[:1]
    log = tmp_path / "results.txt"
    assert fake_serving.verify(Path("python"), log, names, 1) == 1
    assert log.read_text().startswith(f"SKIP {names[0]}: not run, the installed wheel is not gated")
    assert fake_serving.verify(Path("python"), log, names, 1, gated=False) == 0
    assert log.read_text().startswith(f"PASS {names[0]}:")


def test_release_stages_run_the_tiers() -> None:
    pre = (REPO_ROOT / "tuned" / "pre_package_test.sh").read_text()
    assert "test_tier.py\" --recipes under5" in pre
    assert f"verify --ungated --random-bursts {tool.SHORT_RANDOM_BURSTS} " in pre
    # under5 runs after tuned/tests and before the acceptance stand-ins.
    assert pre.index("-m pytest") < pre.index("--ungated") < pre.index("bash tuned/gb10_acceptance")
    post = (REPO_ROOT / "tuned" / "post_package_test.sh").read_text()
    # Smallest first: the package checks, the acceptance stand-ins, then the recipes in tier order.
    acceptance = post.index("gb10_acceptance_test.sh\" \\")
    assert post.index("run_one kernels") < acceptance < post.index("test_tier.py\" --order")
    assert not (REPO_ROOT / "tuned" / "full_test.sh").exists()
    assert not (REPO_ROOT / "tuned" / "smoke_test.sh").exists()
