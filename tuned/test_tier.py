"""Tiered tests of an installed, shipped tuned wheel: the tuned tests, then the gated VERIFY matrix on a tier's recipes.

  CUDA_TAG=cu134 python3 tuned/test_tier.py under5      # also under10, under20, big; --list prints them

The tiers are cumulative. Each serves its recipes with the installed wheel's own defaults (Triton, DeepGEMM and
TileLang from the shipped kernels, gated) through tuned/record_triton_cache.py verify, so any kernel the wheel does
not ship fails the tier. Install the shipped package first (tuned/triton_cache.sh verify does). The release chain
(record, triton_cache.sh verify with acceptance, smoke_test.sh) is unchanged; "big" is its verify step.

How the tiers were chosen (kernel trace of all 11 recipes, 2026-12-19, one torch-profiler window per VERIFY burst;
startup and warmup are not traced):
- under5: the two tiny random models cover the MLA/MoE (with DeepGEMM and TileLang) and vision styles: 142 of the
  352 shipped kernel names the traces saw. No tiny Mamba or GDN model is in the recipes yet.
- under10: + Nemotron-3-Nano-4B in its acceptance configuration: the Mamba Triton kernels (13 families).
- under20: + Ornith (GDN, Marlin MoE), DeepSeek-V2-Lite, LFM2.5, Nemotron-3-Nano-30B (acceptance): 318 of 352.
- big: every recipe with all 60 random bursts. Super-120B and Qwen3.8-27B add shape-specific kernels (skinny GEMM
  units, CUTLASS FP4 GEMM tiles) that only they launch, and each base/acceptance recipe pair differs in 4 to 7
  Triton cache keys, so the release keeps all of them.
- The shorter tiers send the first 25 of the 60 seeded random bursts: in every recipe, no random burst after the
  25th launched a shipped kernel name the earlier ones had not. Triton cache keys were not traced per burst, which is
  why big keeps all 60.
"""

from json import dumps
from logging import INFO, basicConfig, getLogger
from os import environ
from pathlib import Path
from subprocess import run
from sys import argv, exit
from time import gmtime, strftime, time

logger = getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHORT_RANDOM_BURSTS = 25


class test_tier:
    """The tiers, cumulative, and the run of one."""

    ORDER = ("under5", "under10", "under20", "big")
    ADDS: dict[str, tuple[str, ...]] = {
        "under5": ("deepseek-v4-tiny-random", "qwen2-vl-tiny-random"),
        "under10": ("nemotron-3-nano-4b-bf16-acceptance",),
        "under20": (
            "ornith-1.5-35b-a3b-nvfp4",
            "deepseek-v2-lite-chat",
            "lfm2.5-24b-a2b",
            "nemotron-3-nano-30b-a3b-nvfp4-acceptance",
        ),
    }

    @staticmethod
    def all_recipes() -> list[str]:
        """Every recipe in tuned/triton_cache_recipes/, by name."""
        return sorted(p.stem for p in (REPO_ROOT / "tuned" / "triton_cache_recipes").glob("*.txt"))

    @classmethod
    def recipes(cls, tier: str) -> list[str]:
        """The tier's recipes: its own and those of every tier before it; big is every recipe."""
        if tier not in cls.ORDER:
            raise ValueError(f"unknown tier {tier!r}; one of {', '.join(cls.ORDER)}")
        if tier == "big":
            return cls.all_recipes()
        names: list[str] = []
        for name in cls.ORDER[: cls.ORDER.index(tier) + 1]:
            names += cls.ADDS[name]
        return names

    @staticmethod
    def random_bursts(tier: str) -> int:
        """Random VERIFY bursts per recipe: all 60 for big."""
        return 60 if tier == "big" else SHORT_RANDOM_BURSTS

    @classmethod
    def run_tier(cls, tier: str, python: Path, out_dir: Path) -> int:
        """Tuned tests, then verify; a step's failure stops the tier. Writes out_dir/<tier>-<UTC>.log."""
        names = cls.recipes(tier)
        out_dir.mkdir(parents=True, exist_ok=True)
        log = out_dir / f"{tier}-{strftime('%Y%m%dT%H%M%SZ', gmtime())}.log"
        steps = [
            ("tuned tests", [str(python), "-m", "pytest", "-q", "tuned/tests"]),
            ("verify", [str(python), "-I", str(REPO_ROOT / "tuned" / "record_triton_cache.py"), "verify",
                        "--random-bursts", str(cls.random_bursts(tier)), str(python), str(log), *names]),
        ]
        env = {**environ, "PYTHONPATH": str(REPO_ROOT / "tuned")}
        start = time()
        for title, command in steps:
            step_start = time()
            done = run(command, cwd=REPO_ROOT, env=env)
            logger.info("%s %s: rc=%d in %.1f min", tier, title, done.returncode, (time() - step_start) / 60)
            if done.returncode:
                logger.error("%s FAILED at %s; see %s", tier, title, log)
                return 1
        logger.info("%s passed in %.1f min: %s", tier, (time() - start) / 60, dumps(names))
        return 0

    @classmethod
    def main(cls, args: list[str]) -> int:
        if args == ["--list"]:
            for tier in cls.ORDER:
                print(f"{tier}: {cls.random_bursts(tier)} random bursts: {' '.join(cls.recipes(tier))}")
            return 0
        if len(args) != 1 or args[0] not in cls.ORDER:
            print(__doc__)
            return 2
        tag = environ.get("CUDA_TAG")
        if not tag:
            logger.error("set CUDA_TAG (for example cu134): the tier runs that toolkit's build venv")
            return 2
        build = REPO_ROOT / "tuned" / "build" / tag
        return cls.run_tier(args[0], build / "venv" / "bin" / "python", build / "tiers")


if __name__ == "__main__":
    basicConfig(level=INFO, format="%(asctime)s %(levelname)s %(message)s")
    exit(test_tier.main(argv[1:]))
