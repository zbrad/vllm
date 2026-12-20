"""Tiered tests of an installed, shipped tuned wheel: the tuned tests, then the gated VERIFY matrix on a tier's recipes.

  CUDA_TAG=cu134 python3 tuned/test_tier.py gb10 under5      # also under10, under20, big; --list prints them

The variant and CUDA_TAG (or CUDA_VER) are required. The script runs itself again under bash after
`source tuned/env.sh <variant>`, so the tests see the build's CUDA_HOME and PATH, as every tuned test does (README,
"Rules for test scripts"); env.sh fails at once on an unknown variant, toolkit or install.

The tiers are cumulative. Each serves its recipes with the installed wheel's own defaults (Triton, DeepGEMM and
TileLang from the shipped kernels, gated) through tuned/record_triton_cache.py verify, so any kernel the wheel does
not ship fails the tier. Install the shipped package first (tuned/post_package_test.sh does). The release chain
runs the tiers smallest first, stopping at the first failure: pre_package_test.sh serves under5 ungated before
packaging (--recipes under5), and post_package_test.sh serves every shipped recipe in tier order (--order): "big".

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

from importlib.util import module_from_spec, spec_from_file_location
from json import dumps
from logging import INFO, basicConfig, getLogger
from os import environ, execvp
from pathlib import Path
from subprocess import run
from sys import argv, exit
from time import gmtime, strftime, time

logger = getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[1]
SHORT_RANDOM_BURSTS = 25
# Set for the second run, inside env.sh's environment, so the script does not run itself a third time.
ENV_LOADED = "TUNED_TEST_TIER_ENV_LOADED"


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
            return cls.ordered(cls.all_recipes())
        names: list[str] = []
        for name in cls.ORDER[: cls.ORDER.index(tier) + 1]:
            names += cls.ADDS[name]
        return names

    @classmethod
    def ordered(cls, names: list[str]) -> list[str]:
        """names smallest tier first: under5's, under10's and under20's in their ADDS order, then the rest (big
        only) by name. A release verify runs them in this order and stops at the first failure."""
        unknown = sorted(set(names) - set(cls.all_recipes()))
        if unknown:
            raise ValueError(f"no recipe {', '.join(unknown)} in tuned/triton_cache_recipes")
        ranked = [n for tier in cls.ORDER[:-1] for n in cls.ADDS[tier]]
        return sorted(names, key=lambda n: (ranked.index(n) if n in ranked else len(ranked), n))

    @staticmethod
    def random_bursts(tier: str) -> int:
        """Random VERIFY bursts per recipe: all 60 for big."""
        return 60 if tier == "big" else SHORT_RANDOM_BURSTS

    @classmethod
    def run_tier(cls, tier: str, python: Path, out_dir: Path) -> int:
        """Tuned tests, then verify; a step's failure stops the tier. Writes out_dir/<tier>-<UTC>.log. Refused at
        once if the installed wheel does not default to its shipped kernels, gated (verify would fail it anyway)."""
        names = cls.recipes(tier)
        spec = spec_from_file_location("record_triton_cache", REPO_ROOT / "tuned" / "record_triton_cache.py")
        record = module_from_spec(spec)
        spec.loader.exec_module(record)
        if not record.triton_cache_tool.gate_default(python):
            logger.error("the vllm installed in %s does not default Triton, DeepGEMM and TileLang to shipped kernels "
                         "(TRITON_CACHE_ONLY, DEEPGEMM_TILELANG_CACHE_ONLY): install the shipped package first "
                         "(tuned/post_package_test.sh <variant> does)", python)
            return 1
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
        # For tuned/post_package_test.sh and pre_package_test.sh: recipe names, one per line; no GPU work, no env.sh.
        if args[:1] == ["--order"] and len(args) > 1:
            try:
                print("\n".join(cls.ordered(args[1:])))
            except ValueError as err:
                logger.error("%s", err)
                return 2
            return 0
        if len(args) == 2 and args[0] == "--recipes" and args[1] in cls.ORDER:
            print("\n".join(cls.recipes(args[1])))
            return 0
        if args == ["--list"]:
            for tier in cls.ORDER:
                print(f"{tier}: {cls.random_bursts(tier)} random bursts: {' '.join(cls.recipes(tier))}")
            return 0
        devices = sorted(p.stem for p in (REPO_ROOT / "tuned" / "common-data" / "devices").glob("*.conf"))
        if len(args) != 2 or args[0] not in devices or args[1] not in cls.ORDER:
            logger.error("usage: CUDA_TAG=<toolkit> python3 tuned/test_tier.py <variant> <tier>; got %r. Both are "
                         "required: variant one of %s, tier one of %s", args, " ".join(devices), " ".join(cls.ORDER))
            return 2
        variant, tier = args
        defined = sorted(p.stem for p in (REPO_ROOT / "tuned" / "common-data" / "toolkits").glob("cu*.env"))
        if not environ.get("CUDA_TAG") and not environ.get("CUDA_VER"):
            logger.error("CUDA_TAG (or CUDA_VER) is required and never defaulted: name one of %s, for example "
                         "CUDA_TAG=cu134 python3 tuned/test_tier.py %s %s", " ".join(defined), variant, tier)
            return 2
        if environ.get(ENV_LOADED) != variant:
            # env.sh is bash; it exports GPU_TUNED_VARIANT, CUDA_TAG, CUDA_HOME and PATH, then this file runs again.
            script = 'source tuned/env.sh "$1" || exit 1; export {0}="$1"; exec python3 tuned/test_tier.py "$1" "$2"'
            execvp("bash", ["bash", "-c", script.format(ENV_LOADED), "test_tier", variant, tier])
        if environ.get("GPU_TUNED_VARIANT") != variant or not environ.get("CUDA_HOME"):
            logger.error("tuned/env.sh %s did not set GPU_TUNED_VARIANT and CUDA_HOME", variant)
            return 2
        tag = environ["CUDA_TAG"]
        build = REPO_ROOT / "tuned" / "build" / tag
        python = build / "venv" / "bin" / "python"
        if not python.is_file():
            logger.error("%s not found: no %s build venv. Build and package first (CUDA_TAG=%s bash tuned/build.sh "
                         "<variant>, then the release chain through tuned/post_package_test.sh)", python, tag, tag)
            return 2
        return cls.run_tier(tier, python, build / "tiers")


if __name__ == "__main__":
    basicConfig(level=INFO, format="%(asctime)s %(levelname)s %(message)s")
    exit(test_tier.main(argv[1:]))
