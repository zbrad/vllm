# Tuned builds of vLLM

Single-arch (one GPU variant, one CUDA toolkit) vLLM wheels, published as GitHub releases of this fork.
The design this follows is `docs/ARCHITECTURE.md` in zbrad/tuned-common (requirement IDs below, e.g. B3,
refer to it). Shared logic is vendored as `tuned/common.sh`; hardware and toolkit facts as
`tuned/common-data/`; keep both current with tuned-common's `tools/vendor.py check|sync` (record: `tuned/vendor.json`). Repo-specific settings
are in `tuned/repo.env`. Variants: `gb10` (DGX Spark), `rtx40` and `rtx50`. Only `gb10` is built and
tested so far; `rtx40` and `rtx50` are untested here.

## Flow

```
CUDA_TAG=cu134 bash tuned/build.sh gb10        # build venv, dependencies, then the unstamped wheel (the long compile)
CUDA_TAG=cu134 bash tuned/pre_package_test.sh gb10   # install that wheel --no-deps in the venv and run the gate
CUDA_TAG=cu134 bash tuned/package.sh gb10      # stamp staged copies, sha256, package-info.txt, DRAFT notes
CUDA_TAG=cu134 bash tuned/post_package_test.sh gb10  # install the packaged wheel, check it, three upstream tests, gated parts
CUDA_TAG=cu134 bash tuned/model_suite_test.sh gb10  # serve each tuned/model_suite/ case with the packaged wheel, check its answers
# review tuned/releases/RELEASE_NOTES_<version>.md, remove the DRAFT banner, commit and push
CUDA_TAG=cu134 bash tuned/release.sh gb10      # every gate reported together; on pass writes RELEASE_READY_gb10 (publishes nothing)
CUDA_TAG=cu134 bash tuned/publish.sh gb10      # publish exactly what release.sh's gates saw (refuses if HEAD, notes or assets changed)
```

`model_suite_test.sh` runs tuned-common's models suite: each case in `tuned/model_suite/` (one model, its recipe's
serve arguments, tier small, medium or large) is served under the memory guard and asked a few greedy prompts with
expected answers. `release.sh` requires a passing run at tier large (every case) on the packaged wheel; `small` as a
second argument runs a quick check.

A variant whose `tuned/repo.env` sets `GPU_TUNED_TRITON_CACHE_ONLY="true"` ships its Triton kernels pre-built
(`TunedFlags.TRITON_CACHE_ONLY`, `vllm/ext/triton_gate.py`): any kernel the cache lacks fails, at startup or while
serving. Its first `package.sh` makes a package for recording only (`triton_cache=none` in package-info.txt), and two
steps join the order:

```bash
CUDA_TAG=cu134 bash tuned/package.sh gb10             # no recorded cache yet: a package to record with
CUDA_TAG=cu134 bash tuned/triton_cache.sh record gb10 # serve each tuned/triton_cache_recipes/ model, record, merge
CUDA_TAG=cu134 bash tuned/package.sh gb10             # ships tuned/build/cu134/triton_cache/cache, sets the flag
CUDA_TAG=cu134 bash tuned/post_package_test.sh gb10  # also: acceptance and every recipe gated, smallest tier first
```

A recording supports each recipe's model with its serve arguments only (`--max-model-len` and `--max-num-seqs`
change the kernel set), and the request features the matrix covers (`tuned/record_triton_cache.py`); speculative
decoding, LoRA, watermarking, thinking budget and prompt embeddings are not recorded.

`tuned/wheel.sh <variant>` is the wheel step that `build.sh` calls after it has installed the venv; it can be
run on its own but refuses without that venv.

One of `CUDA_TAG` or `CUDA_VER` is required: there is no default toolkit. With neither, the scripts fail and
list the defined toolkits. `gb10` builds are refused for any toolkit but `cu134`: the pinned torch, flash-attention
and flashinfer wheels exist for cu134 only (`GPU_TUNED_REPO_TOOLKITS` in `tuned/repo.env`).

`tuned/run_gb10.sh` and `tuned/run_rtx50.sh` serve with the vLLM of the toolkit's venv (`CUDA_TAG` names the tree),
never a vLLM found on `PATH`.

## Where things are

Everything a build makes lives in `tuned/build/<cuda-tag>/` (ignored by git, one tree per toolkit, see C2):

- `venv/`: the build and runtime environment for that toolkit. The build never installs into the user site.
- `cmake/`: the CMake build tree and setuptools' build directory (`build --build-base`), so the repo's everyday
  `build/` is never written (C6).
- `ccache/`: the compiler cache for that toolkit (C4).
- `deps/`: FetchContent downloads for that toolkit (`FETCHCONTENT_BASE_DIR`, set in `env.sh`), not the repo's `.deps/`.
- `wheel/`: the unstamped wheel that `pre_package_test.sh` tests. `package.sh` never modifies it (H3).
- `dist/`: the stamped wheel, its `.sha256`, and `package-info.txt` (written last).
- `releases/`: `PRE_PACKAGE_TEST_RESULTS_<variant>.log`, `POST_PACKAGE_TEST_RESULTS_<variant>.log`, and `RELEASE_READY_<variant>` once
  `release.sh` passes.
- `release-label` and `build-commit`: written by `wheel.sh` at the end of a successful build.

Tracked release notes are `tuned/releases/RELEASE_NOTES_<version>.md`. `package.sh` writes a DRAFT if none exists.

## Identity

The wheel's version is vLLM's public version plus `+<variant>.cu<cuda>.<YYYYMMDDhhmm>` (E1), e.g.
`0.35.0+gb10.cu134.202612152045`: the UTC clock when `wheel.sh` allocates it (E3). Releases before 2026-12-15
carry `<YYYYMMDD>.<seq>` (HEAD's UTC commit date and a per-date sequence) and stay valid. `wheel.sh` allocates the label once and
records it in `release-label`; `package.sh` and `release.sh` read it and never recompute it (E4). The release
tag is `v<version>`.

setuptools_scm's local part (`+g<sha>`, `.d<date>` when dirty) is dropped from a tuned build's version, so the
label is the identity. The commit is in the build info as `fork.commit`.

## Build info

The two extensions this repo's CMake builds with device code, `vllm/_C_stable_libtorch.abi3.so` and
`vllm/_moe_C_stable_libtorch.abi3.so`, carry the JSON build info (H7, section `.tuned_build_info`) in the
packaged wheel. Read it with `gpu_tuned_read_build_info <file> | jq .`. `package.sh` checks each carries device
code and a single target architecture before stamping.

## Test scope (recorded decision, G3)

The test stages are named by when they run (user, 2026-12-20): `pre_package_test.sh` (was `full_test.sh`) and
`post_package_test.sh` (was `smoke_test.sh` plus `triton_cache.sh verify`). `pre_package_test.sh` runs: the gates (wheel label, build commit, the extensions load from the wheel, toolkit
libraries resolve, single-arch); the import check that `build.sh` used to run at its end; `python -m pytest
tuned/tests`; tier under5, ungated (the two tiny random models with the VERIFY matrix); and the stand-in
acceptance test `tuned/gb10_acceptance_test.sh` (small models for NemotronH and DeepSeek-V4, load and generate,
needs a Hugging Face download), in that order. A failure in `tuned/tests` skips under5 and acceptance, and an under5
failure skips acceptance. The log ends with
`=== Pre-package test summary: passed ===` only when all of these pass. It names what
it skips in its header: upstream's `tests/` suite is not run.

Tiered tests of the installed shipped wheel: `CUDA_TAG=cu134 python3 tuned/test_tier.py gb10 under5` (also `under10`,
`under20`, `big`; `--list` names their recipes). Each runs `tuned/tests` and then the gated VERIFY matrix on its
recipes. The release chain runs the same tiers smallest first and stops at the first failure: `pre_package_test.sh` serves
under5 ungated after `tuned/tests` and before the acceptance stand-ins (the wheel ships no kernels yet), and
`post_package_test.sh` runs its package checks, then the acceptance stand-ins gated, then every shipped recipe gated
in tier order with all 60 random bursts (big), each part skipped once an earlier one failed.

### Rules for test scripts

- **Load the build's toolkit.** A test, probe or recording script that serves or imports the tuned wheel runs
  through a script that sources `tuned/env.sh` (`pre_package_test.sh`, `post_package_test.sh`, `triton_cache.sh`; `test_tier.py`
  runs itself again under it), or sources it itself: `CUDA_TAG=cu134 source tuned/env.sh gb10`. env.sh sets `CUDA_HOME` and puts
  its `bin/` first on `PATH`. Without it, tools that find nvcc or ptxas on their own (DeepGEMM, TileLang,
  FlashInfer's JIT, Triton's ptxas lookup) take `/usr/local/cuda` or whatever `PATH` holds, which can be another
  toolkit. A test of the cu134 wheel then quietly compiled 13.5 DeepGEMM kernels. Where sourcing it is not
  possible, set `CUDA_HOME` and `PATH` to the toolkit's directory (`TOOLKIT_CUDA_HOME` in
  `common-data/toolkits/<tag>.env`) and say so in the script.
- **Fail fast on missing required values.** The variant and the toolkit (`CUDA_TAG` or `CUDA_VER`) are required by
  every build and test script and are never defaulted or guessed. A script checks them, and any other value it
  cannot work without, before it does any work, and the error names what is missing and how to supply it.
  Checks go as early as they can: `record_triton_cache.py merge` checks the wheel's variant and toolkit before it
  copies anything, and `test_tier.py` checks the installed wheel's gate before the tests run.

## Deviations and open items

- **Test and smoke venv (G2 exception).** The test and smoke steps use the toolkit's build venv, which holds the
  dependency set `build.sh` pinned from `requirements/gb10.txt` (or `cuda.txt`), not a clean venv. A clean-venv
  resolution would re-download the GB10 torch and flashinfer wheels for every test, so the smoke test does not
  prove that the wheel's `torch @ URL` and flashinfer dependencies resolve for a consumer. The wheel itself is
  installed `--no-deps`.
- **Test tooling pins** (`tuned/requirements-test.txt`) copy upstream's `requirements/test/cuda.txt` for what
  `tests/conftest.py` imports, without torch or the nvidia wheels. The resolution has not been run here.
- **F4 (not met for torch).** vLLM ships no shared library with a stock torch name, and `package.sh` refuses one
  (its extension modules are named by module). But the extensions NEED torch's stock-named libraries from the
  zbrad/pytorch wheel, which still ships them (see the pytorch repo's `tuned/README.md`).
- **NCCL** comes from the torch wheel. There is no `nccl.pins` entry here, because vLLM links no NCCL itself.
- **Source files written by a build.** setuptools_scm writes `vllm/_version.py` and `vllm.egg-info/`. Both are
  gitignored; neither is in the wheel's identity.
- **`VLLM_GB10_LOCAL_VERSION` and `gb10_version.py`** keep their GB10 names for every variant; the variant is in
  the value.
- **Stand-in acceptance models** are not the target models; the real checkpoints are not downloaded here.
- **Upstream's `AGENTS.md` and `.agents/`** are upstream's files. They are not followed by these scripts.
