"""Record, merge, check and verify the Triton kernel cache a tuned wheel ships.

With TunedFlags.TRITON_CACHE_ONLY (vllm/ext/triton_gate.py) a wheel runs Triton kernels only from
vllm/tuned_triton_cache/; any other kernel fails, at startup or while serving. That cache is recorded here by serving
each model of tuned/triton_cache_recipes/ with the packaged wheel and sending it a request matrix:

  record PYTHON OUT_DIR RECIPE...   serve each recipe with stock Triton (TRITON_CACHE_MANAGER and TRITON_CACHE_DIR set
                                    explicitly, so the wheel's defaults stay out of the way; TRITON_DISABLE_LINE_INFO=1
                                    and TRITON_PTXAS_*PATH = triton's bundled ptxas, as the gated wheel defaults them) into OUT_DIR/recipes/<name>/,
                                    sending the RECORD matrix. DeepGEMM and TileLang record in the same run, into
                                    OUT_DIR/deepgemm/<name>/ and OUT_DIR/tilelang/<name>/ (DG_JIT_CACHE_DIR,
                                    TILELANG_CACHE_DIR), compiling with the machine's nvcc. Stops at the first recipe
                                    that fails.
  merge OUT_DIR BUILT_WHEEL PYTHON  merge OUT_DIR/recipes/* into OUT_DIR/cache/: keep only each kernel's cubin and
                                    metadata (the .source IR holds the recording's paths), list group children by file
                                    name, reduce extern_libs to file names, copy Triton's cuda_utils launcher to
                                    _launchers/ (stripped: its symbol table names the recording's C source), and write manifest.json naming BUILT_WHEEL's sha256 and the triton
                                    version. DeepGEMM's committed kernels go to cache/_deepgemm/cache/ (cubin and
                                    commit marker; meta.json names the recording's paths), with the recording's
                                    `nvcc --version` in nvcc_version.txt and tuned/deepgemm_nvcc_stub.py as nvcc;
                                    TileLang's kernels go to cache/_tilelang/ (its tmp and staging dirs left out,
                                    the venv prefix dropped from binaries). Fails if any file still names the
                                    recording venv or OUT_DIR.
  check CACHE_DIR                   structural check, no GPU (package.sh runs it before shipping CACHE_DIR): manifest,
                                    every group's children present, a launcher, no absolute paths.
  verify [--random-bursts N] [--ungated] PYTHON LOG RECIPE...
                                    serve each recipe with the wheel's own defaults (no TRITON_* in the environment, so
                                    an installed TRITON_CACHE_ONLY wheel uses its shipped cache, gated) and send the
                                    VERIFY matrix: other seeds and values than RECORD. Any blocked build, failed
                                    request or dead engine fails. --random-bursts sends the first N of its 60 random
                                    bursts (the structured-output and image bursts always go); tuned/test_tier.py
                                    uses it for its shorter tiers.

The RECORD matrix (measured 2026-12-04 on Nemotron-3-Nano-4B): prompt lengths around 1, 16 and
powers of two (Triton specializes ints by ==1, %16, other) at batch 1/3/16/17, every subset of the core sampling
features (the others alone and paired with each) at batch 1/16/17, logprobs 0..20 (TOPK_BLOCK_SIZE = next_pow2(logprobs) is a constexpr), structured output, and
images for recipes that take them. Serve arguments change the kernel set (--max-model-len, --max-num-seqs), so a
recording supports its recipe's arguments only. Not recorded: speculative decoding, LoRA, watermarking, thinking
budget, prompt embeddings; requests using them fail on a TRITON_CACHE_ONLY wheel.

Recipe files: "# comment" lines, then "model <hf id>", optional "revision <sha>", "args <vllm serve arguments>",
optional "inputs image".

Usage: python tuned/record_triton_cache.py {record,merge,check,verify} ...
"""

import base64
import hashlib
import itertools
import json
import logging
import os
import random
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "common-py"))
from tuned_common.mem_guard import MemGuard  # noqa: E402
from tuned_common.mem_guard_options import MemGuardOptions  # noqa: E402

logger = logging.getLogger(__name__)

LAUNCHER_DIR = "_launchers"
LAUNCHER_PREFIX = "cuda_utils."
KEPT_SUFFIXES = (".cubin", ".json")
MANIFEST = "manifest.json"
VERIFY_RANDOM_BURSTS = 60
ENV_PREFIXES = ("TRITON_", "DG_", "TILELANG_")
# What a blocked build leaves in the server log: Triton's and TileLang's exceptions, the DeepGEMM stub's message.
BLOCKED_MARKERS = ("TritonBuildBlocked", "TilelangCompileBlocked", "a DeepGEMM kernel would be compiled")
DEEPGEMM_DIR = "_deepgemm"
TILELANG_DIR = "_tilelang"
DG_COMMITTED = ".committed"
DG_KEPT = (DG_COMMITTED, "kernel.cubin")
TL_SKIPPED_DIRS = ("tmp", ".staging")
TL_BINARY_SUFFIXES = (".so", ".cubin")


class recipe:
    """One model and the serve arguments it is recorded and supported with."""

    def __init__(self, path: Path) -> None:
        self.name = path.stem
        self.model = ""
        self.revision: str | None = None
        self.args: list[str] = []
        self.image = False
        for raw in path.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            key, _, value = line.partition(" ")
            if key == "model":
                self.model = value.strip()
            elif key == "revision":
                self.revision = value.strip()
            elif key == "args":
                self.args = value.split()
            elif key == "inputs" and value.strip() == "image":
                self.image = True
            else:
                raise ValueError(f"{path}: unknown line {raw!r}")
        if not self.model:
            raise ValueError(f"{path}: no model line")

    def serve_command(self, python: Path, port: int) -> list[str]:
        """vllm serve for this recipe, served as model name "m"."""
        cmd = [str(python), "-I", "-m", "vllm.entrypoints.cli.main", "serve", self.model,
               "--served-model-name", "m", "--port", str(port), *self.args]
        if self.revision:
            cmd += ["--revision", self.revision]
        return cmd


class served_model:
    """A vllm serve process in its own session under tuned_common's MemGuard: stopped if MemAvailable drops below
    the variant's GPU_TUNED_MEM_FLOOR_GIB (tuned/common-data/devices/<variant>.conf, 16 GiB on gb10).

    The variant is env's GPU_TUNED_VARIANT, which tuned/env.sh exports; there is no default (ValueError)."""

    def __init__(self, command: list[str], env: dict[str, str], log: Path) -> None:
        variant = env.get("GPU_TUNED_VARIANT")
        if not variant:
            raise ValueError("GPU_TUNED_VARIANT is not set: run through a script that sources tuned/env.sh <variant>, "
                             "which picks the memory floor the server is stopped at")
        self.port = int(command[command.index("--port") + 1])
        self.log = log
        self.guard = MemGuard(MemGuardOptions(MemGuardOptions.variant_floor_kib(variant), grace_s=60))
        self.proc = self.guard.start(command, log, env, cwd="/")

    @staticmethod
    def free_port() -> int:
        """A TCP port nothing listens on now."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]

    def wait_ready(self, timeout_s: float) -> bool:
        """True once /health answers; False if the server exits or the timeout passes."""
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.proc.poll() is not None:
                return False
            if self.alive():
                return True
            time.sleep(2)
        return False

    def alive(self) -> bool:
        """True if /health answers 200."""
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=5) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError):
            return False

    def request(self, path: str, body: dict | None) -> tuple[int, dict]:
        """POST body (GET if None) to path; the HTTP status and the JSON reply (empty on failure)."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=data,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
        except (urllib.error.URLError, OSError, ValueError):
            return 0, {}

    def stop(self) -> None:
        """SIGTERM the session, SIGKILL after 60 s (a no-op for a server already gone); closes the log."""
        if self.proc.poll() is None:
            self.guard.stop(why="the recipe is done")
        self.guard.wait()


class request_matrix:
    """The requests sent to a served model: RECORD to build the cache, VERIFY to test it."""

    LENGTHS = (1, 2, 15, 16, 17, 31, 32, 33, 100, 255, 256, 257, 1000, 2047)
    TEXT = ("The history of computing spans mechanical calculators, vacuum tubes, transistors and integrated "
            "circuits; each step made machines smaller, faster and cheaper, and each changed what people built. ")
    # The features that pick sampler kernels: every subset of these is recorded. The rest of features() are recorded
    # alone and paired with each of these.
    CORE = ("top_k", "top_p", "min_p", "penalties", "logprobs", "logit_bias")
    SCHEMA = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
              "required": ["name", "age"]}

    def __init__(self, server: served_model) -> None:
        status, models = server.request("/v1/models", None)
        if status != 200:
            raise RuntimeError(f"/v1/models answered {status}")
        self.max_len = int(models["data"][0]["max_model_len"])
        status, tok = server.request("/tokenize", {"model": "m", "prompt": self.TEXT * 300})
        if status != 200 or not tok.get("tokens"):
            raise RuntimeError(f"/tokenize answered {status}")
        self.tokens: list[int] = tok["tokens"]
        self.lengths = [n for n in self.LENGTHS if n <= self.max_len - 64]

    def prompt(self, n: int, offset: int) -> list[int]:
        """n token ids of real text, starting offset tokens in."""
        ids = self.tokens
        return [ids[(offset + i) % len(ids)] for i in range(n)]

    def features(self, rng: random.Random, wide: bool) -> dict[str, dict]:
        """One random value per sampling feature; wide draws from ranges RECORD did not use."""
        tok = self.tokens
        return {
            "top_k": {"top_k": rng.choice([1, 2, 5, 16, 17, 20, 32, 50, 100] + ([7, 33, 64, 200] if wide else []))},
            "top_p": {"top_p": rng.choice([0.1, 0.5, 0.9, 0.99] + ([0.3, 0.75, 0.95] if wide else []))},
            "min_p": {"min_p": rng.choice([0.01, 0.05, 0.2] + ([0.1, 0.5] if wide else []))},
            "penalties": {"presence_penalty": rng.uniform(-1, 1), "frequency_penalty": rng.uniform(-1, 1),
                          "repetition_penalty": rng.uniform(0.8, 1.5)},
            "logprobs": {"logprobs": rng.randint(0, 20)},
            "prompt_logprobs": {"prompt_logprobs": rng.randint(0, 5)},
            "logit_bias": {"logit_bias": {str(tok[rng.randrange(len(tok))]): rng.uniform(-10, 10)}},
            "n": {"n": rng.randint(2, 4)},
            "seed": {"seed": rng.randint(0, 10_000)},
            "min_tokens": {"min_tokens": rng.randint(1, 4)},
            "stop": {"stop": [" the", "."]},
            "allowed_token_ids": {"allowed_token_ids": sorted({tok[rng.randrange(len(tok))] for _ in range(8)})},
        }

    def completion(self, n: int, offset: int, max_tokens: int, extra: dict) -> tuple[str, dict]:
        body = {"prompt": self.prompt(n, offset), "max_tokens": max_tokens, **extra}
        # Only requests vLLM accepts: it rejects n > 1 with greedy sampling, and min_tokens above max_tokens.
        if body.get("n", 1) > 1 and body.get("temperature", 1.0) == 0.0:
            body["temperature"] = 0.8
        body["max_tokens"] = max(body["max_tokens"], body.get("min_tokens", 0))
        return ("/v1/completions", body)

    def structured(self) -> tuple[str, dict]:
        return ("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Give a name and an age as JSON."}], "max_tokens": 32,
            "temperature": 0.0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "p", "schema": self.SCHEMA}}})

    def image(self, size: int) -> tuple[str, dict]:
        return ("/v1/chat/completions", {
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + png_image.make(size)}},
                {"type": "text", "text": "Describe the picture."}]}],
            "max_tokens": 16, "temperature": 0.0})

    def record_bursts(self, image: bool) -> list[list[tuple[str, dict]]]:
        """RECORD: shapes, feature combinations at batch 1/16/17, logprobs 0..20, structured output, images."""
        rng = random.Random(0)
        bursts = []
        singles = [{"temperature": 0.0}, {"temperature": 0.8, "top_p": 0.9}, {"temperature": 0.8, "top_k": 20}]
        for c in (1, 3, 16, 17):
            bursts.append([self.completion(self.lengths[i % len(self.lengths)], i, 8 + (i % 3) * 8,
                                           singles[(i + c) % len(singles)]) for i in range(c)])
        bursts += [[self.completion(n, 0, 8, {"temperature": 0.0})] for n in self.lengths]
        core = list(self.CORE)
        others = [name for name in self.features(rng, wide=False) if name not in self.CORE]
        combos = [c for k in range(len(core) + 1) for c in itertools.combinations(core, k)]
        combos += [(o,) for o in others] + [(o, c) for o in others for c in core]
        for combo in combos:
            for batch in (1, 16, 17):
                extra: dict = {"temperature": 0.8 if combo else 0.0}
                for name in combo:
                    extra.update(self.features(rng, wide=False)[name])
                bursts.append([self.completion(17 + i, i, 4, extra) for i in range(batch)])
        for lp in range(21):
            for batch in (1, 17):
                bursts.append([self.completion(16, i, 4, {"logprobs": lp}) for i in range(batch)])
        for batch in (1, 3, 17):
            bursts.append([self.structured() for _ in range(batch)])
        if image:
            for batch in (1, 3, 16):
                bursts.append([self.image(32 + 16 * (i % 4)) for i in range(batch)])
        return bursts

    def verify_bursts(self, image: bool, random_bursts: int = VERIFY_RANDOM_BURSTS) -> list[list[tuple[str, dict]]]:
        """VERIFY: seeded random requests with values RECORD did not send, plus structured output and images. The
        first random_bursts of the seeded sequence, so a shorter run sends a prefix of the full one."""
        rng = random.Random(20261204)
        names = list(self.features(rng, wide=True))
        bursts = []
        for _ in range(random_bursts):
            burst = []
            for i in range(rng.choice([1, 2, 3, 5, 8, 13, 16, 17, 24, 33])):
                extra: dict = {"temperature": rng.choice([0.0, 0.3, 0.7, 1.0, 1.5])}
                for name in rng.sample(names, rng.randint(0, 5)):
                    extra.update(self.features(rng, wide=True)[name])
                burst.append(self.completion(rng.randint(1, min(3000, self.max_len - 64)), rng.randint(0, 999),
                                             rng.randint(1, 40), extra))
            bursts.append(burst)
        bursts.append([self.structured() for _ in range(5)])
        if image:
            bursts.append([self.image(24 + 8 * i) for i in range(5)])
        return bursts


class png_image:
    """A small RGB PNG built with zlib, so no imaging library is needed."""

    @staticmethod
    def make(size: int) -> str:
        """Base64 of a size x size gradient PNG."""
        rows = b"".join(
            b"\x00" + b"".join(bytes((x * 255 // size, y * 255 // size, 128)) for x in range(size))
            for y in range(size)
        )

        def chunk(kind: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
               + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
        return base64.b64encode(png).decode()


class matrix_run:
    """Sends bursts to a server, each burst's requests at once, and counts the outcome."""

    def __init__(self, server: served_model) -> None:
        self.server = server
        self.ok = 0
        self.failed: dict[int, int] = {}
        self.rejections: set[str] = set()

    def send(self, bursts: list[list[tuple[str, dict]]]) -> None:
        for burst in bursts:
            if not self.server.alive():
                self.failed[-1] = self.failed.get(-1, 0) + sum(len(b) for b in bursts)
                return
            statuses: list[int] = []
            lock = threading.Lock()

            def one(path: str, body: dict) -> None:
                status, reply = self.server.request(path, {"model": "m", **body})
                with lock:
                    statuses.append(status)
                    if status == 400:
                        error = reply.get("error", {})
                        self.rejections.add(str(error.get("message", reply))[:160])

            threads = [threading.Thread(target=one, args=req) for req in burst]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for status in statuses:
                if status == 200:
                    self.ok += 1
                else:
                    self.failed[status] = self.failed.get(status, 0) + 1


class triton_cache_tool:
    """The four subcommands."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def recipes(self, names: list[str]) -> list[recipe]:
        """Recipe files by name (tuned/triton_cache_recipes/<name>.txt) or path."""
        found = []
        for name in names:
            path = Path(name)
            if not path.exists():
                path = self.repo_root / "tuned" / "triton_cache_recipes" / f"{name}.txt"
            found.append(recipe(path))
        return found

    @staticmethod
    def base_env() -> dict[str, str]:
        """The caller's environment without TRITON_*, DG_* or TILELANG_* variables."""
        return {k: v for k, v in os.environ.items() if not k.startswith(ENV_PREFIXES)}

    def record(self, python: Path, out: Path, names: list[str]) -> int:
        for r in self.recipes(names):
            cache = out / "recipes" / r.name
            if cache.exists():
                logger.error("%s exists; record into an empty directory", cache)
                return 1
            cache.mkdir(parents=True)
            env = self.base_env()
            env.update(TRITON_CACHE_MANAGER="triton.runtime.cache:FileCacheManager", TRITON_CACHE_DIR=str(cache),
                       TRITON_STORE_BINARY_ONLY="1", TRITON_DISABLE_LINE_INFO="1", **self.bundled_ptxas(python))
            env.update(DG_JIT_CACHE_DIR=str(out / "deepgemm" / r.name),
                       TILELANG_CACHE_DIR=str(out / "tilelang" / r.name))
            server = served_model(r.serve_command(python, served_model.free_port()), env, out / f"{r.name}.log")
            start = time.time()
            try:
                if not server.wait_ready(3600):
                    logger.error("%s: the server did not start; see %s", r.name, server.log)
                    return 1
                ready_s = time.time() - start
                run = matrix_run(server)
                run.send(request_matrix(server).record_bursts(r.image))
                alive = server.alive()
            finally:
                server.stop()
            cubins = sum(1 for _ in cache.rglob("*.cubin"))
            summary = {"recipe": r.name, "model": r.model, "revision": r.revision, "args": r.args,
                       "architectures": self.architectures(python, r, env),
                       "ready_s": round(ready_s, 1), "ok": run.ok, "failed": run.failed, "alive_after": alive,
                       "cubins": cubins}
            (out / f"{r.name}.json").write_text(json.dumps(summary, indent=1) + "\n")
            logger.info("recorded %s", json.dumps(summary))
            if run.failed or not alive:
                logger.error("%s: requests failed while recording; see %s", r.name, server.log)
                return 1
        return 0

    def merge(self, out: Path, built_wheel: Path, python: Path) -> int:
        dest = out / "cache"
        if dest.exists():
            logger.error("%s exists; merge into a fresh directory", dest)
            return 1
        # Before anything is copied: the toolkit the DeepGEMM kernels must have been compiled with.
        release = self.wheel_nvcc_release(built_wheel.name)
        if release is None:
            return 1
        recipe_dirs = sorted(p for p in (out / "recipes").iterdir() if p.is_dir())
        if not recipe_dirs:
            logger.error("nothing recorded under %s", out / "recipes")
            return 1
        dest.mkdir()
        launchers: dict[str, bytes] = {}
        conflicts = 0
        for rdir in recipe_dirs:
            for key_dir in sorted(p for p in rdir.iterdir() if p.is_dir()):
                for f in sorted(key_dir.iterdir()):
                    if f.name.startswith(LAUNCHER_PREFIX):
                        launchers.setdefault(f.name, f.read_bytes())
                        continue
                    if not f.name.endswith(KEPT_SUFFIXES):
                        continue
                    data = self.clean(f)
                    target = dest / key_dir.name / f.name
                    if target.exists():
                        if target.read_bytes() != data:
                            # Autotune results can differ run to run; the first recording wins.
                            conflicts += 1
                        continue
                    target.parent.mkdir(exist_ok=True)
                    target.write_bytes(data)
        if not launchers:
            logger.error("no %s* launcher was recorded", LAUNCHER_PREFIX)
            return 1
        (dest / LAUNCHER_DIR).mkdir()
        for name, data in launchers.items():
            launcher = dest / LAUNCHER_DIR / name
            launcher.write_bytes(data)
            # Its symbol table names the C source in the recording venv; the dynamic symbols stay. The same path is
            # also a __FILE__ string in .rodata, which Triton's gpuAssert takes and never uses (driver.c, 3.8.0).
            subprocess.run(["strip", "--strip-unneeded", str(launcher)], check=True)
            launcher.write_bytes(self.drop_prefix(launcher.read_bytes(), self.venv_root(python)))
        triton_version = subprocess.run(
            [str(python), "-I", "-c", "import importlib.metadata as m; print(m.version('triton'))"],
            capture_output=True, text=True, check=True, cwd="/").stdout.strip()
        manifest = {
            "built_wheel": built_wheel.name,
            "built_wheel_sha256": hashlib.sha256(built_wheel.read_bytes()).hexdigest(),
            "triton": triton_version,
            "ptxas_blackwell": subprocess.run(
                [self.bundled_ptxas(python)["TRITON_PTXAS_BLACKWELL_PATH"], "--version"], capture_output=True,
                text=True, check=False).stdout.strip().splitlines()[-1:],
            "recipes": [json.loads((out / f"{d.name}.json").read_text()) for d in recipe_dirs],
            "autotune_conflicts_first_kept": conflicts,
        }
        manifest["deepgemm"] = self.merge_deepgemm(out, dest, release, built_wheel.name)
        manifest["tilelang"] = self.merge_tilelang(out, dest, python)
        if manifest["deepgemm"] is None or manifest["tilelang"] is None:
            return 1
        (dest / MANIFEST).write_text(json.dumps(manifest, indent=1) + "\n")
        roots = [str(out.resolve()), self.venv_root(python), str(Path.home())]
        problems = self.find_paths(dest, roots)
        if problems:
            for p in problems[:10]:
                logger.error("still names a recording path: %s", p)
            return 1
        logger.info("merged %d recipes into %s: %d cubins, %d launcher(s), %d autotune conflicts (first kept)",
                    len(recipe_dirs), dest, sum(1 for _ in dest.rglob("*.cubin")), len(launchers), conflicts)
        return self.check(dest)

    def wheel_nvcc_release(self, wheel_name: str) -> str | None:
        """TOOLKIT_NVCC_RELEASE of the toolkit a tuned wheel's label names ("+gb10.cu134." -> toolkits/cu134.env,
        with toolkits/gb10-cu134.env on top), as gpu_tuned_verify_toolkit checks the build's nvcc. None if the name
        carries no variant and toolkit, or no toolkit file defines it (logged: both are required for a tuned wheel)."""
        match = re.search(r"\+([a-z0-9_-]+)\.(cu\d+)\.", wheel_name)
        if match is None:
            logger.error("%s carries no +<variant>.cu<NNN>. label (for example +gb10.cu134.202612200119): the variant "
                         "and CUDA toolkit are required to check the DeepGEMM kernels; merge the wheel tuned/build.sh "
                         "made", wheel_name)
            return None
        common_py = str(self.repo_root / "tuned" / "common-py")
        if common_py not in sys.path:
            sys.path.insert(0, common_py)
        from tuned_common.toolkit_spec import ToolkitSpec

        try:
            values = ToolkitSpec.read(self.repo_root / "tuned" / "common-data", match.group(1), match.group(2))
        except ValueError as err:
            logger.error("%s names variant %s and toolkit %s, which tuned/common-data does not define: %s",
                         wheel_name, match.group(1), match.group(2), err)
            return None
        return values["TOOLKIT_NVCC_RELEASE"]

    def merge_deepgemm(self, out: Path, dest: Path, release: str, wheel_name: str) -> dict | None:
        """Committed DeepGEMM kernels of every recipe into dest/_deepgemm/cache/, the nvcc stub and its version.
        None if the recipes were recorded with different nvcc versions (each is part of every key), or with an nvcc
        of another release than the TOOLKIT_NVCC_RELEASE of the toolkit the wheel's label names: a recording run
        without tuned/env.sh finds nvcc through PATH or /usr/local/cuda, which can be another toolkit."""
        home = dest / DEEPGEMM_DIR
        (home / "cache").mkdir(parents=True)
        versions: set[str] = set()
        kernels = 0
        for entry in sorted((out / "deepgemm").glob(f"*/cache/*/{DG_COMMITTED}")):
            entry = entry.parent
            target = home / "cache" / entry.name
            versions.add(json.loads((entry / "meta.json").read_text())["compiler_info"]["version"])
            if target.exists():
                continue
            target.mkdir()
            for name in DG_KEPT:
                shutil.copyfile(entry / name, target / name)
            kernels += 1
        if len(versions) > 1:
            logger.error("DeepGEMM kernels were recorded with %d nvcc versions; record again with one", len(versions))
            return None
        if versions and f"release {release}," not in next(iter(versions)):
            recorded = next(iter(versions)).strip().splitlines()[-2:]
            logger.error("DeepGEMM kernels were recorded with %r, not the CUDA %s toolkit of %s "
                         "(TOOLKIT_NVCC_RELEASE); record again through tuned/triton_cache.sh, which loads "
                         "tuned/env.sh", recorded, release, wheel_name)
            return None
        stub = home / "nvcc"
        shutil.copyfile(self.repo_root / "tuned" / "deepgemm_nvcc_stub.py", stub)
        stub.chmod(0o755)
        version = versions.pop() if versions else None
        if version is not None:
            (home / "nvcc_version.txt").write_text(version)
        return {"kernels": kernels, "nvcc_version": version}

    def merge_tilelang(self, out: Path, dest: Path, python: Path) -> dict | None:
        """Every recipe's TileLang cache into dest/_tilelang/, without its tmp and staging dirs; binaries lose the
        recording venv's prefix (nvcc -lineinfo puts include dirs in the embedded cubin's line table)."""
        home = dest / TILELANG_DIR
        home.mkdir()
        kernels = 0
        for rdir in sorted(p for p in (out / "tilelang").glob("*") if p.is_dir()):
            for f in sorted(rdir.rglob("*")):
                rel = f.relative_to(rdir)
                if not f.is_file() or any(part in TL_SKIPPED_DIRS for part in rel.parts):
                    continue
                target = home / rel
                if target.exists():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                data = f.read_bytes()
                if f.name.endswith(TL_BINARY_SUFFIXES):
                    data = self.drop_prefix(data, self.venv_root(python))
                target.write_bytes(data)
                target.chmod(f.stat().st_mode & 0o777)
                kernels += f.name == "executable.so"
        tilelang_version = subprocess.run(
            [str(python), "-I", "-c", "import importlib.metadata as m; print(m.version('tilelang'))"],
            capture_output=True, text=True, check=False, cwd="/").stdout.strip()
        if kernels and not tilelang_version:
            logger.error("%d TileLang kernels recorded, but %s cannot report its tilelang version; it is part of "
                         "every TileLang cache key and package.sh checks it against the pin", kernels, python)
            return None
        return {"kernels": kernels, "version": tilelang_version or None}

    @staticmethod
    def architectures(python: Path, r: recipe, env: dict[str, str]) -> list[str]:
        """The model's config.json architectures, read from the local Hugging Face cache; [] for a checkpoint with no
        config.json (Mistral format: params.json, which names no architecture). Recorded as metadata only."""
        code = ("import json, sys; from huggingface_hub import hf_hub_download; "
                "from huggingface_hub.errors import EntryNotFoundError\n"
                "try:\n    c = json.load(open(hf_hub_download(sys.argv[1], 'config.json', revision=sys.argv[2] or None)))\n"
                "except EntryNotFoundError:\n    c = {}\n"
                "print(json.dumps(c.get('architectures') or []))")
        out = subprocess.run([str(python), "-I", "-c", code, r.model, r.revision or ""], capture_output=True,
                             text=True, check=True, cwd="/", env={**env, "HF_HUB_OFFLINE": "1"}).stdout
        return json.loads(out)

    @staticmethod
    def bundled_ptxas(python: Path) -> dict[str, str]:
        """TRITON_PTXAS_*PATH naming the ptxas in python's triton wheel, as the gated wheel defaults them (every
        kernel key holds `ptxas --version`; flashinfer.triton would otherwise pick the ptxas on PATH)."""
        probe = ("import importlib.util, os; s = importlib.util.find_spec('triton'); "
                 "print(os.path.join(list(s.submodule_search_locations)[0], 'backends', 'nvidia', 'bin'))")
        bin_dir = subprocess.run([str(python), "-I", "-c", probe], capture_output=True, text=True, check=True,
                                 cwd="/").stdout.strip()
        return {"TRITON_PTXAS_PATH": os.path.join(bin_dir, "ptxas"),
                "TRITON_PTXAS_BLACKWELL_PATH": os.path.join(bin_dir, "ptxas-blackwell")}

    @staticmethod
    def venv_root(python: Path) -> str:
        """The venv directory of python (bin/python is a link out of the venv, so it is not resolved)."""
        return str(Path(python).absolute().parent.parent)

    @staticmethod
    def drop_prefix(data: bytes, prefix: str) -> bytes:
        """Each NUL-terminated string starting with prefix + "/", with the prefix removed and NUL-padded in place."""
        needle = prefix.encode() + b"/"
        at = data.find(needle)
        while at != -1:
            end = data.index(b"\0", at)
            rest = data[at + len(needle) : end]
            data = data[:at] + rest + b"\0" * (end - at - len(rest)) + data[end:]
            at = data.find(needle, at + 1)
        return data

    @staticmethod
    def clean(f: Path) -> bytes:
        """A cache file with the recording's paths removed: group children by name, extern_libs by file name."""
        data = f.read_bytes()
        if not f.name.endswith(".json"):
            return data
        doc = json.loads(data)
        if f.name.startswith("__grp__"):
            children = [c for c in doc["child_paths"] if c.endswith(KEPT_SUFFIXES)]
            doc["child_paths"] = {c: c for c in children}
        elif isinstance(doc, dict) and "extern_libs" in doc:
            doc["extern_libs"] = [[name, Path(path).name] for name, path in doc["extern_libs"]]
        return json.dumps(doc).encode()

    @staticmethod
    def find_paths(cache: Path, roots: list[str]) -> list[str]:
        """Files in cache whose bytes contain any of roots."""
        needles = [r.encode() for r in roots if r and r != "/"]
        return [str(f) for f in cache.rglob("*") if f.is_file() and any(n in f.read_bytes() for n in needles)]

    def check(self, cache: Path) -> int:
        problems = []
        manifest = cache / MANIFEST
        if not manifest.is_file():
            problems.append(f"no {MANIFEST}")
        if not any((cache / LAUNCHER_DIR).glob(LAUNCHER_PREFIX + "*")):
            problems.append(f"no {LAUNCHER_DIR}/{LAUNCHER_PREFIX}* launcher")
        groups = 0
        for grp in cache.glob("*/__grp__*"):
            groups += 1
            children = json.loads(grp.read_text()).get("child_paths", {})
            for child, value in children.items():
                if value != child or "/" in child:
                    problems.append(f"{grp}: child {child!r} is listed with a path")
                if not (grp.parent / child).is_file():
                    problems.append(f"{grp}: child {child} is missing")
        if not groups:
            problems.append("no kernel groups")
        problems += self.check_deepgemm_tilelang(cache)
        # Paths can only be seen in the JSON files here (cubins are binary; merge searched every file for the
        # recording's own directories).
        for f in cache.rglob("*.json"):
            if b'"/' in f.read_bytes():
                problems.append(f"{f}: holds an absolute path")
        for p in problems[:20]:
            logger.error("%s", p)
        if problems:
            return 1
        logger.info("check passed: %s (%d kernel groups)", cache, groups)
        return 0

    @staticmethod
    def check_deepgemm_tilelang(cache: Path) -> list[str]:
        """Problems with cache/_deepgemm and cache/_tilelang: every DeepGEMM kernel committed with its cubin, an
        executable stub and, with kernels, the version it answers; every TileLang kernel complete."""
        problems = []
        home = cache / DEEPGEMM_DIR
        stub = home / "nvcc"
        if not (stub.is_file() and os.access(stub, os.X_OK)):
            problems.append(f"no executable {DEEPGEMM_DIR}/nvcc")
        entries = [p for p in (home / "cache").glob("*") if p.is_dir()]
        for entry in entries:
            problems += [f"{entry}: no {name}" for name in DG_KEPT if not (entry / name).is_file()]
        if entries and not (home / "nvcc_version.txt").is_file():
            problems.append(f"{DEEPGEMM_DIR}: kernels but no nvcc_version.txt")
        tl = cache / TILELANG_DIR
        if not tl.is_dir():
            problems.append(f"no {TILELANG_DIR}")
        for so in tl.rglob("executable.so"):
            problems += [f"{so.parent}: no {name}" for name in ("params.pkl", "device_kernel.cu", "host_kernel.cu")
                         if not (so.parent / name).is_file()]
        return problems

    def verify(self, python: Path, log: Path, names: list[str], random_bursts: int = VERIFY_RANDOM_BURSTS,
               gated: bool = True) -> int:
        """Serve each recipe in order with the VERIFY matrix and stop at the first failure (the rest are written as
        SKIP lines). gated: the installed wheel must default to its shipped kernels, gated; False for a wheel that
        ships none (pre_package_test.sh, before packaging), where kernels may compile and only serving is checked."""
        gate_used = self.gate_default(python)
        if gated and not gate_used:
            logger.error("the installed vllm does not default Triton, DeepGEMM and TileLang to its shipped kernels "
                         "(TRITON_CACHE_ONLY, DEEPGEMM_TILELANG_CACHE_ONLY)")
            with open(log, "w") as out:
                out.writelines(f"SKIP {n}: not run, the installed wheel is not gated\n" for n in names)
            return 1
        recipes = self.recipes(names)
        with open(log, "w") as out:
            for i, r in enumerate(recipes):
                server_log = log.with_name(f"{log.stem}.{r.name}.server.log")
                server = served_model(r.serve_command(python, served_model.free_port()), self.base_env(), server_log)
                try:
                    ready = server.wait_ready(3600)
                    run = matrix_run(server)
                    if ready:
                        run.send(request_matrix(server).verify_bursts(r.image, random_bursts))
                    alive = server.alive()
                finally:
                    server.stop()
                text = server_log.read_text(errors="replace")
                blocked = sum(text.count(m) for m in BLOCKED_MARKERS)
                # The matrix sends only valid requests, so any failure counts (rejected= names a 400's reason).
                passed = ready and alive and not blocked and not run.failed and run.ok > 0
                line = (f"{'PASS' if passed else 'FAIL'} {r.name}: ready={ready} ok={run.ok} failed={run.failed} "
                        f"alive_after={alive} blocked={blocked} gate_default={gate_used} "
                        f"rejected={sorted(run.rejections)}")
                out.write(line + "\n")
                logger.info("%s", line)
                if not passed:
                    out.writelines(f"SKIP {s.name}: not run, {r.name} failed first\n" for s in recipes[i + 1:])
                    return 1
        return 0

    @staticmethod
    def gate_default(python: Path) -> bool:
        """True if importing the installed vllm defaults Triton to the shipped cache, gated."""
        probe = ("import os, vllm; print(os.environ.get('TRITON_CACHE_MANAGER', '')); "
                 "print(os.environ.get('TRITON_CACHE_DIR', '')); print(os.environ.get('DG_JIT_NVCC_COMPILER', '')); "
                 "print(os.environ.get('TILELANG_CACHE_DIR', ''))")
        env = triton_cache_tool.base_env()
        out = subprocess.run([str(python), "-I", "-c", probe], capture_output=True, text=True, env=env, cwd="/")
        lines = out.stdout.split("\n")
        return (out.returncode == 0 and len(lines) > 3
                and lines[0] == "vllm.ext.triton_gate:TritonCacheOnlyManager"
                and lines[1].endswith("/vllm/tuned_triton_cache") and Path(lines[1], MANIFEST).is_file()
                and lines[2] == str(Path(lines[1], DEEPGEMM_DIR, "nvcc"))
                and lines[3] == str(Path(lines[1], TILELANG_DIR)))

    def main(self, argv: list[str]) -> int:
        if len(argv) < 2:
            print(__doc__, file=sys.stderr)
            return 2
        cmd, args = argv[1], argv[2:]
        if cmd == "record" and len(args) >= 3:
            return self.record(Path(args[0]), Path(args[1]), args[2:])
        if cmd == "merge" and len(args) == 3:
            return self.merge(Path(args[0]), Path(args[1]), Path(args[2]))
        if cmd == "check" and len(args) == 1:
            return self.check(Path(args[0]))
        if cmd == "verify":
            bursts, gated = VERIFY_RANDOM_BURSTS, True
            while args[:1] in (["--random-bursts"], ["--ungated"]):
                if args[0] == "--ungated":
                    gated, args = False, args[1:]
                elif len(args) > 1 and args[1].isdigit():
                    bursts, args = int(args[1]), args[2:]
                else:
                    break
            if len(args) >= 3 and not args[0].startswith("--"):
                return self.verify(Path(args[0]), Path(args[1]), args[2:], bursts, gated)
        print(__doc__, file=sys.stderr)
        return 2


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    sys.exit(triton_cache_tool(Path(__file__).resolve().parents[1]).main(sys.argv))
