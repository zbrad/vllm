#!/usr/bin/env python3
"""Stands in for nvcc for DeepGEMM in a tuned wheel (zbrad/vllm tuned-builds).

tuned/record_triton_cache.py merge copies this file to
vllm/tuned_triton_cache/_deepgemm/nvcc, beside nvcc_version.txt (the recording's
`nvcc --version`), and the wheel's DG_JIT_NVCC_COMPILER names it
(TunedFlags.DEEPGEMM_TILELANG_CACHE_ONLY). DeepGEMM runs `nvcc --version` once and
hashes the text into every kernel's cache key, so answering with the recording's
text makes the shipped kernels' keys match on any toolkit. Any other call is a
compile, which this build refuses, naming the kernel source DeepGEMM generated.
"""

from pathlib import Path
from sys import argv, exit, stderr, stdout


class DeepgemmNvccStub:
    """`--version` from the recording; every other call fails."""

    @staticmethod
    def main(args: list[str]) -> int:
        version = Path(__file__).resolve().with_name("nvcc_version.txt")
        if args == ["--version"]:
            if not version.is_file():
                stderr.write("tuned build: this wheel ships no DeepGEMM kernels\n")
                return 1
            stdout.write(version.read_text())
            return 0
        source = next((a for a in args if a.endswith(".cu")), "")
        kernel = Path(source).read_text().strip() if Path(source).is_file() else ""
        stderr.write(
            "tuned build: a DeepGEMM kernel would be compiled at run time; this build"
            " runs the DeepGEMM kernels it ships only"
            " (TunedFlags.DEEPGEMM_TILELANG_CACHE_ONLY). Kernel source:\n"
            f"{kernel}\n"
        )
        return 1


if __name__ == "__main__":
    exit(DeepgemmNvccStub.main(argv[1:]))
