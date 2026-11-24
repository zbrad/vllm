"""Export the skinny GEMM CuTe DSL units listed in tuned/cutedsl_units/ as pre-built kernels.

tuned/package.sh runs this with the build venv's python, on a GPU of the variant's arch, before it checks the wheel's
device code: each unit is compiled once here (cute.compile, ptxas) and linked into OUT_DIR/<unit>.so, which the wheel
ships in vllm/ext/model_executor/kernels/linear/skinny_gemm_prebuilt/ and SkinnyGemmPrebuiltExt loads at run time.
The kernels come from the installed vllm, which package.sh has checked is the build commit.

cuobjdump reports no device code in these files: CuTe DSL embeds the cubin as data, not as a fatbin section. So each
file is checked here instead: it must embed at least one CUDA ELF (e_machine 190), every one for ARCH's SM number, and
no PTX text (".target sm_" or ".version "). The SM number is bits 8-15 of the ELF e_flags; that layout was read off the
wheel's own sm_121a cubins (cuobjdump -xelf, e_flags 0x6007902 on both), not from a published spec.

Each list file has one unit name per line (blank lines and # comments ignored), as logged by a run that compiled it:
"Skinny GEMM unit <name> is not pre-built; compiling it."

Usage: python export_cutedsl_kernels.py ARCH OUT_DIR LIST_FILE...    (ARCH as cuobjdump spells it, e.g. 121a)
"""

import logging
import re
import struct
import sys
from pathlib import Path

logger = logging.getLogger(__name__)


class export_cutedsl_kernels:
    """Compile and export each listed skinny GEMM unit once."""

    EM_CUDA: int = 190
    PTX_MARKERS: tuple[bytes, ...] = (b".target sm_", b".version ")

    def check_device_code(self, lib: Path, arch: str) -> str | None:
        """None if lib embeds only SASS for arch; otherwise what is wrong."""
        sm = int(re.fullmatch(r"(\d+)[a-z]?", arch).group(1))
        data = lib.read_bytes()
        found = 0
        at = data.find(b"\x7fELF")
        while at != -1:
            is_64 = data[at + 4] == 2
            if is_64 and struct.unpack_from("<H", data, at + 18)[0] == self.EM_CUDA:
                flags = struct.unpack_from("<I", data, at + 0x30)[0]
                if (flags >> 8) & 0xFF != sm:
                    return f"embedded CUDA ELF at offset {at} is for sm_{(flags >> 8) & 0xFF}, not sm_{sm}"
                found += 1
            at = data.find(b"\x7fELF", at + 4)
        if not found:
            return "no embedded CUDA ELF"
        for marker in self.PTX_MARKERS:
            if marker in data:
                return f"embeds PTX text ({marker.decode().strip()})"
        return None

    def read_units(self, lists: list[Path]) -> list[str]:
        """Unit names from the list files, deduplicated, in first-seen order."""
        units: dict[str, None] = {}
        for path in lists:
            for line in path.read_text().splitlines():
                line = line.split("#", 1)[0].strip()
                if line:
                    units[line] = None
        return list(units)

    def run(self, arch: str, out_dir: Path, lists: list[Path]) -> int:
        from vllm.ext.model_executor.kernels.linear.skinny_gemm_prebuilt_ext import (
            SkinnyGemmPrebuiltExt,
        )
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
            ShapeDynamicSkinnyGemm,
        )

        units = self.read_units(lists)
        if not units:
            logger.error("no units listed in %s", ", ".join(map(str, lists)))
            return 1
        gemm = ShapeDynamicSkinnyGemm()
        if not gemm.is_available():
            logger.error("CuTe DSL is not installed in this venv; cannot export")
            return 1
        use_pdl = gemm._use_pdl()
        # The installed package must not satisfy the compile from its own pre-built copy.
        SkinnyGemmPrebuiltExt.PREBUILT_DIR = out_dir / "nonexistent"
        for name in units:
            dtype, config, has_residual, unit_pdl = SkinnyGemmPrebuiltExt.parse_unit_name(name)
            if unit_pdl != use_pdl:
                logger.error("%s: unit is for use_pdl=%s, this GPU has use_pdl=%s", name, unit_pdl, use_pdl)
                return 1
            gemm._compile(dtype, config, has_residual)
            lib = SkinnyGemmPrebuiltExt.export(gemm._compiled[(dtype, config, has_residual)], name, out_dir)
            problem = self.check_device_code(lib, arch)
            if problem is not None:
                logger.error("%s: %s", lib.name, problem)
                return 1
            logger.info("exported %s (sm_%s SASS, no PTX)", lib.name, arch)
        logger.info("%d skinny GEMM units exported to %s", len(units), out_dir)
        return 0


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    sys.exit(export_cutedsl_kernels().run(sys.argv[1], Path(sys.argv[2]), [Path(p) for p in sys.argv[3:]]))
