"""Every relative import under vllm/ must name a module or package that exists in the tree.

Moving a module into a subpackage changes what its relative imports point at. 4270a7c811 moved
mxfp4/rdna3_hip.py to mxfp4/hip/rdna3.py and left `from .base import ...`, which then named
mxfp4/hip/base (missing) instead of mxfp4/base; kernels/linear/__init__.py imports it on every
platform, so every model failed to load in full_test. This reads the source with ast only, so it
needs no built extension and no GPU.

Run from the repo root:
    python -m pytest tuned/tests/test_relative_imports.py
"""

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_ROOT = REPO_ROOT / "vllm"


class _RelativeImports:
    """Finds relative imports in the vllm/ source tree whose target module is missing."""

    @staticmethod
    def exists(parts: list[str]) -> bool:
        """True if <parts>, a dotted path under the repo root, is a module file or a package dir."""
        path = REPO_ROOT.joinpath(*parts)
        return path.with_suffix(".py").is_file() or path.is_dir()

    @classmethod
    def broken(cls) -> list[str]:
        """'file:line: from <dots><module>' for each relative import that resolves to nothing."""
        found = []
        for source in sorted(PACKAGE_ROOT.rglob("*.py")):
            package = list(source.relative_to(REPO_ROOT).parent.parts)
            tree = ast.parse(source.read_bytes(), str(source))
            for node in ast.walk(tree):
                if not isinstance(node, ast.ImportFrom) or node.level == 0:
                    continue
                base = package[: len(package) - (node.level - 1)]
                if node.module:
                    parts = node.module.split(".")
                    if parts[0].startswith("_C") or cls.exists(base + parts):
                        continue  # _C* are compiled extensions, built, not in the tree
                    if base == ["vllm"] and parts == ["_version"]:
                        continue  # vllm/_version.py is written by the build (git-ignored)
                elif all(cls.exists(base + [alias.name]) for alias in node.names):
                    continue
                elif cls.exists(base):
                    continue  # `from . import name` may name an attribute of the package
                rel = source.relative_to(REPO_ROOT)
                found.append(
                    f"{rel}:{node.lineno}: from {'.' * node.level}{node.module or ''}"
                )
        return found


def test_relative_imports_resolve_to_existing_modules() -> None:
    broken = _RelativeImports.broken()
    assert not broken, "relative imports with no target module:\n  " + "\n  ".join(
        broken
    )
