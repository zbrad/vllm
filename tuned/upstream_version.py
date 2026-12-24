"""tuned/upstream_version.py <repo> <release-tag> <upstream-ref>: the wheel's public version on a release branch.

A tuned release branch (tuned-builds-0.35.0, cut from upstream's v0.35.0) is upstream's release plus the
fork's commits, so its wheel is named after that release: 0.35.0+gb10.cu134.<date>.<seq>, as flashinfer's
0.7.6.post1+gb10... (rule adopted 2026-12-14: tuned branches follow upstream release tags, never main).
setuptools-scm would instead count every commit past the tag (0.35.1.devN). The fork's commits are named in
the build-info stamp (fork.commit, upstream.base), not in the version.

An upstream release candidate counts (v0.36.0rc2 -> 0.36.0rc2, a pre-release line; user, 2026-12-24).
Prints the version (v0.35.0 -> 0.35.0) only when the branch really is that release:
- <release-tag> is an ancestor of HEAD;
- HEAD holds no <upstream-ref> commit that <release-tag> lacks (its merge-base with <upstream-ref> is an
  ancestor of the tag), so no later upstream work is passed off under the release's name.
Otherwise prints nothing, says why on stderr, and exits 1.
"""

from logging import basicConfig, getLogger
from re import fullmatch
from subprocess import PIPE, run
from sys import argv, stderr
from sys import exit as sys_exit
from typing import Optional

logger = getLogger(__name__)

_STABLE = r"v([0-9]+\.[0-9]+\.[0-9]+(?:rc[0-9]+|\.post[0-9]+)?)"


class UpstreamVersion:
    """The public version a release branch's wheel carries, checked against git."""

    def __init__(self, repo: str) -> None:
        """Answer for the checkout at <repo>."""
        self.repo = repo

    def _git(self, *args: str) -> tuple[int, str]:
        done = run(["git", "-C", self.repo, *args], stdout=PIPE, stderr=PIPE, text=True, check=False)
        return done.returncode, done.stdout.strip()

    def _ancestor(self, older: str, newer: str) -> bool:
        return self._git("merge-base", "--is-ancestor", older, newer)[0] == 0

    def version(self, tag: str, upstream_ref: str) -> Optional[str]:
        """The version, or None (logged) if HEAD is not <tag> plus fork commits."""
        match = fullmatch(_STABLE, tag)
        if match is None:
            logger.error("%s is not a release tag (vX.Y.Z[rcN|.postN])", tag)
            return None
        if self._git("rev-parse", "-q", "--verify", f"refs/tags/{tag}^{{commit}}")[0]:
            logger.error("tag %s is not in this checkout (git fetch upstream tag %s)", tag, tag)
            return None
        if not self._ancestor(tag, "HEAD"):
            logger.error("HEAD does not contain %s", tag)
            return None
        rc, base = self._git("merge-base", "HEAD", upstream_ref)
        if rc or not base:
            logger.error("no merge-base of HEAD and %s", upstream_ref)
            return None
        if not self._ancestor(base, tag):
            logger.error(
                "HEAD holds %s commits past %s (merge-base %s): not a build of that release",
                upstream_ref, tag, base[:10],
            )  # fmt: skip
            return None
        return match.group(1)

    @staticmethod
    def main(args: list[str]) -> int:
        """Command line: upstream_version.py <repo> <release-tag> <upstream-ref>."""
        basicConfig(stream=stderr, format="ERROR: upstream_version.py: %(message)s")
        if len(args) != 3:
            logger.error("usage: upstream_version.py <repo> <release-tag> <upstream-ref>")
            return 1
        found = UpstreamVersion(args[0]).version(args[1], args[2])
        if found is None:
            return 1
        print(found)
        return 0


if __name__ == "__main__":
    sys_exit(UpstreamVersion.main(argv[1:]))
