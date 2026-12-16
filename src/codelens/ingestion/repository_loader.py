"""Obtain a repository on disk, safely.

Repositories are untrusted input. We never execute anything from them: no imports, no
``setup.py``, no install scripts. Git is invoked with a fixed argument vector (never through a
shell), and only for URLs that match a strict GitHub pattern.
"""

import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

from codelens.exceptions import InvalidRepositoryError, RepositoryCloneError
from codelens.ingestion.models import RepoInfo

logger = logging.getLogger(__name__)

_GITHUB_URL = re.compile(
    r"^https://github\.com/"
    r"(?P<owner>[A-Za-z0-9][A-Za-z0-9-]{0,38})/"
    r"(?P<repo>[A-Za-z0-9._-]{1,100}?)"
    r"(?:\.git)?/?$"
)

# Hardening for any git invocation on untrusted content:
#  - only https transport for clones
#  - core.symlinks=false: symlinks in the repo are checked out as plain text files
#  - core.fsmonitor=false: a repo-local config must not be able to run a program
_GIT_HARDENING = [
    "-c", "protocol.allow=never",
    "-c", "protocol.https.allow=always",
    "-c", "core.symlinks=false",
    "-c", "core.fsmonitor=false",
]  # fmt: skip


def parse_github_url(url: str) -> tuple[str, str]:
    """Validate a GitHub repository URL and return ``(owner, repo)``.

    Only ``https://github.com/<owner>/<repo>[.git]`` is accepted. Anything else (other hosts,
    ``file://``, ssh, option-like strings, shell metacharacters) is rejected.
    """
    match = _GITHUB_URL.fullmatch(url.strip())
    if match is None:
        raise InvalidRepositoryError(
            f"Not a valid GitHub repository URL: {url!r} "
            "(expected https://github.com/<owner>/<repo>)"
        )
    repo = match["repo"]
    if set(repo) <= {"."}:
        raise InvalidRepositoryError(f"Invalid repository name: {repo!r}")
    return match["owner"], repo


def _git_env() -> dict[str, str]:
    return {**os.environ, "GIT_TERMINAL_PROMPT": "0"}


def _head_commit(root: Path) -> str | None:
    """Return HEAD's commit hash, or None if ``root`` is not a git checkout."""
    if not (root / ".git").exists():
        return None
    try:
        result = subprocess.run(  # noqa: S603
            ["git", "-c", "core.fsmonitor=false", "-C", str(root), "rev-parse", "HEAD"],  # noqa: S607
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
            env=_git_env(),
        )
    except (subprocess.SubprocessError, OSError):
        logger.warning("Could not read HEAD commit of %s", root)
        return None
    return result.stdout.strip() or None


def clone_repository(
    url: str,
    repos_dir: Path,
    *,
    refresh: bool = False,
    timeout_s: int = 600,
) -> RepoInfo:
    """Shallow-clone a GitHub repository into ``repos_dir`` and return its ``RepoInfo``.

    An existing checkout is reused unless ``refresh`` is true. The clone is made into a
    temporary directory and renamed on success, so a failed clone never leaves a half-written
    checkout behind.
    """
    owner, repo = parse_github_url(url)
    name = f"{owner}/{repo}"
    dest = repos_dir / f"{owner}__{repo}"

    if dest.exists() and refresh:
        logger.info("Removing existing checkout %s", dest)
        shutil.rmtree(dest)

    if dest.exists():
        logger.info("Reusing existing checkout %s", dest)
    else:
        repos_dir.mkdir(parents=True, exist_ok=True)
        tmp = repos_dir / f".{dest.name}.tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        clean_url = f"https://github.com/{owner}/{repo}.git"
        cmd = [
            "git", *_GIT_HARDENING,
            "clone", "--depth", "1", "--no-tags", "--", clean_url, str(tmp),
        ]  # fmt: skip
        logger.info("Cloning %s", clean_url)
        try:
            subprocess.run(  # noqa: S603
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=True,
                env=_git_env(),
            )
        except subprocess.CalledProcessError as exc:
            shutil.rmtree(tmp, ignore_errors=True)
            raise RepositoryCloneError(f"git clone failed for {url}: {exc.stderr.strip()}") from exc
        except (subprocess.TimeoutExpired, OSError) as exc:
            shutil.rmtree(tmp, ignore_errors=True)
            raise RepositoryCloneError(f"git clone failed for {url}: {exc}") from exc
        tmp.rename(dest)

    root = dest.resolve()
    return RepoInfo(name=name, source=url, root=root, commit=_head_commit(root))


def open_local_repository(path: str | Path) -> RepoInfo:
    """Use an existing local directory as the repository."""
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise InvalidRepositoryError(f"Not a directory: {path}")
    return RepoInfo(name=root.name, source=str(path), root=root, commit=_head_commit(root))
