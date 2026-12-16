"""Select Python source files from a checkout, enforcing exclusion rules and safety limits."""

import fnmatch
import hashlib
import logging
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from codelens.exceptions import InvalidRepositoryError, RepositoryTooLargeError
from codelens.ingestion.models import SourceFile

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDE_DIRS = frozenset(
    {
        ".git", ".hg", ".svn",
        ".venv", "venv",
        "__pycache__", "node_modules",
        "build", "dist", "site-packages",
        ".tox", ".nox", ".eggs",
        ".mypy_cache", ".pytest_cache", ".ruff_cache",
        ".idea", ".vscode",
    }
)  # fmt: skip


class FilterConfig(BaseModel):
    """Configurable selection rules. Defaults exclude the usual non-source directories."""

    model_config = ConfigDict(frozen=True)

    include_paths: tuple[str, ...] = ()  # restrict to these repo-relative dirs; () = whole repo
    exclude_dir_names: frozenset[str] = DEFAULT_EXCLUDE_DIRS
    exclude_file_globs: tuple[str, ...] = ("*_pb2.py", "*_pb2_grpc.py")  # generated code
    extensions: frozenset[str] = frozenset({".py"})
    max_file_bytes: int = 1_000_000
    max_total_bytes: int = 50_000_000
    max_files: int = 20_000


def _resolve_start_dirs(root: Path, include_paths: tuple[str, ...]) -> list[Path]:
    if not include_paths:
        return [root]
    starts: list[Path] = []
    for rel in include_paths:
        candidate = (root / rel).resolve()
        if not candidate.is_relative_to(root):
            raise InvalidRepositoryError(f"Include path escapes the repository: {rel!r}")
        if not candidate.is_dir():
            raise InvalidRepositoryError(f"Include path is not a directory: {rel!r}")
        starts.append(candidate)
    return starts


def _is_excluded_dir(name: str, config: FilterConfig) -> bool:
    return name in config.exclude_dir_names or name.endswith(".egg-info")


def collect_source_files(root: Path, config: FilterConfig | None = None) -> list[SourceFile]:
    """Return the Python files under ``root`` selected by ``config``, sorted by path.

    Symlinks are never followed or read. Files that are too large, or not valid UTF-8, are
    skipped with a log message. Exceeding the total-size or file-count limit aborts with
    ``RepositoryTooLargeError`` rather than silently truncating the corpus.
    """
    config = config or FilterConfig()
    root = root.resolve()
    files: dict[str, SourceFile] = {}
    total_bytes = 0

    for start in _resolve_start_dirs(root, config.include_paths):
        for dirpath, dirnames, filenames in os.walk(start, followlinks=False):
            dirnames[:] = sorted(
                d
                for d in dirnames
                if not _is_excluded_dir(d, config) and not (Path(dirpath) / d).is_symlink()
            )
            for filename in sorted(filenames):
                path = Path(dirpath) / filename
                if path.suffix not in config.extensions:
                    continue
                if any(fnmatch.fnmatch(filename, g) for g in config.exclude_file_globs):
                    continue
                if path.is_symlink():
                    logger.warning("Skipping symlink %s", path)
                    continue
                relative = path.relative_to(root).as_posix()
                if relative in files:
                    continue

                size = path.stat().st_size
                if size > config.max_file_bytes:
                    logger.warning("Skipping %s: %d bytes exceeds limit", relative, size)
                    continue
                total_bytes += size
                if total_bytes > config.max_total_bytes:
                    raise RepositoryTooLargeError(
                        f"Selected files exceed {config.max_total_bytes} bytes"
                    )
                if len(files) >= config.max_files:
                    raise RepositoryTooLargeError(f"More than {config.max_files} files selected")

                raw = path.read_bytes()
                try:
                    content = raw.decode("utf-8-sig")
                except UnicodeDecodeError:
                    logger.warning("Skipping %s: not valid UTF-8", relative)
                    continue
                files[relative] = SourceFile(
                    relative_path=relative,
                    size_bytes=size,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    content=content,
                )

    return [files[key] for key in sorted(files)]
