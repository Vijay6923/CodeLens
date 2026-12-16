from pathlib import Path

from pydantic import BaseModel, ConfigDict


class RepoInfo(BaseModel):
    """Identity of an ingested repository."""

    model_config = ConfigDict(frozen=True)

    name: str
    source: str  # the GitHub URL or the local path it came from
    root: Path  # resolved absolute path of the checkout
    commit: str | None  # HEAD commit hash, recorded for experiment reproducibility


class SourceFile(BaseModel):
    """A Python source file selected for indexing."""

    model_config = ConfigDict(frozen=True)

    relative_path: str  # POSIX path relative to the repository root, e.g. "fastapi/routing.py"
    size_bytes: int
    sha256: str  # content hash, used later for change detection and embedding-cache keys
    content: str
