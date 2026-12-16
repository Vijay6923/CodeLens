import os
from pathlib import Path

import pytest

from codelens.exceptions import InvalidRepositoryError, RepositoryTooLargeError
from codelens.ingestion import FilterConfig, collect_source_files


def write(root: Path, rel: str, content: str = "x = 1\n") -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def paths(root: Path, config: FilterConfig | None = None) -> list[str]:
    return [f.relative_path for f in collect_source_files(root, config)]


def test_empty_repository(tmp_path: Path) -> None:
    assert paths(tmp_path) == []


def test_collects_only_python_files_sorted(tmp_path: Path) -> None:
    write(tmp_path, "b.py")
    write(tmp_path, "a.py")
    write(tmp_path, "pkg/mod.py")
    write(tmp_path, "README.md", "# hi")
    write(tmp_path, "data.json", "{}")
    write(tmp_path, "script.sh", "echo")
    assert paths(tmp_path) == ["a.py", "b.py", "pkg/mod.py"]


@pytest.mark.parametrize(
    "excluded",
    [".git", ".venv", "venv", "__pycache__", "node_modules", "build", "dist", ".pytest_cache",
     "foo.egg-info"],
)  # fmt: skip
def test_ignored_directories(tmp_path: Path, excluded: str) -> None:
    write(tmp_path, "keep.py")
    write(tmp_path, f"{excluded}/skip.py")
    write(tmp_path, f"pkg/{excluded}/nested_skip.py")
    assert paths(tmp_path) == ["keep.py"]


def test_exclusion_rules_are_configurable(tmp_path: Path) -> None:
    write(tmp_path, "build/gen.py")
    write(tmp_path, "src/a.py")
    config = FilterConfig(exclude_dir_names=frozenset({"src"}))
    assert paths(tmp_path, config) == ["build/gen.py"]


def test_generated_file_globs_excluded(tmp_path: Path) -> None:
    write(tmp_path, "api_pb2.py")
    write(tmp_path, "api.py")
    assert paths(tmp_path) == ["api.py"]


def test_include_paths_restrict_scope_but_keep_repo_relative_names(tmp_path: Path) -> None:
    write(tmp_path, "fastapi/app.py")
    write(tmp_path, "tests/test_app.py")
    write(tmp_path, "docs_src/ex.py")
    assert paths(tmp_path, FilterConfig(include_paths=("fastapi",))) == ["fastapi/app.py"]


def test_include_path_traversal_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    write(tmp_path, "outside/secret.py")
    with pytest.raises(InvalidRepositoryError):
        collect_source_files(repo, FilterConfig(include_paths=("../outside",)))


def test_missing_include_path_rejected(tmp_path: Path) -> None:
    with pytest.raises(InvalidRepositoryError):
        collect_source_files(tmp_path, FilterConfig(include_paths=("nope",)))


def test_symlinked_file_is_skipped(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    write(repo, "real.py")
    write(tmp_path, "outside.py", "SECRET = 1\n")
    os.symlink(tmp_path / "outside.py", repo / "link.py")
    assert paths(repo) == ["real.py"]


def test_symlinked_directory_is_not_followed(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    write(repo, "real.py")
    write(tmp_path, "outside/secret.py")
    os.symlink(tmp_path / "outside", repo / "linked_dir")
    assert paths(repo) == ["real.py"]


def test_symlinked_include_path_escaping_root_rejected(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    write(tmp_path, "outside/secret.py")
    os.symlink(tmp_path / "outside", repo / "pkg")
    with pytest.raises(InvalidRepositoryError):
        collect_source_files(repo, FilterConfig(include_paths=("pkg",)))


def test_oversized_file_skipped(tmp_path: Path) -> None:
    write(tmp_path, "small.py", "x = 1\n")
    write(tmp_path, "big.py", "x = 1\n" * 1000)
    assert paths(tmp_path, FilterConfig(max_file_bytes=100)) == ["small.py"]


def test_total_size_limit_raises(tmp_path: Path) -> None:
    for i in range(5):
        write(tmp_path, f"f{i}.py", "x = 1\n" * 10)
    with pytest.raises(RepositoryTooLargeError):
        collect_source_files(tmp_path, FilterConfig(max_total_bytes=100))


def test_file_count_limit_raises(tmp_path: Path) -> None:
    for i in range(5):
        write(tmp_path, f"f{i}.py")
    with pytest.raises(RepositoryTooLargeError):
        collect_source_files(tmp_path, FilterConfig(max_files=3))


def test_non_utf8_file_skipped(tmp_path: Path) -> None:
    write(tmp_path, "ok.py")
    (tmp_path / "bad.py").write_bytes(b"x = '\xff\xfe'\n")
    assert paths(tmp_path) == ["ok.py"]


def test_metadata_and_bom_handling(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_bytes(b"\xef\xbb\xbfx = 1\n")
    (file,) = collect_source_files(tmp_path)
    assert file.content == "x = 1\n"
    assert file.size_bytes == 9  # raw size on disk, including the BOM
    assert len(file.sha256) == 64
