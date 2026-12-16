import subprocess
from pathlib import Path

import pytest

from codelens.exceptions import InvalidRepositoryError, RepositoryCloneError
from codelens.ingestion import (
    clone_repository,
    open_local_repository,
    parse_github_url,
    repository_loader,
)


class TestParseGithubUrl:
    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            ("https://github.com/fastapi/fastapi", ("fastapi", "fastapi")),
            ("https://github.com/fastapi/fastapi.git", ("fastapi", "fastapi")),
            ("https://github.com/fastapi/fastapi/", ("fastapi", "fastapi")),
            ("  https://github.com/psf/requests  ", ("psf", "requests")),
            ("https://github.com/a-b/c.d_e", ("a-b", "c.d_e")),
        ],
    )
    def test_valid(self, url: str, expected: tuple[str, str]) -> None:
        assert parse_github_url(url) == expected

    @pytest.mark.parametrize(
        "url",
        [
            "",
            "fastapi/fastapi",
            "http://github.com/fastapi/fastapi",  # not https
            "https://gitlab.com/fastapi/fastapi",  # other host
            "https://github.com/fastapi",  # no repo
            "https://github.com/fastapi/fastapi/tree/main",  # extra path
            "file:///etc/passwd",
            "ssh://git@github.com/fastapi/fastapi",
            "git@github.com:fastapi/fastapi.git",
            "--upload-pack=touch /tmp/pwned",  # option injection
            "https://github.com/fastapi/fastapi; rm -rf ~",  # shell metacharacters
            "https://github.com/fastapi/fastapi && echo hi",
            "https://github.com/fastapi/$(whoami)",
            "https://github.com/../..",  # traversal-ish names
            "https://github.com/fastapi/..",
            "https://github.com.evil.com/fastapi/fastapi",
            "https://user:pass@github.com/fastapi/fastapi",
        ],
    )
    def test_invalid(self, url: str) -> None:
        with pytest.raises(InvalidRepositoryError):
            parse_github_url(url)


class TestOpenLocalRepository:
    def test_directory_without_git(self, tmp_path: Path) -> None:
        repo = open_local_repository(tmp_path)
        assert repo.root == tmp_path.resolve()
        assert repo.name == tmp_path.name
        assert repo.commit is None

    def test_missing_path(self, tmp_path: Path) -> None:
        with pytest.raises(InvalidRepositoryError):
            open_local_repository(tmp_path / "nope")

    def test_file_is_not_a_repository(self, tmp_path: Path) -> None:
        f = tmp_path / "a.py"
        f.write_text("x = 1\n")
        with pytest.raises(InvalidRepositoryError):
            open_local_repository(f)


class TestCloneRepository:
    def test_invalid_url_never_reaches_git(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_a: object, **_k: object) -> None:
            raise AssertionError("subprocess must not be called for invalid URLs")

        monkeypatch.setattr(repository_loader.subprocess, "run", boom)
        with pytest.raises(InvalidRepositoryError):
            clone_repository("https://evil.example/x/y", tmp_path)

    def test_clone_uses_fixed_hardened_argv(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[list[str]] = []

        def fake_run(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
            calls.append(cmd)
            assert kwargs.get("shell") is None  # never through a shell
            if "clone" in cmd:
                Path(cmd[-1]).mkdir(parents=True)  # simulate the checkout
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

        monkeypatch.setattr(repository_loader.subprocess, "run", fake_run)
        repo = clone_repository("https://github.com/fastapi/fastapi", tmp_path / "repos")

        clone_cmd = calls[0]
        assert clone_cmd[0] == "git"
        assert "core.symlinks=false" in clone_cmd
        assert "protocol.allow=never" in clone_cmd
        assert "--depth" in clone_cmd
        assert "--" in clone_cmd  # url cannot be parsed as an option
        assert clone_cmd[-2] == "https://github.com/fastapi/fastapi.git"
        assert clone_cmd[-1] == str(tmp_path / "repos" / ".fastapi__fastapi.tmp")
        assert repo.name == "fastapi/fastapi"
        assert repo.root == (tmp_path / "repos" / "fastapi__fastapi").resolve()
        assert not (tmp_path / "repos" / ".fastapi__fastapi.tmp").exists()

    def test_failed_clone_leaves_nothing_behind(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(cmd: list[str], **_k: object) -> None:
            Path(cmd[-1]).mkdir(parents=True)
            raise subprocess.CalledProcessError(128, cmd, stderr="fatal: repository not found")

        monkeypatch.setattr(repository_loader.subprocess, "run", fake_run)
        with pytest.raises(RepositoryCloneError, match="repository not found"):
            clone_repository("https://github.com/nobody/nothing", tmp_path)
        assert list(tmp_path.iterdir()) == []

    def test_existing_checkout_is_reused(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        (tmp_path / "fastapi__fastapi").mkdir()

        def boom(*_a: object, **_k: object) -> None:
            raise AssertionError("must not clone when checkout exists")

        monkeypatch.setattr(repository_loader.subprocess, "run", boom)
        repo = clone_repository("https://github.com/fastapi/fastapi", tmp_path)
        assert repo.root.name == "fastapi__fastapi"
