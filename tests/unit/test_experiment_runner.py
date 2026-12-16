import csv
import json
from pathlib import Path

import pytest

from codelens.chunking import FixedSizeChunker, compute_chunk_stats
from codelens.config import Settings
from codelens.evaluation import (
    DatasetError,
    ExperimentConfig,
    load_results,
    render_comparison,
    run_experiment,
)
from codelens.ingestion import RepoInfo, SourceFile
from tests.conftest import FakeEmbedder

USERS = "def create_user(name):\n    return User(name)\n"
DB = "def connect_database(url):\n    return engine(url)\n"
ROUTES = "def add_route(path, handler):\n    routes[path] = handler\n"


def setup(
    tmp_path: Path, status: str = "draft", commit: str = "abc"
) -> tuple[Path, RepoInfo, Path]:
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    for name, src in [("users", USERS), ("db", DB), ("routes", ROUTES)]:
        (root / "pkg" / f"{name}.py").write_text(src)
    dataset = {
        "dataset_version": "t1",
        "status": status,
        "repo": "o/r",
        "repo_commit": commit,
        "scope": ["pkg"],
        "questions": [
            {
                "id": "q1",
                "question": "connect database url",
                "category": "basic",
                "difficulty": "easy",
                "expected_files": ["pkg/db.py"],
                "expected_entities": [{"file": "pkg/db.py", "name": "connect_database"}],
                "key_points": ["connect_database builds an engine"],
            },
            {
                "id": "q2",
                "question": "create user name",
                "category": "intermediate",
                "difficulty": "medium",
                "expected_files": ["pkg/users.py"],
                "expected_entities": [{"file": "pkg/users.py", "name": "create_user"}],
                "key_points": ["create_user returns a User"],
            },
        ],
    }
    ds_path = tmp_path / "dataset.json"
    ds_path.write_text(json.dumps(dataset))
    repo = RepoInfo(name="o/r", source="local", root=root, commit="abc")
    return ds_path, repo, tmp_path / "experiments" / "results"


def config(ds_path: Path, **overrides: object) -> ExperimentConfig:
    base: dict[str, object] = {
        "id": "T0",
        "description": "test",
        "hypothesis": "h",
        "dataset": str(ds_path),
        "repo_url": "https://github.com/o/r",
        "include_paths": ["pkg"],
        "chunking": {"strategy": "fixed", "max_chars": 500, "overlap_chars": 50},
        "retrieval": {"top_k": 3},
        "ks": [1, 3],
    }
    return ExperimentConfig.model_validate(base | overrides)


def test_draft_run_is_written_to_draft_dir_and_not_registered(tmp_path: Path) -> None:
    ds_path, repo, results = setup(tmp_path, "draft")
    result, path = run_experiment(
        config(ds_path),
        Settings(data_dir=tmp_path / "data"),
        results,
        repo=repo,
        embedder=FakeEmbedder(),
    )
    assert path.parent == results / "draft" and path.exists()
    assert not (results.parent / "registry.csv").exists()
    assert result.n_questions == 2 and result.dataset_status == "draft"
    assert (
        result.metrics["entity.recall@1"] == 1.0
    )  # lexically obvious questions with a fake BoW model
    assert result.metrics["entity.mrr"] == 1.0
    assert set(result.by_category) == {"basic", "intermediate"}
    assert result.chunk_stats.count == 3
    q1 = result.questions[0]
    assert q1.retrieved[0]["location"].startswith("pkg/db.py") and q1.retrieved[0]["covers"] == [
        "connect_database"
    ]
    assert result.latency_ms["p50"] >= 0


def test_frozen_run_is_registered_and_comparable(tmp_path: Path) -> None:
    ds_path, repo, results = setup(tmp_path, "frozen")
    settings = Settings(data_dir=tmp_path / "data")
    run_experiment(config(ds_path), settings, results, repo=repo, embedder=FakeEmbedder())
    run_experiment(config(ds_path, id="T1"), settings, results, repo=repo, embedder=FakeEmbedder())

    with (results.parent / "registry.csv").open() as fh:
        rows = list(csv.DictReader(fh))
    assert [r["experiment_id"] for r in rows] == ["T0", "T1"]
    assert rows[0]["dataset_version"] == "t1" and len(rows[0]["dataset_sha256"]) == 12
    assert rows[0]["chunking"] == "fixed:500/50" and rows[0]["entity.recall@k"] == "1.000"

    loaded = load_results(results)
    table = render_comparison(loaded, 3)
    assert "T0-" in table and "T1-" in table and "entity R@3" in table and "intermediate" in table


def test_refuses_to_evaluate_a_checkout_at_a_different_commit(tmp_path: Path) -> None:
    ds_path, repo, results = setup(tmp_path, commit="somethingelse")
    with pytest.raises(DatasetError, match="Refusing"):
        run_experiment(
            config(ds_path),
            Settings(data_dir=tmp_path / "d"),
            results,
            repo=repo,
            embedder=FakeEmbedder(),
        )


def test_refuses_config_scope_that_differs_from_dataset_scope(tmp_path: Path) -> None:
    ds_path, repo, results = setup(tmp_path)
    with pytest.raises(DatasetError, match="scope"):
        run_experiment(
            config(ds_path, include_paths=["other"]),
            Settings(data_dir=tmp_path / "d"), results, repo=repo, embedder=FakeEmbedder(),
        )  # fmt: skip


def test_top_k_must_cover_ks(tmp_path: Path) -> None:
    ds_path, _, _ = setup(tmp_path)
    with pytest.raises(ValueError, match="top_k"):
        config(ds_path, retrieval={"top_k": 2}, ks=[1, 5])


def test_chunk_stats() -> None:
    files = [
        SourceFile(relative_path="a.py", size_bytes=1, sha256="0" * 64, content="x = 1\n" * 40)
    ]
    chunks = FixedSizeChunker(60, 0).chunk_file(files[0])
    stats = compute_chunk_stats(chunks, 60)
    assert stats.count == len(chunks) == 4
    assert stats.max_chars == 60 and stats.min_chars == 60 and stats.oversized == 0
    assert compute_chunk_stats(chunks, 30).oversized == 4
    assert compute_chunk_stats([], 10).count == 0
