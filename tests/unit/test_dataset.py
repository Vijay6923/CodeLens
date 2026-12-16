from pathlib import Path

import pytest

from codelens.evaluation.dataset import (
    DatasetError,
    EvalDataset,
    index_entities,
    load_dataset,
    resolve_dataset,
)

SRC = '''"""mod"""
import os

CONST = 1

class Router(Base):
    """Doc."""
    attr = 1

    @decorator
    def method(self):
        def inner():
            pass
        return inner

    async def amethod(self):
        pass


def func():
    pass
'''


class TestIndexEntities:
    def test_ranges(self) -> None:
        idx = index_entities(SRC)
        assert idx["CONST"] == [("assignment", 4, 4)]
        assert idx["Router"] == [("class", 6, 9)]  # header only: up to the line before @decorator
        assert idx["Router.method"] == [("function", 10, 14)]  # decorator line included
        assert idx["Router.method.inner"] == [("function", 12, 13)]
        assert idx["Router.amethod"] == [("function", 16, 17)]
        assert idx["func"] == [("function", 20, 21)]

    def test_class_without_methods_spans_the_whole_class(self) -> None:
        idx = index_entities("class E(Exception):\n    '''doc'''\n    code = 1\n")
        assert idx["E"] == [("class", 1, 3)]

    def test_duplicate_definitions_are_reported_twice(self) -> None:
        assert len(index_entities("def f():\n    pass\ndef f():\n    pass\n")["f"]) == 2


def question(qid: str = "q1", **overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": qid,
        "question": "Where is func?",
        "category": "basic",
        "difficulty": "easy",
        "expected_files": ["pkg/mod.py"],
        "expected_entities": [{"file": "pkg/mod.py", "name": "func"}],
        "key_points": ["it is defined in pkg/mod.py"],
    }
    return base | overrides


def dataset(*questions: dict[str, object], scope: list[str] | None = None) -> EvalDataset:
    return EvalDataset.model_validate(
        {
            "dataset_version": "t",
            "status": "draft",
            "repo": "o/r",
            "repo_commit": "abc",
            "scope": scope if scope is not None else ["pkg"],
            "questions": list(questions),
        }
    )


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text(SRC)
    return tmp_path


class TestSchema:
    def test_duplicate_ids_rejected(self) -> None:
        with pytest.raises(ValueError, match="duplicate question ids"):
            dataset(question("a"), question("a"))

    def test_entity_file_must_be_listed_in_expected_files(self) -> None:
        with pytest.raises(ValueError, match="not in expected_files"):
            dataset(question(expected_files=["pkg/other.py"]))

    def test_file_outside_scope_rejected(self) -> None:
        with pytest.raises(ValueError, match="outside the indexed scope"):
            dataset(question(expected_files=["tests/x.py"], expected_entities=[]))

    def test_key_points_and_files_required(self) -> None:
        with pytest.raises(ValueError):
            dataset(question(key_points=[]))
        with pytest.raises(ValueError):
            dataset(question(expected_files=[], expected_entities=[]))

    def test_bad_category_rejected(self) -> None:
        with pytest.raises(ValueError):
            dataset(question(category="trivial"))

    def test_load_dataset_hash_and_errors(self, tmp_path: Path) -> None:
        path = tmp_path / "d.json"
        path.write_text(dataset(question()).model_dump_json())
        loaded, sha = load_dataset(path)
        assert loaded.questions[0].id == "q1" and len(sha) == 64
        path.write_text("{not json")
        with pytest.raises(DatasetError):
            load_dataset(path)


class TestResolve:
    def test_resolves_exact_ranges(self, repo: Path) -> None:
        ds = dataset(question(expected_entities=[
            {"file": "pkg/mod.py", "name": "Router.method", "role": "supporting"},
            {"file": "pkg/mod.py", "name": "func"},
        ]))  # fmt: skip
        (rq,) = resolve_dataset(ds, repo)
        assert [(e.name, e.start_line, e.end_line, e.role) for e in rq.entities] == [
            ("Router.method", 10, 14, "supporting"),
            ("func", 20, 21, "primary"),
        ]

    def test_reports_all_problems_at_once(self, repo: Path) -> None:
        (repo / "pkg" / "dup.py").write_text("def f():\n    pass\ndef f():\n    pass\n")
        ds = dataset(
            question("q1", expected_entities=[{"file": "pkg/mod.py", "name": "nope"}]),
            question("q2", expected_files=["pkg/missing.py"], expected_entities=[]),
            question(
                "q3",
                expected_files=["pkg/dup.py"],
                expected_entities=[{"file": "pkg/dup.py", "name": "f"}],
            ),
        )
        with pytest.raises(DatasetError) as exc:
            resolve_dataset(ds, repo)
        message = str(exc.value)
        assert "q1" in message and "no entity 'nope'" in message
        assert "q2" in message and "file not found" in message
        assert "q3" in message and "ambiguous" in message

    def test_unparsable_file_is_reported(self, repo: Path) -> None:
        (repo / "pkg" / "bad.py").write_text("def (:\n")
        ds = dataset(question(expected_files=["pkg/bad.py"], expected_entities=[]))
        with pytest.raises(DatasetError, match="cannot parse"):
            resolve_dataset(ds, repo)

    def test_path_traversal_is_not_resolved(
        self, repo: Path, tmp_path_factory: pytest.TempPathFactory
    ) -> None:
        outside = tmp_path_factory.mktemp("outside")
        (outside / "x.py").write_text("def f():\n    pass\n")
        ds = dataset(question(expected_files=["pkg/../../x.py"], expected_entities=[]), scope=[])
        with pytest.raises(DatasetError, match="file not found"):
            resolve_dataset(ds, repo / "pkg")
