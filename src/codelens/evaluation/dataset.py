"""Evaluation dataset: schema, loading, and ground-truth resolution against the real source.

Ground truth is written as *names* (``fastapi/routing.py`` + ``APIRouter.add_api_route``), never
as hand-typed line numbers. ``resolve_dataset`` parses the pinned checkout with ``ast`` and
derives exact line ranges, and fails loudly if a file or entity does not exist, so the dataset
cannot silently drift away from the code.

Entity ranges (inclusive, 1-based, decorators included):
  * function / method: the whole definition;
  * class: its HEADER only: the ``class`` line through the line before its first method or nested
    class (docstring and class-level attributes). Methods are separate entities. This keeps a
    4,500-line class like ``APIRouter`` from turning every chunk inside it into a "hit".
  * module-level assignment (``app = ...``): the assignment statement.
"""

import ast
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from codelens.exceptions import CodeLensError

Category = Literal["basic", "intermediate", "advanced"]
Difficulty = Literal["easy", "medium", "hard"]
Role = Literal["primary", "supporting"]
Status = Literal["draft", "frozen"]


class DatasetError(CodeLensError):
    """The dataset is malformed or disagrees with the repository."""


class ExpectedEntity(BaseModel):
    model_config = ConfigDict(frozen=True)

    file: str  # repo-relative POSIX path
    name: str  # qualified within the file: "Foo", "Foo.method", "func", "CONSTANT"
    role: Role = "primary"  # primary = needed to answer; supporting = helpful context


class EvalQuestion(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    category: Category
    difficulty: Difficulty
    expected_files: list[str] = Field(min_length=1)
    expected_entities: list[ExpectedEntity] = Field(default_factory=list)
    key_points: list[str] = Field(min_length=1)  # facts a correct answer must contain
    notes: str = ""

    @model_validator(mode="after")
    def _entities_in_expected_files(self) -> "EvalQuestion":
        missing = {e.file for e in self.expected_entities} - set(self.expected_files)
        if missing:
            raise ValueError(f"{self.id}: entity files not in expected_files: {sorted(missing)}")
        return self


class EvalDataset(BaseModel):
    dataset_version: str
    status: Status  # a draft dataset may change; results on it are never registered
    repo: str  # "owner/name"
    repo_commit: str  # full commit hash the ground truth was verified against
    scope: list[str]  # repo-relative directories that are indexed
    questions: list[EvalQuestion]

    @model_validator(mode="after")
    def _unique_ids_and_scope(self) -> "EvalDataset":
        ids = [q.id for q in self.questions]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate question ids: {dupes}")
        for q in self.questions:
            for f in q.expected_files:
                if self.scope and not any(
                    f == s or f.startswith(s.rstrip("/") + "/") for s in self.scope
                ):
                    raise ValueError(f"{q.id}: {f} is outside the indexed scope {self.scope}")
        return self


@dataclass(frozen=True)
class ResolvedEntity:
    file: str
    name: str
    role: Role
    kind: str  # "class" | "function" | "assignment"
    start_line: int
    end_line: int


@dataclass(frozen=True)
class ResolvedQuestion:
    question: EvalQuestion
    entities: list[ResolvedEntity]


def load_dataset(path: Path) -> tuple[EvalDataset, str]:
    """Load a dataset and return it with the sha256 of its file (recorded with every run)."""
    raw = path.read_bytes()
    try:
        dataset = EvalDataset.model_validate_json(raw)
    except ValueError as exc:
        raise DatasetError(f"Invalid dataset {path}: {exc}") from exc
    return dataset, hashlib.sha256(raw).hexdigest()


_Def = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef


def _start(node: _Def) -> int:
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


def _class_header_end(node: ast.ClassDef) -> int:
    members = [
        _start(child)
        for child in node.body
        if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
    ]
    end = (min(members) - 1) if members else (node.end_lineno or node.lineno)
    return max(end, node.lineno)


def index_entities(source: str) -> dict[str, list[tuple[str, int, int]]]:
    """Map qualified name -> [(kind, start_line, end_line)] for every definition in ``source``."""
    found: dict[str, list[tuple[str, int, int]]] = {}

    def add(name: str, kind: str, start: int, end: int | None) -> None:
        found.setdefault(name, []).append((kind, start, end or start))

    def visit(body: list[ast.stmt], prefix: str, top_level: bool) -> None:
        for node in body:
            if isinstance(node, ast.ClassDef):
                add(prefix + node.name, "class", _start(node), _class_header_end(node))
                visit(node.body, prefix + node.name + ".", False)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                add(prefix + node.name, "function", _start(node), node.end_lineno)
                visit(node.body, prefix + node.name + ".", False)
            elif top_level and isinstance(node, ast.Assign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name):
                        add(target.id, "assignment", node.lineno, node.end_lineno)

    visit(ast.parse(source).body, "", True)
    return found


def resolve_dataset(dataset: EvalDataset, repo_root: Path) -> list[ResolvedQuestion]:
    """Resolve every expected entity to exact line ranges, collecting ALL problems at once."""
    problems: list[str] = []
    cache: dict[str, dict[str, list[tuple[str, int, int]]] | None] = {}

    def entities_in(rel: str) -> dict[str, list[tuple[str, int, int]]] | None:
        if rel not in cache:
            path = (repo_root / rel).resolve()
            if not path.is_relative_to(repo_root.resolve()) or not path.is_file():
                cache[rel] = None
            else:
                try:
                    cache[rel] = index_entities(path.read_bytes().decode("utf-8-sig"))
                except (SyntaxError, UnicodeDecodeError) as exc:
                    problems.append(f"{rel}: cannot parse ({exc})")
                    cache[rel] = None
        return cache[rel]

    resolved: list[ResolvedQuestion] = []
    for q in dataset.questions:
        for rel in q.expected_files:
            if entities_in(rel) is None:
                problems.append(f"{q.id}: file not found or unparsable: {rel}")
        entities: list[ResolvedEntity] = []
        for e in q.expected_entities:
            index = entities_in(e.file)
            if index is None:
                continue
            matches = index.get(e.name, [])
            if not matches:
                problems.append(f"{q.id}: {e.file} has no entity {e.name!r}")
            elif len(matches) > 1:
                problems.append(
                    f"{q.id}: {e.file} defines {e.name!r} {len(matches)} times (ambiguous)"
                )
            else:
                kind, start, end = matches[0]
                entities.append(ResolvedEntity(e.file, e.name, e.role, kind, start, end))
        resolved.append(ResolvedQuestion(q, entities))

    if problems:
        raise DatasetError("Dataset does not match the repository:\n  " + "\n  ".join(problems))
    return resolved
