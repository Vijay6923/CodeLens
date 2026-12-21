"""Structured results of parsing a Python file with ``ast``. Nothing here executes repo code."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

EntityKind = Literal["class", "function", "method"]


class BodySpan(BaseModel):
    """One direct statement of a module, class or function body (1-based, inclusive lines).

    ``start`` includes decorators for definitions, so spans tile the body without overlap.
    """

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    kind: Literal["def", "stmt"]  # "def" = a class or function definition


class ImportRef(BaseModel):
    """One imported name (or one plain ``import x``). Relative imports keep their leading dots."""

    model_config = ConfigDict(frozen=True)

    module: str  # "fastapi.routing", "..utils", "os"
    name: (
        str | None
    )  # None for ``import module``; the imported name for ``from module import name``
    alias: str | None
    line: int


class CodeEntity(BaseModel):
    model_config = ConfigDict(frozen=True)

    kind: EntityKind  # "method" = function defined directly inside a class
    name: str
    qualified_name: str  # "APIRouter.add_api_route", "get_request_handler.app"
    parent: str | None  # qualified name of the enclosing class or function
    nested: bool  # defined inside a function body (kept inside its parent's chunk)
    is_async: bool
    decorators: list[str]
    bases: list[str]  # classes only
    signature: str  # compact, capped; for display and metadata, not for line ranges
    docstring: str | None
    start_line: int  # includes decorators
    end_line: int
    header_end_line: int  # class: line before its first member; function: line before its body
    body: tuple[BodySpan, ...]


class ParsedModule(BaseModel):
    model_config = ConfigDict(frozen=True)

    file_path: str
    module_name: str  # "fastapi.routing"
    entities: list[CodeEntity]  # outer definitions before nested ones, in source order
    imports: list[ImportRef]
    body: tuple[BodySpan, ...]  # direct statements of the module
    error: str | None = None  # set when the file could not be parsed; entities are then empty
