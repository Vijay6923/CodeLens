import pytest

from codelens.ingestion import SourceFile
from codelens.parsing import module_name_for, parse_module

SRC = '''"""Module doc."""
import os, sys as system
from pathlib import Path as P
from . import sibling
from ..pkg.mod import a, b as c

CONST = 1


@decorator
@other(1)
async def fetch(x: int, *args, y=2) -> str:
    """Fetch it."""

    def inner():
        pass

    return "x"


class Base:
    pass


class Child(Base, metaclass=Meta):
    """Child doc."""

    attr = 1

    @property
    def p(self):
        return 1

    class Inner:
        z = 1

    async def am(self): ...
'''


def sf(content: str, path: str = "pkg/mod.py") -> SourceFile:
    return SourceFile(relative_path=path, size_bytes=len(content), sha256="0" * 64, content=content)


def line(text: str) -> int:
    return SRC.splitlines().index(text) + 1


@pytest.fixture(scope="module")
def parsed():
    return parse_module(sf(SRC))


def entity(parsed, name):
    (found,) = [e for e in parsed.entities if e.qualified_name == name]
    return found


def test_module_name() -> None:
    assert module_name_for("fastapi/routing.py") == "fastapi.routing"
    assert module_name_for("fastapi/__init__.py") == "fastapi"
    assert module_name_for("setup.py") == "setup"


def test_all_entities_found_with_kinds_and_parents(parsed) -> None:
    got = {e.qualified_name: (e.kind, e.parent, e.nested) for e in parsed.entities}
    assert got == {
        "fetch": ("function", None, False),
        "fetch.inner": ("function", "fetch", True),
        "Base": ("class", None, False),
        "Child": ("class", None, False),
        "Child.p": ("method", "Child", False),
        "Child.Inner": ("class", "Child", False),
        "Child.am": ("method", "Child", False),
    }


def test_async_function_decorators_signature_docstring(parsed) -> None:
    f = entity(parsed, "fetch")
    assert f.is_async
    assert f.decorators == ["decorator", "other(1)"]
    assert f.signature == "async def fetch(x: int, *args, y=2) -> str"
    assert f.docstring == "Fetch it."


def test_start_line_includes_decorators_and_end_line_is_exact(parsed) -> None:
    f = entity(parsed, "fetch")
    assert f.start_line == line("@decorator")
    assert f.end_line == line('    return "x"')
    p = entity(parsed, "Child.p")
    assert p.start_line == line("    @property") and p.end_line == line("        return 1")


def test_class_bases_header_and_signature(parsed) -> None:
    c = entity(parsed, "Child")
    assert c.bases == ["Base"]
    assert c.signature == "class Child(Base, metaclass=Meta)"
    # same convention as the ground-truth resolver: the line before the first member
    assert c.header_end_line == line("    @property") - 1
    assert c.docstring == "Child doc."


def test_body_spans_tile_statements(parsed) -> None:
    kinds = [(s.kind, s.start) for s in parsed.body]
    assert kinds == [
        ("stmt", 1), ("stmt", 2), ("stmt", 3), ("stmt", 4), ("stmt", 5), ("stmt", 7),
        ("def", line("@decorator")),
        ("def", line("class Base:")),
        ("def", line("class Child(Base, metaclass=Meta):")),
    ]  # fmt: skip


def test_imports(parsed) -> None:
    got = [(i.module, i.name, i.alias, i.line) for i in parsed.imports]
    assert got == [
        ("os", None, None, 2),
        ("sys", None, "system", 2),
        ("pathlib", "Path", "P", 3),
        (".", "sibling", None, 4),
        ("..pkg.mod", "a", None, 5),
        ("..pkg.mod", "b", "c", 5),
    ]


def test_syntax_error_is_reported_not_raised() -> None:
    result = parse_module(sf("def broken(:\n    pass\n"))
    assert result.error is not None and "SyntaxError" in result.error
    assert result.entities == [] and result.imports == []


def test_null_bytes_are_reported_not_raised() -> None:
    result = parse_module(sf("x = 1\x00\n"))
    assert result.error is not None


def test_empty_file() -> None:
    result = parse_module(sf(""))
    assert result.error is None and result.entities == [] and result.body == ()


def test_definitions_inside_compound_statements_are_opaque_module_code() -> None:
    src = (
        "try:\n    import x\nexcept ImportError:\n    class Fallback:\n        pass\n\n"
        "def real():\n    pass\n"
    )
    result = parse_module(sf(src))
    assert [e.qualified_name for e in result.entities] == ["real"]


def test_long_signature_is_capped() -> None:
    params = ", ".join(f"p{i}: int = {i}" for i in range(200))
    f = parse_module(sf(f"def big({params}):\n    pass\n")).entities[0]
    assert len(f.signature) <= 300 and f.signature.endswith("...")


def test_one_line_function_header_end() -> None:
    f = parse_module(sf("def f(): return 1\n")).entities[0]
    assert (f.start_line, f.end_line, f.header_end_line) == (1, 1, 1)
