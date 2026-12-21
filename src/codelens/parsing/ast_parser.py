"""Parse a Python source file into entities, imports and body spans using only ``ast``.

Only *direct* children of module, class and function bodies are entities. Definitions inside
compound statements (``if TYPE_CHECKING:``, ``try:``) are treated as opaque module code, which
is deliberate: it keeps this parser consistent with the evaluation ground-truth resolver. Nothing
in the repository is imported or executed.
"""

import ast
import logging
from collections.abc import Sequence

from codelens.ingestion.models import SourceFile
from codelens.parsing.models import BodySpan, CodeEntity, ImportRef, ParsedModule

logger = logging.getLogger(__name__)

_Def = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
_MAX_SIGNATURE = 300


def module_name_for(path: str) -> str:
    """``fastapi/routing.py`` -> ``fastapi.routing``; ``fastapi/__init__.py`` -> ``fastapi``."""
    parts = path.removesuffix(".py").split("/")
    if parts[-1] == "__init__" and len(parts) > 1:
        parts = parts[:-1]
    return ".".join(parts)


def _start(node: _Def) -> int:
    return min([node.lineno, *(d.lineno for d in node.decorator_list)])


def _end(node: ast.stmt) -> int:
    return node.end_lineno or node.lineno


def _spans(body: Sequence[ast.stmt]) -> tuple[BodySpan, ...]:
    spans = []
    for stmt in body:
        is_def = isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)
        start = _start(stmt) if isinstance(stmt, _Def) else stmt.lineno
        spans.append(BodySpan(start=start, end=_end(stmt), kind="def" if is_def else "stmt"))
    return tuple(spans)


def _signature(node: _Def) -> str:
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases] + [
            f"{k.arg}={ast.unparse(k.value)}" for k in node.keywords if k.arg
        ]
        text = f"class {node.name}" + (f"({', '.join(bases)})" if bases else "")
    else:
        prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
        text = f"{prefix} {node.name}({ast.unparse(node.args)})"
        if node.returns is not None:
            text += f" -> {ast.unparse(node.returns)}"
    return text if len(text) <= _MAX_SIGNATURE else text[: _MAX_SIGNATURE - 3] + "..."


def _header_end(node: _Def) -> int:
    """Class: line before the first member definition. Function: line before the body."""
    if isinstance(node, ast.ClassDef):
        members = [_start(c) for c in node.body if isinstance(c, _Def)]
        end = (min(members) - 1) if members else _end(node)
        return max(end, node.lineno)
    first = node.body[0].lineno if node.body else node.lineno
    return max(first - 1, node.lineno)


def _collect(
    body: Sequence[ast.stmt], parent: _Def | None, parent_name: str | None, in_function: bool
) -> list[CodeEntity]:
    entities: list[CodeEntity] = []
    for node in body:
        if not isinstance(node, _Def):
            continue
        qualified = f"{parent_name}.{node.name}" if parent_name else node.name
        in_class = isinstance(parent, ast.ClassDef)
        is_class = isinstance(node, ast.ClassDef)
        entities.append(
            CodeEntity(
                kind="class" if is_class else ("method" if in_class else "function"),
                name=node.name,
                qualified_name=qualified,
                parent=parent_name,
                nested=in_function,
                is_async=isinstance(node, ast.AsyncFunctionDef),
                decorators=[ast.unparse(d) for d in node.decorator_list],
                bases=[ast.unparse(b) for b in node.bases]
                if isinstance(node, ast.ClassDef)
                else [],
                signature=_signature(node),
                docstring=ast.get_docstring(node),
                start_line=_start(node),
                end_line=_end(node),
                header_end_line=_header_end(node),
                body=_spans(node.body),
            )
        )
        entities.extend(
            _collect(node.body, node, qualified, in_function or not isinstance(node, ast.ClassDef))
        )
    return entities


def _imports(tree: ast.Module) -> list[ImportRef]:
    refs: list[ImportRef] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            refs += [
                ImportRef(module=a.name, name=None, alias=a.asname, line=node.lineno)
                for a in node.names
            ]
        elif isinstance(node, ast.ImportFrom):
            module = "." * node.level + (node.module or "")
            refs += [
                ImportRef(module=module, name=a.name, alias=a.asname, line=node.lineno)
                for a in node.names
            ]
    return sorted(refs, key=lambda r: r.line)


def parse_module(file: SourceFile) -> ParsedModule:
    """Parse one file. A file that cannot be parsed yields an empty result with ``error`` set."""
    module_name = module_name_for(file.relative_path)
    try:
        tree = ast.parse(file.content, filename=file.relative_path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        logger.warning("Cannot parse %s: %s", file.relative_path, exc)
        return ParsedModule(
            file_path=file.relative_path, module_name=module_name, entities=[], imports=[],
            body=(), error=f"{type(exc).__name__}: {exc}",
        )  # fmt: skip
    return ParsedModule(
        file_path=file.relative_path,
        module_name=module_name,
        entities=_collect(tree.body, None, None, False),
        imports=_imports(tree),
        body=_spans(tree.body),
    )
