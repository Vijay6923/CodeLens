from collections import Counter

import pytest

from codelens.chunking import AstChunker, Chunk, create_chunker
from codelens.ingestion import SourceFile
from codelens.text import split_lines


def sf(content: str, path: str = "pkg/mod.py") -> SourceFile:
    return SourceFile(relative_path=path, size_bytes=len(content), sha256="0" * 64, content=content)


def assert_partition(chunks: list[Chunk], content: str) -> None:
    """Every non-blank line is in exactly one chunk and each chunk's text equals its line range."""
    lines = split_lines(content)
    seen: Counter[int] = Counter()
    for c in chunks:
        assert c.text == "".join(lines[c.start_line - 1 : c.end_line])
        seen.update(range(c.start_line, c.end_line + 1))
    for number, text in enumerate(lines, start=1):
        assert seen[number] == (1 if text.strip() else seen[number]) and seen[number] <= 1, (
            number,
            text,
        )


SRC = '''"""Module doc."""
import os

CONST = 1


# leading comment of f
@deco
def f(x):
    """Doc."""

    def inner():
        return 1

    return inner() + x


class Box(Base):
    """Box doc."""

    size = 3

    def a(self):
        return 1

    # comment for b
    def b(self):
        return 2

    LIMIT = 9

    def c(self):
        return 3


# trailing comment
'''


def by_name(chunks: list[Chunk]) -> dict[str, Chunk]:
    return {f"{c.entity_type}:{c.entity_name}": c for c in chunks}


class TestFunctionGranularity:
    def test_partition_and_kinds(self) -> None:
        chunks = AstChunker("function", 10_000).chunk_file(sf(SRC))
        assert_partition(chunks, SRC)
        assert [(c.entity_type, c.entity_name) for c in chunks] == [
            ("module", None),
            ("function", "f"),
            ("class_header", "Box"),
            ("method", "Box.a"),
            ("method", "Box.b"),
            ("class_body", "Box"),
            ("method", "Box.c"),
            ("module", None),
        ]

    def test_exact_line_ranges(self) -> None:
        lines = SRC.splitlines()

        def n(text: str) -> int:
            return lines.index(text) + 1

        chunks = AstChunker("function", 10_000).chunk_file(sf(SRC))
        modules = [c for c in chunks if c.entity_type == "module"]
        got = {(c.entity_type, c.entity_name): (c.start_line, c.end_line) for c in chunks}
        assert (modules[0].start_line, modules[0].end_line) == (1, n("CONST = 1"))  # preamble
        assert modules[1].start_line == modules[1].end_line == n("# trailing comment")
        # the leading comment and the decorator belong to the function
        assert got[("function", "f")] == (n("# leading comment of f"), n("    return inner() + x"))
        assert got[("class_header", "Box")] == (n("class Box(Base):"), n("    size = 3"))
        assert got[("method", "Box.b")][0] == n("    # comment for b")

    def test_nested_function_is_not_duplicated(self) -> None:
        chunks = AstChunker("function", 10_000).chunk_file(sf(SRC))
        assert not any(c.entity_name and "inner" in c.entity_name for c in chunks)
        (f,) = [c for c in chunks if c.entity_name == "f"]
        assert "def inner" in f.text

    def test_metadata(self) -> None:
        chunks = by_name(AstChunker("function", 10_000).chunk_file(sf(SRC)))
        m = chunks["method:Box.a"]
        assert m.parent == "Box" and m.signature == "def a(self)" and m.part is None

    def test_class_without_members_is_one_class_unit(self) -> None:
        src = "class E(Exception):\n    '''doc'''\n    code = 1\n"
        (c,) = AstChunker("function", 10_000).chunk_file(sf(src))
        assert (c.entity_type, c.start_line, c.end_line) == ("class", 1, 3)

    def test_oversized_function_split_at_statement_boundaries(self) -> None:
        body = "".join(f"    value_{i} = compute({i})\n" for i in range(12))
        src = f"def big():\n{body}    return value_0\n"
        chunks = AstChunker("function", 120).chunk_file(sf(src))
        assert_partition(chunks, src)
        assert len(chunks) > 1
        assert [c.part for c in chunks] == list(range(1, len(chunks) + 1))
        assert {c.part_count for c in chunks} == {len(chunks)}
        assert all(len(c.text) <= 120 for c in chunks)
        # every part after the first starts at the beginning of a statement
        assert all(
            c.text.startswith("    value_") or c.text.startswith("    return") for c in chunks[1:]
        )
        assert chunks[0].text.startswith("def big():")

    def test_giant_signature_falls_back_to_line_cuts(self) -> None:
        params = "".join(f"    p{i}: int = {i},\n" for i in range(60))
        src = f"def f(\n{params}):\n    return 1\n"
        chunks = AstChunker("function", 150).chunk_file(sf(src))
        assert_partition(chunks, src)
        assert len(chunks) > 3 and all(len(c.text) <= 150 for c in chunks)

    def test_single_overlong_line_is_kept_whole(self) -> None:
        src = "x = '" + "a" * 500 + "'\n"
        (c,) = AstChunker("function", 100).chunk_file(sf(src))
        assert len(c.text) > 100 and c.start_line == c.end_line == 1


class TestClassGranularity:
    def test_small_class_is_one_chunk_with_its_methods(self) -> None:
        chunks = AstChunker("class", 10_000).chunk_file(sf(SRC))
        assert_partition(chunks, SRC)
        (box,) = [c for c in chunks if c.entity_name == "Box"]
        assert (
            box.entity_type == "class" and "def a(self)" in box.text and "def c(self)" in box.text
        )

    def test_large_class_is_decomposed_and_packed(self) -> None:
        methods = "".join(f"    def m{i}(self):\n        return {i}\n\n" for i in range(10))
        src = f"class Big:\n    '''Doc.'''\n\n{methods}"
        chunks = AstChunker("class", 120).chunk_file(sf(src))
        assert_partition(chunks, src)
        assert all(len(c.text) <= 120 for c in chunks)
        assert chunks[0].text.startswith("class Big:")
        assert any(
            c.entity_type == "class_part" and c.text.count("def m") > 1 for c in chunks
        )  # packed

    def test_top_level_functions_stay_individual(self) -> None:
        src = "def a():\n    return 1\n\n\ndef b():\n    return 2\n"
        chunks = AstChunker("class", 10_000).chunk_file(sf(src))
        assert [(c.entity_type, c.entity_name) for c in chunks] == [
            ("function", "a"),
            ("function", "b"),
        ]

    def test_function_and_class_granularity_cover_the_same_lines(self) -> None:
        def covered(chunks: list[Chunk]) -> set[int]:
            return {i for c in chunks for i in range(c.start_line, c.end_line + 1)}

        f = covered(AstChunker("function", 200).chunk_file(sf(SRC)))
        c = covered(AstChunker("class", 200).chunk_file(sf(SRC)))
        nonblank = {i for i, t in enumerate(SRC.splitlines(), 1) if t.strip()}
        assert nonblank <= f and nonblank <= c


class TestRobustness:
    @pytest.mark.parametrize("granularity", ["function", "class"])
    def test_syntax_error_falls_back_to_plain_windows(self, granularity: str) -> None:
        src = "def broken(:\n    pass\n" + "x = 1\n" * 100
        chunks = AstChunker(granularity, 100).chunk_file(sf(src))  # type: ignore[arg-type]
        assert_partition(chunks, src)
        assert chunks and all(c.entity_type == "unparsed" for c in chunks)

    def test_empty_and_whitespace_files_yield_nothing(self) -> None:
        assert AstChunker().chunk_file(sf("")) == []
        assert AstChunker().chunk_file(sf("\n\n   \n")) == []

    def test_comment_only_file_is_one_module_chunk(self) -> None:
        (c,) = AstChunker().chunk_file(sf("# just a comment\n# another\n"))
        assert (c.entity_type, c.start_line, c.end_line) == ("module", 1, 2)

    def test_chunk_ids_are_unique_and_strategy_named(self) -> None:
        chunks = AstChunker("function", 200).chunk_file(sf(SRC))
        assert len({c.chunk_id for c in chunks}) == len(chunks)
        assert all(
            c.strategy == "ast-function" and c.chunk_id.startswith("ast-function:pkg/mod.py:")
            for c in chunks
        )

    def test_crlf_line_endings_keep_exact_ranges(self) -> None:
        src = "def a():\r\n    return 1\r\n\r\n\r\ndef b():\r\n    return 2\r\n"
        chunks = AstChunker().chunk_file(sf(src))
        assert_partition(chunks, src)
        assert [(c.start_line, c.end_line) for c in chunks] == [(1, 2), (5, 6)]

    @pytest.mark.parametrize(("granularity", "max_chars"), [("weird", 10), ("function", 0)])
    def test_invalid_config(self, granularity: str, max_chars: int) -> None:
        with pytest.raises(ValueError):
            AstChunker(granularity, max_chars)  # type: ignore[arg-type]


class TestFactory:
    def test_creates_ast_chunkers(self) -> None:
        assert create_chunker("ast-function", 1500).name == "ast-function"
        assert create_chunker("ast-class", 1500).name == "ast-class"

    def test_overlap_is_rejected_for_ast_strategies(self) -> None:
        with pytest.raises(ValueError, match="overlap"):
            create_chunker("ast-function", 1500, 200)


def test_stats_report_entity_type_counts() -> None:
    from codelens.chunking import compute_chunk_stats

    chunks = AstChunker("function", 10_000).chunk_file(sf(SRC))
    stats = compute_chunk_stats(chunks, 10_000)
    assert stats.entity_types == {
        "module": 2,
        "function": 1,
        "class_header": 1,
        "method": 3,
        "class_body": 1,
    }
    assert stats.count == len(chunks) and stats.oversized == 0
