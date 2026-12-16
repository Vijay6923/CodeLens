import pytest

from codelens.chunking import FileChunker, FixedSizeChunker, chunk_files
from codelens.ingestion import SourceFile
from codelens.text import split_lines


def make_file(content: str, path: str = "pkg/mod.py") -> SourceFile:
    return SourceFile(relative_path=path, size_bytes=len(content), sha256="0" * 64, content=content)


def numbered(n: int, width: int = 10) -> str:
    """n lines, each exactly `width` characters including the newline."""
    return "".join(f"{i:0{width - 1}d}\n" for i in range(1, n + 1))


class TestSplitLines:
    def test_round_trip_and_line_numbers(self) -> None:
        text = "a\nb\r\nc\rd"
        lines = split_lines(text)
        assert lines == ["a\n", "b\r\n", "c\r", "d"]
        assert "".join(lines) == text

    def test_ignores_form_feed_and_unicode_separators(self) -> None:
        # str.splitlines would split these; Python's tokenizer (and ast) does not.
        text = "a\x0cb c\nd\n"
        assert split_lines(text) == [text[:-2], "d\n"]

    def test_empty(self) -> None:
        assert split_lines("") == []


class TestFileChunker:
    def test_whole_file_is_one_chunk_with_exact_lines(self) -> None:
        content = "import os\n\n\ndef f():\n    return 1\n"
        (chunk,) = FileChunker().chunk_file(make_file(content))
        assert chunk.text == content
        assert (chunk.start_line, chunk.end_line) == (1, 5)
        assert chunk.file_path == "pkg/mod.py"
        assert chunk.chunk_id == "file:pkg/mod.py:1-5"
        assert not chunk.truncated

    def test_oversized_file_truncated_at_line_boundary(self) -> None:
        (chunk,) = FileChunker(max_chars=35).chunk_file(make_file(numbered(10)))
        assert chunk.truncated
        assert chunk.end_line == 3  # 3 lines * 10 chars = 30 <= 35; a 4th would be 40
        assert chunk.text == numbered(3)

    def test_empty_and_whitespace_only_files_yield_nothing(self) -> None:
        assert FileChunker().chunk_file(make_file("")) == []
        assert FileChunker().chunk_file(make_file("\n\n  \n")) == []

    def test_single_oversized_line_is_kept_whole(self) -> None:
        (chunk,) = FileChunker(max_chars=5).chunk_file(make_file("x" * 50 + "\nsecond\n"))
        assert chunk.end_line == 1
        assert chunk.text == "x" * 50 + "\n"
        assert chunk.truncated  # the second line was dropped

    def test_invalid_config(self) -> None:
        with pytest.raises(ValueError):
            FileChunker(max_chars=0)


class TestFixedSizeChunker:
    def test_small_file_is_single_chunk(self) -> None:
        (chunk,) = FixedSizeChunker(max_chars=100, overlap_chars=10).chunk_file(
            make_file(numbered(3))
        )
        assert (chunk.start_line, chunk.end_line) == (1, 3)

    def test_line_ranges_and_overlap(self) -> None:
        # 10 lines of 10 chars; window holds 4 lines (40 chars); overlap holds 1 line (<=10).
        chunks = FixedSizeChunker(max_chars=40, overlap_chars=10).chunk_file(
            make_file(numbered(10))
        )
        ranges = [(c.start_line, c.end_line) for c in chunks]
        assert ranges == [(1, 4), (4, 7), (7, 10)]

    def test_no_overlap(self) -> None:
        chunks = FixedSizeChunker(max_chars=40, overlap_chars=0).chunk_file(make_file(numbered(10)))
        assert [(c.start_line, c.end_line) for c in chunks] == [(1, 4), (5, 8), (9, 10)]

    def test_chunk_text_matches_its_line_range(self) -> None:
        content = numbered(25)
        lines = split_lines(content)
        for c in FixedSizeChunker(max_chars=55, overlap_chars=20).chunk_file(make_file(content)):
            assert c.text == "".join(lines[c.start_line - 1 : c.end_line])
            assert len(c.text) <= 55

    def test_every_line_is_covered(self) -> None:
        content = numbered(37)
        covered: set[int] = set()
        for c in FixedSizeChunker(max_chars=45, overlap_chars=15).chunk_file(make_file(content)):
            covered.update(range(c.start_line, c.end_line + 1))
        assert covered == set(range(1, 38))

    def test_always_makes_progress_when_overlap_is_large(self) -> None:
        # overlap nearly as large as the window must not loop forever or repeat a start line
        chunks = FixedSizeChunker(max_chars=40, overlap_chars=39).chunk_file(
            make_file(numbered(12))
        )
        starts = [c.start_line for c in chunks]
        assert starts == sorted(set(starts))
        assert chunks[-1].end_line == 12

    def test_oversized_single_line_is_own_chunk(self) -> None:
        content = "a = 1\n" + "x" * 100 + "\nb = 2\n"
        chunks = FixedSizeChunker(max_chars=30, overlap_chars=5).chunk_file(make_file(content))
        assert any(c.start_line == c.end_line == 2 and len(c.text) > 30 for c in chunks)
        assert chunks[-1].end_line == 3

    def test_empty_file(self) -> None:
        assert FixedSizeChunker().chunk_file(make_file("")) == []

    def test_chunk_ids_unique_within_file(self) -> None:
        chunker = FixedSizeChunker(max_chars=40, overlap_chars=10)
        chunks = chunker.chunk_file(make_file(numbered(30)))
        assert len({c.chunk_id for c in chunks}) == len(chunks)

    @pytest.mark.parametrize(("max_chars", "overlap"), [(0, 0), (10, 10), (10, -1)])
    def test_invalid_config(self, max_chars: int, overlap: int) -> None:
        with pytest.raises(ValueError):
            FixedSizeChunker(max_chars=max_chars, overlap_chars=overlap)


def test_chunk_files_across_files() -> None:
    files = [make_file(numbered(3), "a.py"), make_file(numbered(3), "b.py")]
    chunks = chunk_files(FileChunker(), files)
    assert [c.file_path for c in chunks] == ["a.py", "b.py"]
