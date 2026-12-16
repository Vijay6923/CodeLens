from codelens.chunking.base import Chunk, make_chunk_id
from codelens.ingestion.models import SourceFile
from codelens.text import split_lines


class FixedSizeChunker:
    """Strategy B: sliding window of whole lines, at most ``max_chars`` per chunk.

    Windows are aligned to line boundaries so every chunk has exact start/end line numbers.
    Consecutive chunks share up to ``overlap_chars`` of trailing lines. A single line longer
    than ``max_chars`` becomes its own (oversized) chunk rather than being cut mid-line.
    """

    name = "fixed"

    def __init__(self, max_chars: int = 1500, overlap_chars: int = 200) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        if not 0 <= overlap_chars < max_chars:
            raise ValueError("overlap_chars must satisfy 0 <= overlap_chars < max_chars")
        self.max_chars = max_chars
        self.overlap_chars = overlap_chars

    def chunk_file(self, file: SourceFile) -> list[Chunk]:
        lines = split_lines(file.content)
        total = len(lines)
        chunks: list[Chunk] = []
        start = 0  # 0-based index of the first line in the window

        while start < total:
            end = start  # exclusive end of the window
            size = 0
            while end < total and (end == start or size + len(lines[end]) <= self.max_chars):
                size += len(lines[end])
                end += 1

            text = "".join(lines[start:end])
            if text.strip():
                chunks.append(
                    Chunk(
                        chunk_id=make_chunk_id(self.name, file.relative_path, start + 1, end),
                        strategy=self.name,
                        file_path=file.relative_path,
                        start_line=start + 1,
                        end_line=end,
                        text=text,
                    )
                )
            if end >= total:
                break

            # Step the next window back by up to overlap_chars, but always advance by >= 1 line.
            next_start = end
            overlap = 0
            while (
                next_start > start + 1
                and overlap + len(lines[next_start - 1]) <= self.overlap_chars
            ):
                next_start -= 1
                overlap += len(lines[next_start])
            start = next_start

        return chunks
