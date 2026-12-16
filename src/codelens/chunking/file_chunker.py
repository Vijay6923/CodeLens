from codelens.chunking.base import Chunk, make_chunk_id
from codelens.ingestion.models import SourceFile
from codelens.text import split_lines


class FileChunker:
    """Strategy A: one chunk per file.

    Files longer than ``max_chars`` are cut at a line boundary and flagged ``truncated``; the
    chunk's ``end_line`` then reflects only what was kept. (Splitting instead would turn this
    into fixed-size chunking and muddy the comparison.)
    """

    name = "file"

    def __init__(self, max_chars: int = 8000) -> None:
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.max_chars = max_chars

    def chunk_file(self, file: SourceFile) -> list[Chunk]:
        lines = split_lines(file.content)
        kept: list[str] = []
        size = 0
        for line in lines:
            if kept and size + len(line) > self.max_chars:
                break
            kept.append(line)
            size += len(line)

        text = "".join(kept)
        if not text.strip():
            return []
        end_line = len(kept)
        return [
            Chunk(
                chunk_id=make_chunk_id(self.name, file.relative_path, 1, end_line),
                strategy=self.name,
                file_path=file.relative_path,
                start_line=1,
                end_line=end_line,
                text=text,
                truncated=len(kept) < len(lines),
            )
        ]
