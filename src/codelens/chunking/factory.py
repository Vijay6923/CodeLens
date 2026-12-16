from typing import Literal

from codelens.chunking.base import Chunker
from codelens.chunking.file_chunker import FileChunker
from codelens.chunking.fixed_chunker import FixedSizeChunker

Strategy = Literal["file", "fixed"]


def create_chunker(strategy: Strategy, max_chars: int, overlap_chars: int = 0) -> Chunker:
    if strategy == "file":
        return FileChunker(max_chars)
    return FixedSizeChunker(max_chars, overlap_chars)
