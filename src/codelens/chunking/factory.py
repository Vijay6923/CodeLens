from typing import Literal

from codelens.chunking.ast_chunker import AstChunker
from codelens.chunking.base import Chunker
from codelens.chunking.file_chunker import FileChunker
from codelens.chunking.fixed_chunker import FixedSizeChunker

Strategy = Literal["file", "fixed", "ast-function", "ast-class"]


def create_chunker(strategy: Strategy, max_chars: int, overlap_chars: int = 0) -> Chunker:
    if strategy == "file":
        return FileChunker(max_chars)
    if strategy in ("ast-function", "ast-class"):
        if overlap_chars:
            raise ValueError("AST chunkers do not use overlap; set overlap_chars to 0")
        return AstChunker("function" if strategy == "ast-function" else "class", max_chars)
    return FixedSizeChunker(max_chars, overlap_chars)
