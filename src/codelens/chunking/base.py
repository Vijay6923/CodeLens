from collections.abc import Iterable
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from codelens.ingestion.models import SourceFile


class Chunk(BaseModel):
    """A unit of text that is embedded, retrieved and cited.

    ``start_line`` / ``end_line`` are 1-based and inclusive, and always describe exactly the
    lines contained in ``text``, so a citation ``file_path:start_line-end_line`` is exact.
    """

    model_config = ConfigDict(frozen=True)

    chunk_id: str  # deterministic: "<strategy>:<file_path>:<start>-<end>"
    strategy: str
    file_path: str
    start_line: int
    end_line: int
    text: str
    truncated: bool = False  # True if lines were dropped to respect a size limit
    # Structure metadata, filled by the AST chunkers (None for file/fixed chunks).
    entity_type: str | None = (
        None  # module, class, class_header, class_body, class_part, function, method, unparsed
    )
    entity_name: str | None = None  # qualified name, e.g. "APIRouter.add_api_route"
    parent: str | None = None  # qualified name of the enclosing class or function
    signature: str | None = None  # compact signature of the entity (capped)
    part: int | None = None  # 1-based piece number when an oversized unit was split
    part_count: int | None = None


class ScoredChunk(BaseModel):
    """A retrieved chunk with the score the retriever gave it (higher is better)."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    score: float


class Chunker(Protocol):
    """A chunking strategy: turns one source file into chunks."""

    name: str

    def chunk_file(self, file: SourceFile) -> list[Chunk]: ...


def make_chunk_id(strategy: str, file_path: str, start_line: int, end_line: int) -> str:
    return f"{strategy}:{file_path}:{start_line}-{end_line}"


def chunk_files(chunker: Chunker, files: Iterable[SourceFile]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for file in files:
        chunks.extend(chunker.chunk_file(file))
    return chunks
