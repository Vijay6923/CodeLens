"""The text that is embedded for a chunk, which can differ from the text that is stored and cited.

``raw`` embeds exactly the chunk text. ``header`` prefixes a few comment lines (file path,
enclosing class or function, signature, part number) so a fragment of a long function, or a small
method, still says where it comes from. The stored and cited text is never changed.
"""

from typing import Literal

from codelens.chunking.base import Chunk

EmbeddingText = Literal["raw", "header"]


def embedding_text(chunk: Chunk, mode: EmbeddingText = "raw") -> str:
    if mode == "raw":
        return chunk.text
    lines = [f"# file: {chunk.file_path}"]
    if chunk.parent:
        lines.append(f"# in: {chunk.parent}")
    if chunk.signature:
        lines.append(f"# {chunk.signature}")
    if chunk.part and chunk.part_count:
        lines.append(f"# part {chunk.part} of {chunk.part_count}")
    return "\n".join(lines) + "\n" + chunk.text
