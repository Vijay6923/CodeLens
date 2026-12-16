import hashlib
import re

import numpy as np

from codelens.chunking import Chunk
from codelens.embeddings.embedding_model import Vectors


class FakeEmbedder:
    """Deterministic bag-of-words hashing embedder: texts sharing words get similar vectors.

    Output is L2-normalized like the real embedder. Records every batch it is asked to embed.
    """

    dimension = 64

    def __init__(self, name: str = "fake-model") -> None:
        self.name = name
        self.document_calls: list[list[str]] = []

    def _vec(self, text: str) -> Vectors:
        v = np.zeros(self.dimension, dtype=np.float32)
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            bucket = int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dimension  # noqa: S324
            v[bucket] += 1.0
        norm = np.linalg.norm(v)
        return v / norm if norm else v

    def embed_documents(self, texts: list[str]) -> Vectors:
        self.document_calls.append(list(texts))
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.stack([self._vec(t) for t in texts])

    def embed_query(self, text: str) -> Vectors:
        return self._vec(text)


def make_chunk(
    text: str, file_path: str = "pkg/mod.py", start: int = 1, strategy: str = "fixed"
) -> Chunk:
    end = start + text.count("\n")
    return Chunk(
        chunk_id=f"{strategy}:{file_path}:{start}-{end}",
        strategy=strategy,
        file_path=file_path,
        start_line=start,
        end_line=end,
        text=text,
    )
