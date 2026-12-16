"""Embedding models.

``Embedder`` is the small interface the rest of the system depends on, so tests can use a fake
and experiments can swap models. Every implementation returns **L2-normalized float32 vectors**,
which makes cosine similarity equal to a dot product.
"""

import logging
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from codelens.exceptions import EmbeddingError

logger = logging.getLogger(__name__)

Vectors = NDArray[np.float32]

# BGE is trained asymmetrically: short *queries* get this instruction, *documents* get nothing.
BGE_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    name: str  # model identifier; part of the cache key and stored with the index
    dimension: int

    def embed_documents(self, texts: list[str]) -> Vectors:
        """Embed passages/code chunks. Returns an array of shape (len(texts), dimension)."""
        ...

    def embed_query(self, text: str) -> Vectors:
        """Embed one search query. Returns an array of shape (dimension,)."""
        ...


class SentenceTransformerEmbedder:
    """BGE (or any sentence-transformers model) running locally."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        batch_size: int = 32,
        device: str | None = None,
        query_instruction: str = BGE_QUERY_INSTRUCTION,
    ) -> None:
        # Imported lazily: loading torch takes seconds and most commands/tests don't need it.
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.batch_size = batch_size
        self.query_instruction = query_instruction
        try:
            self._model: SentenceTransformer = SentenceTransformer(model_name, device=device)
        except Exception as exc:  # network, missing model, bad device: all unrecoverable here
            raise EmbeddingError(f"Could not load embedding model {model_name!r}: {exc}") from exc
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise EmbeddingError(f"Model {model_name!r} does not report an embedding dimension")
        self.dimension = dimension
        logger.info(
            "Loaded %s (dim=%d, max_seq_length=%s, device=%s)",
            model_name, self.dimension, self._model.max_seq_length, self._model.device,
        )  # fmt: skip

    def _encode(self, texts: list[str]) -> Vectors:
        try:
            vectors = self._model.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Embedding {len(texts)} texts failed: {exc}") from exc
        return np.asarray(vectors, dtype=np.float32)

    def embed_documents(self, texts: list[str]) -> Vectors:
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self._encode(texts)

    def embed_query(self, text: str) -> Vectors:
        batch = self._encode([self.query_instruction + text])
        return np.asarray(batch[0], dtype=np.float32)
