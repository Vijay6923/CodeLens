"""Qdrant-backed chunk store. One collection per (repository, chunking strategy).

The collection's own metadata records which embedding model, dimension, repo commit and chunking
parameters built it. Querying with a different embedding model would return meaningless
neighbours without any error, so callers check this metadata (see ``SemanticRetriever``).
"""

import logging
import re
import uuid
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from qdrant_client import QdrantClient, models

from codelens.chunking.base import Chunk, ScoredChunk
from codelens.exceptions import VectorStoreError

logger = logging.getLogger(__name__)

FilterValue = str | int | bool
_UPSERT_BATCH = 256


def collection_name_for(repo_name: str, strategy: str) -> str:
    """e.g. ("fastapi/fastapi", "fixed") -> "fastapi__fastapi__fixed"."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{repo_name.replace('/', '__')}__{strategy}")


def _point_id(chunk_id: str) -> str:
    # Deterministic, so re-upserting the same chunk overwrites instead of duplicating.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str) -> None:
        self._client = client
        self.collection = collection

    @classmethod
    def local(cls, path: Path, collection: str) -> "QdrantStore":
        """Embedded, on-disk Qdrant (no server). One process may open a path at a time."""
        path.mkdir(parents=True, exist_ok=True)
        return cls(QdrantClient(path=str(path)), collection)

    @classmethod
    def in_memory(cls, collection: str) -> "QdrantStore":
        return cls(QdrantClient(location=":memory:"), collection)

    def close(self) -> None:
        self._client.close()

    # -- collection lifecycle -------------------------------------------------------------

    def exists(self) -> bool:
        return self._client.collection_exists(self.collection)

    def create(
        self, dimension: int, metadata: Mapping[str, Any], *, recreate: bool = False
    ) -> None:
        """Create the collection. With ``recreate`` an existing one is dropped first (re-index)."""
        if self.exists():
            if not recreate:
                raise VectorStoreError(f"Collection {self.collection!r} already exists")
            logger.info("Dropping existing collection %s", self.collection)
            self._client.delete_collection(self.collection)
        self._client.create_collection(
            self.collection,
            vectors_config=models.VectorParams(size=dimension, distance=models.Distance.COSINE),
            metadata=dict(metadata),
        )

    def info(self) -> dict[str, Any]:
        """Metadata the collection was built with, plus its point count and dimension."""
        if not self.exists():
            raise VectorStoreError(f"Collection {self.collection!r} does not exist; index first")
        config = self._client.get_collection(self.collection).config
        vectors = config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise VectorStoreError("Unexpected multi-vector collection layout")
        return {
            **(config.metadata or {}),
            "dimension": vectors.size,
            "points": self._client.count(self.collection, exact=True).count,
        }

    # -- writing --------------------------------------------------------------------------

    def upsert(self, chunks: list[Chunk], vectors: NDArray[np.float32]) -> None:
        if len(chunks) != len(vectors):
            raise VectorStoreError(f"{len(chunks)} chunks but {len(vectors)} vectors")
        dimension = self.info()["dimension"]
        if len(vectors) and vectors.shape[1] != dimension:
            raise VectorStoreError(
                f"Vector dimension {vectors.shape[1]} does not match collection ({dimension})"
            )
        for i in range(0, len(chunks), _UPSERT_BATCH):
            part = chunks[i : i + _UPSERT_BATCH]
            self._client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=_point_id(chunk.chunk_id),
                        vector=vectors[i + j].tolist(),
                        payload=chunk.model_dump(),
                    )
                    for j, chunk in enumerate(part)
                ],
            )

    # -- reading --------------------------------------------------------------------------

    def search(
        self,
        query_vector: NDArray[np.float32],
        top_k: int = 5,
        filters: Mapping[str, FilterValue] | None = None,
    ) -> list[ScoredChunk]:
        """Top-K nearest chunks by cosine similarity, optionally restricted by payload equality.

        ``filters`` maps payload fields to required values,
        e.g. ``{"file_path": "fastapi/routing.py"}``.
        """
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        query_filter = None
        if filters:
            query_filter = models.Filter(
                must=[
                    models.FieldCondition(key=key, match=models.MatchValue(value=value))
                    for key, value in filters.items()
                ]
            )
        response = self._client.query_points(
            self.collection,
            query=query_vector.tolist(),
            limit=top_k,
            query_filter=query_filter,
            with_payload=True,
        )
        return [
            ScoredChunk(chunk=Chunk.model_validate(point.payload), score=point.score)
            for point in response.points
            if point.payload is not None
        ]
