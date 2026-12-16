from collections.abc import Mapping

from codelens.chunking.base import ScoredChunk
from codelens.embeddings import Embedder
from codelens.exceptions import VectorStoreError
from codelens.vectorstore import QdrantStore
from codelens.vectorstore.qdrant_store import FilterValue


class SemanticRetriever:
    """Dense retrieval: embed the query, return the nearest chunks by cosine similarity."""

    def __init__(self, embedder: Embedder, store: QdrantStore) -> None:
        info = store.info()
        if info.get("embedding_model") != embedder.name:
            raise VectorStoreError(
                f"Index {store.collection!r} was built with embedding model "
                f"{info.get('embedding_model')!r}, but the query embedder is {embedder.name!r}. "
                "Re-index or use the matching model."
            )
        self._embedder = embedder
        self._store = store

    def retrieve(
        self, query: str, top_k: int = 5, filters: Mapping[str, FilterValue] | None = None
    ) -> list[ScoredChunk]:
        return self._store.search(self._embedder.embed_query(query), top_k, filters)
