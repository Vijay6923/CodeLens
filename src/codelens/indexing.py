"""Index pipeline: chunks -> embeddings -> vector store."""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from codelens.chunking import Chunk
from codelens.embeddings import Embedder
from codelens.vectorstore import QdrantStore

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IndexStats:
    num_chunks: int
    seconds: float


def index_chunks(
    chunks: list[Chunk],
    embedder: Embedder,
    store: QdrantStore,
    *,
    metadata: Mapping[str, Any],
    batch_size: int = 256,
) -> IndexStats:
    """Embed ``chunks`` and (re)build the store's collection from scratch.

    The collection metadata always records the embedding model name and dimension, in addition
    to whatever the caller passes (repo, commit, chunking parameters, ...).
    """
    started = time.perf_counter()
    store.create(
        embedder.dimension,
        {**metadata, "embedding_model": embedder.name, "chunk_count": len(chunks)},
        recreate=True,
    )
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        store.upsert(batch, embedder.embed_documents([c.text for c in batch]))
        logger.info("Indexed %d/%d chunks", min(i + batch_size, len(chunks)), len(chunks))
    return IndexStats(num_chunks=len(chunks), seconds=time.perf_counter() - started)
