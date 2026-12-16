"""On-disk embedding cache so unchanged text is never embedded twice.

Keyed by ``sha256(model name + NUL + text)``. The model name is part of the key, so switching
models can never return stale vectors. SQLite (stdlib) keeps this dependency-free.
"""

import hashlib
import logging
import sqlite3
from pathlib import Path
from types import TracebackType
from typing import Self

import numpy as np

from codelens.embeddings.embedding_model import Embedder, Vectors

logger = logging.getLogger(__name__)

_BATCH_SQL_LIMIT = 500  # stay well under SQLite's bound-variable limit


def cache_key(model_name: str, text: str) -> str:
    return hashlib.sha256(f"{model_name}\0{text}".encode()).hexdigest()


class EmbeddingCache:
    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS embeddings (key TEXT PRIMARY KEY, vector BLOB NOT NULL)"
        )
        self._db.commit()

    def get_many(self, keys: list[str]) -> dict[str, Vectors]:
        found: dict[str, Vectors] = {}
        for i in range(0, len(keys), _BATCH_SQL_LIMIT):
            part = keys[i : i + _BATCH_SQL_LIMIT]
            placeholders = ",".join("?" * len(part))
            # Only "?" placeholders are interpolated; the keys themselves are bound parameters.
            sql = f"SELECT key, vector FROM embeddings WHERE key IN ({placeholders})"  # noqa: S608
            rows = self._db.execute(sql, part)
            for key, blob in rows:
                found[key] = np.frombuffer(blob, dtype=np.float32)
        return found

    def put_many(self, items: dict[str, Vectors]) -> None:
        self._db.executemany(
            "INSERT OR REPLACE INTO embeddings (key, vector) VALUES (?, ?)",
            [(k, np.asarray(v, dtype=np.float32).tobytes()) for k, v in items.items()],
        )
        self._db.commit()

    def __len__(self) -> int:
        row = self._db.execute("SELECT COUNT(*) FROM embeddings").fetchone()
        return int(row[0])

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class CachedEmbedder:
    """Wraps an ``Embedder``: document embeddings are cached, queries pass straight through."""

    def __init__(self, inner: Embedder, cache: EmbeddingCache) -> None:
        self._inner = inner
        self._cache = cache
        self.name = inner.name
        self.dimension = inner.dimension
        self.hits = 0
        self.misses = 0

    def embed_documents(self, texts: list[str]) -> Vectors:
        keys = [cache_key(self.name, t) for t in texts]
        cached = self._cache.get_many(list(set(keys)))

        # Embed each distinct uncached text once, even if it appears several times in `texts`.
        missing = {k: t for k, t in zip(keys, texts, strict=True) if k not in cached}
        if missing:
            computed = self._inner.embed_documents(list(missing.values()))
            fresh = dict(zip(missing.keys(), computed, strict=True))
            self._cache.put_many(fresh)
            cached.update(fresh)

        self.misses += len(missing)
        self.hits += len(texts) - len(missing)
        if not texts:
            return np.empty((0, self.dimension), dtype=np.float32)
        return np.stack([cached[k] for k in keys])

    def embed_query(self, text: str) -> Vectors:
        return self._inner.embed_query(text)
